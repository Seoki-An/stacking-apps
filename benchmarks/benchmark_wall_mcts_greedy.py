"""Run the Fig. 5 wall with paired MCTS and wide-greedy placement decisions.

Run serially on one GPU using the project Python environment:
  python benchmarks/benchmark_wall_mcts_greedy.py --output .stacks/benchmarks/wall-pairs

Each decision allows 1,536 physics evaluations and 240 seconds. MCTS also
allows up to 2,048 iterations. Seeds 10–14 each run both methods. Coverage
at 15, 30 and 60 minutes counts only placements committed by that time.
Each JSON records one episode. A stopped suite can reuse completed episodes
with an identical manifest. Incomplete episodes restart from the empty scene.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import stacking_core as core
from stacking_common.environment.overlap import VoxelOverlapEvaluator
from stacking_common.search import EvaluationFidelity, MCTSNode, MCTSSession
from stacking_common.search.types import ActionGenerationRequest
from stacking_excavator import ExcavatorApplication


ROOT = Path(__file__).resolve().parents[1]
MAX_EVALUATIONS = 1536
ITERATIONS = 2048
METHODS = ('mcts', 'wide_greedy')
SEEDS = range(10, 15)
SECONDS = 240.0
RUN_SECONDS = 3600.0


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def action_key(action):
    pose = np.round(action.pose, 8)
    sign_index = 3 + np.argmax(np.abs(pose[3:]))
    if pose[sign_index] < 0:
        pose[3:] *= -1
    return (int(action.object_index), *pose)


class Counts:
    def __init__(self, placed):
        self.placed = placed
        self.root = set()
        self.feasible = set()
        self.queries = 0
        self.deeper = 0

    def record(self, states, actions, evaluations):
        for state, action, result in zip(states, actions, evaluations, strict=True):
            if len(state.placed_object_indices) == self.placed:
                self.queries += 1
                key = action_key(action)
                self.root.add(key)
                if not result.failed:
                    self.feasible.add(key)
            else:
                self.deeper += 1


def wide_greedy(search, root, request, deadline):
    sampler = search.root_action_generator.generator
    search.transition_evaluator.begin_search(root.state)
    seen = set()
    best = None
    used = 0
    while used < request.max_transition_evaluations and time.monotonic() < deadline:
        batch = sampler.generate(root.state, root.observation, ActionGenerationRequest(
            max_candidates=search.config.evaluation_batch_size,
            sampling_priority=request.root_sampling_priority, deadline=deadline))
        actions = []
        for candidate in batch.candidates:
            key = action_key(candidate.action)
            if key not in seen:
                seen.add(key)
                actions.append(candidate.action)
        actions = actions[:request.max_transition_evaluations - used]
        if actions and time.monotonic() < deadline:
            results = search._evaluate_transitions(
                [root.state] * len(actions), actions, request.evaluation_fidelity,
                full_scene=True)
            used += len(actions)
            for action, result in zip(actions, results, strict=True):
                if not result.failed and (best is None or result.reward > best[1].reward):
                    best = action, result
        if batch.exhausted:
            break
    return best


def episode(output, method, seed):
    app = ExcavatorApplication.from_repository(
        ROOT, mcts_config=ROOT / 'apps/excavator/config/mcts_cuda.yml',
        target_shape='one_sided_wall', inventory_name='real')
    profile = app.mcts_profile
    app = replace(app, mcts_profile=replace(profile, root_cem=replace(profile.root_cem, seed=seed)))
    request = replace(app.default_mcts_request(), max_time_seconds=SECONDS,
                      iterations=ITERATIONS, max_transition_evaluations=MAX_EVALUATIONS)
    ids = list(app.inventory_profile.object_ids)
    inventory = app.load_inventory(ids, {i: [0, 0, 0, 0, 0, 0, 1] for i in ids})
    target = inventory.target
    if (len(ids), target.width, target.length, target.height) != (49, 1.0, 4.5, 2.3):
        raise ValueError('target or inventory differs from Fig. 5')
    overlap = VoxelOverlapEvaluator(target, 0.05)
    environment = app.build_environment(inventory, app.build_core_backend(inventory, EvaluationFidelity.LONG))
    start = environment.reset()
    root = MCTSNode(state=start.state, observation=start.observation)
    search = app.build_mcts(inventory, rng=random.Random(seed))
    session = MCTSSession(search, root)
    evaluate = search._evaluate_transitions

    def measured(states, actions, fidelity, **kwargs):
        if counts.queries + counts.deeper + len(actions) > MAX_EVALUATIONS:
            raise RuntimeError('Evaluation budget exceeded before physics submission')
        evaluations = evaluate(states, actions, fidelity, **kwargs)
        counts.record(states, actions, evaluations)
        return evaluations

    search._evaluate_transitions = measured
    path = output / f'{method}-seed{seed}.json'
    report = dict(method=method, seed=seed, object_ids=ids, target_volume_m3=overlap.target_volume,
                  steps=[], complete=False, outcome='running', placed=0, coverage_percent=0.0)
    write_json(path, report)
    episode_start = time.monotonic()
    episode_end = episode_start + RUN_SECONDS
    try:
        for step in range(1, 50):
            now = time.monotonic()
            budget = min(SECONDS, episode_end - now)
            if budget <= 0:
                report['outcome'] = 'episode_time_limit'
                break
            counts = Counts(len(root.state.placed_object_indices))
            existing = [n for n in root.children if n.evaluated and n.action is not None]
            outcome = None
            action = None
            reward = None
            if method == 'mcts':
                result = session.search(replace(request, max_time_seconds=budget))
                if result.backend_failure:
                    raise RuntimeError(str(result.backend_failure))
                elapsed = time.monotonic() - now
                if result.selected is None:
                    outcome = result.failure_reason
                else:
                    action, reward = result.selected.action, result.selected.reward
                    root = session.promote(result.selected)
            else:
                selected = wide_greedy(search, root, request, now + budget)
                elapsed = time.monotonic() - now
                if selected is None:
                    outcome = 'search_exhausted'
                else:
                    action, transition = selected
                    reward = transition.reward
                    root = MCTSNode(state=transition.state, observation=transition.observation)
            decision_end = time.monotonic()
            total = counts.queries + counts.deeper
            iterations = result.completed_iterations if method == 'mcts' else None
            if method == 'mcts' and (result.evaluated_candidates != total or iterations > ITERATIONS):
                raise RuntimeError('Search counters disagree with submitted evaluations or iterations')
            time_hit = elapsed >= budget or (method == 'mcts' and result.timed_out)
            limits = []
            if total == MAX_EVALUATIONS:
                limits.append('evaluations')
            if time_hit:
                limits.append('episode_time' if budget < SECONDS else 'decision_time')
            if iterations == ITERATIONS:
                limits.append('iterations')
            if action is None and limits:
                outcome = '+'.join(limits) + '_no_selection'
            state = root.state
            poses = {str(ids[i]): state.object_poses[ids[i]].tolist() for i in state.placed_object_indices}
            coverage = overlap.scene_coverage([(inventory.objects[i], state.object_poses[ids[i]])
                                               for i in state.placed_object_indices])
            report['steps'].append(dict(step=step, budget_s=budget, search_s=elapsed,
                episode_elapsed_s=decision_end-episode_start, total_evaluations=total,
                iterations=iterations, limits_reached=limits, overrun_s=max(0, elapsed-budget), root_evaluations=counts.queries,
                unique_roots=len(counts.root), feasible_unique_roots=len(counts.feasible),
                previously_evaluated_root_children=len(existing), descendant_evaluations=counts.deeper,
                selected_id=None if action is None else int(action.object_id), reward=reward,
                settled_poses=poses, coverage_percent=100*coverage))
            report.update(placed=len(poses), coverage_percent=100*coverage)
            if outcome:
                report['outcome'] = outcome if time.monotonic() < episode_end else 'episode_time_limit'
            elif len(poses) == len(ids):
                report['outcome'] = 'inventory_exhausted'
            elif state.terminated:
                report['outcome'] = 'terminal_state'
            write_json(path, report)
            print(method, seed, step, report['placed'], round(coverage*100, 2),
                  round(elapsed, 2), report['outcome'], flush=True)
            if report['outcome'] != 'running':
                break
        if report['outcome'] == 'running':
            raise RuntimeError('episode ended without stop condition')
        report.update(complete=True, total_search_s=sum(r['search_s'] for r in report['steps']))
        for minutes in (15, 30, 60):
            committed = [r for r in report['steps']
                         if r['selected_id'] is not None and r['episode_elapsed_s'] <= 60 * minutes]
            report[f'coverage_{minutes}min'] = committed[-1]['coverage_percent'] if committed else 0.0
        report['total_evaluations'] = sum(r['total_evaluations'] for r in report['steps'])
        for limit in ('evaluations', 'decision_time', 'episode_time', 'iterations'):
            report[f'{limit}_hits'] = sum(limit in r['limits_reached'] for r in report['steps'])
        write_json(path, report)
    finally:
        search.close()
        environment.close()


def manifest():
    def revision(path):
        return subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'], text=True).strip()
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    config = ROOT / 'apps/excavator/config'
    config_hashes = {str(p.relative_to(config)): digest(p) for p in sorted(config.rglob('*.yml'))}
    core_repo = ROOT.parent / 'stacking-core'
    return dict(app_commit=revision(ROOT),
                core_commit=revision(core_repo) if (core_repo / '.git').exists() else None,
                max_evaluations=MAX_EVALUATIONS, mcts_iterations=ITERATIONS,
                search_sha256=digest(ROOT/'packages/stacking-common/src/stacking_common/search/mcts/search.py'),
                runner_sha256=digest(__file__), native_sha256=digest(core._native.__file__),
                config_hashes=config_hashes,
                target='one_sided_wall', inventory='real', seed_order=list(SEEDS),
                decision_seconds=SECONDS, episode_seconds=RUN_SECONDS, coverage_grid_m=0.05,
                budget='Count every root and descendant physics evaluation. In-flight batches may exceed the time limit.',
                unique_root_key='Object index and optimized pose rounded to 8 decimals, canonical quaternion sign.')


def summarize(output):
    pairs = []
    for seed in SEEDS:
        reports = []
        for method in METHODS:
            p = output / f'{method}-seed{seed}.json'
            if p.exists():
                r = json.loads(p.read_text())
                if r['complete']:
                    reports.append(r)
        if len(reports) == 2:
            row = dict(seed=seed)
            for r in reports:
                for field in ('coverage_15min', 'coverage_30min', 'coverage_60min', 'coverage_percent', 'placed',
                              'outcome','total_search_s','total_evaluations','evaluations_hits',
                              'decision_time_hits','episode_time_hits','iterations_hits'):
                    row[r['method'] + '_' + field] = r[field]
            for minutes in (15, 30, 60):
                field = f'coverage_{minutes}min'
                row[f'difference_{minutes}min_pp'] = reports[0][field] - reports[1][field]
            pairs.append(row)
    if pairs:
        p = output / 'paired.csv'
        with p.with_suffix('.tmp').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
        p.with_suffix('.tmp').replace(p)
        gains = [row['difference_60min_pp'] for row in pairs]
        write_json(output/'summary.json', dict(pairs=len(pairs), mean_difference_pp=statistics.mean(gains),
            median_difference_pp=statistics.median(gains), mcts_wins=sum(v > 0 for v in gains),
            greedy_wins=sum(v < 0 for v in gains), ties=sum(v == 0 for v in gains)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episode', nargs=2, metavar=('METHOD','SEED'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'manifest.json'
    current = manifest()
    if args.episode:
        method, seed = args.episode
        if method not in METHODS or int(seed) not in SEEDS:
            parser.error('invalid episode')
        if json.loads(path.read_text()) != current:
            raise RuntimeError('Episode inputs differ from the suite manifest')
        episode(output, method, int(seed))
        return
    import fcntl
    lock_dir = ROOT / '.stacks/benchmarks'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / 'fig5-wall-gpu.lock').open('a') as shared, (output / 'suite.lock').open('a') as lock:
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists() and json.loads(path.read_text()) != current:
            raise RuntimeError('Benchmark inputs changed. Use a fresh output directory.')
        write_json(path, current)
        for seed in SEEDS:
            for method in (METHODS if seed % 2 == 0 else reversed(METHODS)):
                p = output / f'{method}-seed{seed}.json'
                if not p.exists() or not json.loads(p.read_text())['complete']:
                    with (output/'progress.log').open('a') as log:
                        subprocess.run([sys.executable, '-u', __file__, '--output', str(output),
                                        '--episode', method, str(seed)], check=True, stdout=log,
                                       stderr=subprocess.STDOUT, env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
                summarize(output)


if __name__ == '__main__':
    main()
