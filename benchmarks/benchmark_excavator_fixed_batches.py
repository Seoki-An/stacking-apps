"""Prepare equal-input, equal-count CPU/CUDA batches without running computation.

Pose optimization and simulation are replayed independently. Simulation receives
the same recorded poses, rather than backend-dependent optimizer outputs.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import benchmark_excavator_mcts_matched as mcts

ROOT = mcts.ROOT


def batch_indices(pool_size, batch_size, count, seed, *, offset=0):
    if pool_size < batch_size:
        raise ValueError(f"need at least {batch_size} distinct requests; only {pool_size} available")
    order = list(range(pool_size))
    random.Random(seed).shuffle(order)
    return [[order[((i + offset) * batch_size + j) % pool_size] for j in range(batch_size)]
            for i in range(count)]


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan).encode()).hexdigest()


def load_corpus(source, steps, inventory):
    from stacking_common.artifacts import StackRunStore
    from saved_placement_cases import load_case

    requests, seen = [], set()
    for step in steps:
        checkpoint = StackRunStore.load_planning_checkpoint(source, step=step)
        context = StackRunStore.load_run_context(source, checkpoint.context_sha256)
        mcts.validate_recorded_scene(checkpoint, context, inventory, f"step-{step}")
        state, candidates, actions = load_case(source, step, list(inventory.object_ids))
        placed = set(state.placed_object_indices)
        for candidate, action in zip(candidates, actions):
            if action.object_index in placed or inventory.object_ids[action.object_index] != action.object_id:
                raise ValueError(f"step {step}: candidate inventory/parent mismatch")
            key = (step, action.object_id, action.init_pose.tobytes(), action.pose.tobytes())
            if key in seen:
                continue
            seen.add(key)
            requests.append(dict(state=state, action=action, source_step=step,
                                 candidate_id=candidate['candidate_id'], saved_outcome=candidate.get('outcome')))
    return requests


def prepare(args):
    from stacking_excavator import ExcavatorApplication

    output, source = args.output.resolve(), args.source.resolve()
    if output.exists():
        raise FileExistsError(output)
    app = ExcavatorApplication.from_repository(ROOT, inventory_name="real", target_shape="default")
    # Reuse the pinned runtime/configuration preparation for the auxiliary MCTS test.
    mcts.prepare(SimpleNamespace(output=output / "mcts", scene=[
        f"placed10={source}:10", f"placed20={source}:20"], batch_sizes=args.batch_sizes,
        iterations=args.iterations, seeds=args.seeds, cpu_workers=12, gpu_workers=2))
    protocol = json.loads((output / "mcts/protocol.json").read_text())
    protocol.update(kind="fixed_batch_replay", batches=args.batches, warmup_batches=1,
                    stages=["posegen", "simulation"], trials=[], cases={},
                    metric="sum of synchronous processing times for exactly N batches of B candidates",
                    timing="stage calls only; excludes setup, warmup, input indexing, diagnostics and serialization")
    protocol['input_sha256'][str((output / "mcts/protocol.json"))] = mcts.digest(output / "mcts/protocol.json")
    protocol['input_sha256'][str(Path(__file__).resolve())] = mcts.digest(__file__)
    saved_cases = Path(__file__).resolve().with_name('saved_placement_cases.py')
    protocol['input_sha256'][str(saved_cases)] = mcts.digest(saved_cases)
    source_hash = mcts.digest(source)
    for name, start in (("early", 1), ("middle", 11), ("late", 21)):
        steps = list(range(start, start + 5))
        requests = load_corpus(source, steps, app.inventory_profile)
        batch_indices(len(requests), max(args.batch_sizes), 1, args.seeds[0])
        path = output / f"{name}.pkl"
        with path.open("xb") as stream:
            pickle.dump(requests, stream)
        protocol['input_sha256'][str(path)] = mcts.digest(path)
        protocol['cases'][name] = dict(path=str(path), requests=len(requests), source=str(source),
                                       source_sha256=source_hash, steps=steps,
                                       placed_counts=sorted({len(r['state'].placed_object_indices) for r in requests}))
        for batch in args.batch_sizes:
            for seed_index, seed in enumerate(args.seeds):
                plan = batch_indices(len(requests), batch, args.batches + 1, seed)
                for stage_index, stage in enumerate(protocol['stages']):
                    order = ('cpu', 'cuda') if (seed_index + stage_index) % 2 == 0 else ('cuda', 'cpu')
                    for backend in order:
                        path = output / "runs" / f"{name}-{stage}-batch{batch}-seed{seed}-{backend}.json"
                        command = [sys.executable, str(Path(__file__).resolve()), "trial", "--output", str(output),
                                   "--case", name, "--stage", stage, "--backend", backend,
                                   "--batch-size", str(batch), "--seed", str(seed)]
                        protocol['trials'].append(dict(case=name, stage=stage, backend=backend,
                            batch_size=batch, seed=seed, output=str(path), command=command,
                            input_plan_sha256=plan_digest(plan)))
    if mcts.digest(source) != source_hash:
        raise ValueError('source run changed during preparation')
    (output / 'runs').mkdir()
    mcts.write_json(output / 'protocol.json', protocol)
    print(f"Prepared {len(protocol['trials'])} fixed-batch trials; no solves, simulation or search executed.")


def solve_cpu_batch(solvers, executor, requests):
    buckets = [[] for _ in solvers]
    for i, request in enumerate(requests):
        buckets[i % len(solvers)].append((i, request))

    def solve(solver, bucket):
        return [(i, solver.solve(*request)) for i, request in bucket]

    futures = [executor.submit(solve, solver, bucket)
               for solver, bucket in zip(solvers, buckets) if bucket]
    values = [value for future in futures for value in future.result()]
    return [value for _, value in sorted(values)]


def measure_batches(plan, invoke, prepare_batch, describe):
    """Count every planned batch, including failures; diagnostics are untimed."""
    records = []
    for indices in plan:
        batch = prepare_batch(indices)
        started = time.perf_counter()
        results = invoke(batch)
        elapsed = time.perf_counter() - started
        if len(results) != len(indices):
            raise ValueError("batch returned a different number of candidates")
        records.append(dict(seconds=elapsed, candidates=len(indices), **describe(results)))
    return records


def trial(args):
    import stacking_core as core
    from stacking_common.actions.types import InitializedPlacement
    from stacking_common.artifacts.planning_context import _values
    from stacking_common.search import EvaluationFidelity, StackingEnvironmentEvaluator
    from stacking_excavator import ExcavatorApplication
    from benchmark_excavator_cuda_mcts import full_scene_profile

    output = args.output.resolve()
    protocol = json.loads((output / 'protocol.json').read_text())
    mcts.verify_inputs(protocol)
    spec = next(t for t in protocol['trials'] if all(t[k] == getattr(args, k)
                for k in ('case', 'stage', 'backend', 'batch_size', 'seed')))
    destination = Path(spec['output'])
    if destination.exists():
        raise FileExistsError(destination)
    with Path(protocol['cases'][args.case]['path']).open('rb') as stream:
        corpus = pickle.load(stream)
    plan = batch_indices(len(corpus), args.batch_size, protocol['batches'] + 1, args.seed)
    if plan_digest(plan) != spec['input_plan_sha256']:
        raise ValueError("input batch plan changed")
    setup_started = time.perf_counter()
    app = ExcavatorApplication.from_repository(ROOT, inventory_name='real', target_shape='default',
        mcts_config=output / 'mcts/configs' / f'batch-{args.batch_size}.yml')
    workers = protocol['cpu_workers'] if args.backend == 'cpu' else protocol['gpu_result_workers']
    app = replace(app, simulation_profile=full_scene_profile(app.simulation_profile),
                  mcts_profile=replace(app.mcts_profile, parallel=replace(app.mcts_profile.parallel,
                    enabled=True, workers=workers, posegen_backend=args.backend, simulation_backend=args.backend)))
    inventory = app.load_inventory(list(app.inventory_profile.object_ids),
                                   {i: [0., 0., 0., 0., 0., 0., 1.] for i in app.inventory_profile.object_ids})
    solvers, evaluator, executor = [], None, None
    try:
        if args.stage == 'posegen':
            solvers = [app.build_pose_solver(inventory) for _ in range(workers if args.backend == 'cpu' else 1)]
            executor = ThreadPoolExecutor(max_workers=workers) if args.backend == 'cpu' else None
            native_limits = None if args.backend == 'cpu' else dict(posegen=solvers[0].batch_size)

            def prepare_batch(indices):
                return [(corpus[i]['state'], corpus[i]['action'].object_index,
                         InitializedPlacement(corpus[i]['action'].init_pose, 0.)) for i in indices]

            def invoke(batch):
                if args.backend == 'cuda':
                    return solvers[0].solve_batch(inventory, batch)
                return solve_cpu_batch(solvers, executor, [(inventory, *request) for request in batch])

            def describe(results):
                return dict(valid=sum(r.valid for r in results), converged=sum(r.converged for r in results),
                            rejections=dict(Counter(r.rejection_reason or 'none' for r in results)))
        else:
            evaluator = (app.build_parallel_transition_evaluator(inventory, workers) if args.backend == 'cpu'
                         else StackingEnvironmentEvaluator(app.build_search_environments(inventory),
                             connectivity_check=app.build_connectivity_check(inventory),
                             allow_root_jumps=app.root_jumps_enabled(),
                             initial_xy_displacement_filter=app.build_initial_xy_displacement_filter(inventory)))
            native_limits = None
            if args.backend == 'cuda':
                backend = evaluator.environments[EvaluationFidelity.LONG].transition.backend
                native_limits = dict(simulation=backend.batch_size, placement=backend.placement_batch_size)

            def prepare_batch(indices):
                return ([corpus[i]['state'] for i in indices], [corpus[i]['action'].copy() for i in indices])

            def invoke(batch):
                return evaluator.evaluate_full_scene_batch(*batch, EvaluationFidelity.LONG)

            def describe(results):
                return dict(failed=sum(r.failed for r in results),
                            rejections=dict(Counter(r.rejection_reason or 'none' for r in results)),
                            disturbance_trials=sum(len(r.diagnostics.get('place_robustness_trial_outcomes', ())) for r in results))
        setup_seconds = time.perf_counter() - setup_started
        warmup = measure_batches(plan[:1], invoke, prepare_batch, describe)
        measured = measure_batches(plan[1:], invoke, prepare_batch, describe)
        seconds = sum(r['seconds'] for r in measured)
        mcts.write_json(destination, dict(case=args.case, stage=args.stage, backend=args.backend,
            seed=args.seed, batch_size=args.batch_size, batches=len(measured),
            candidates=args.batch_size * len(measured), total_seconds=seconds,
            seconds_per_batch=seconds / len(measured), batches_per_second=len(measured) / seconds,
            candidates_per_second=args.batch_size * len(measured) / seconds,
            input_plan_sha256=plan_digest(plan), corpus_sha256=mcts.digest(protocol['cases'][args.case]['path']),
            core_native_sha256=mcts.digest(core._native.__file__), setup_seconds=setup_seconds,
            native_batch_configuration=native_limits,
            warmup=warmup, measurements=measured, workers=workers, capabilities=core.cuda_capabilities(),
            physical_profiles={name: _values(getattr(app, name)) for name in (
                'posegen_profile', 'simulation_profile', 'environment_profile', 'action_generation_profile')},
            inventory_profile=_values(app.inventory_profile)))
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if evaluator is not None:
            evaluator.close()


def summarize(protocol):
    pairs, groups = defaultdict(dict), defaultdict(list)
    for spec in protocol['trials']:
        result = json.loads(Path(spec['output']).read_text())
        for key in ('case', 'stage', 'backend', 'batch_size', 'seed', 'input_plan_sha256'):
            if result[key] != spec[key]:
                raise ValueError(f"trial {key} differs from prepared protocol")
        if result['batches'] != protocol['batches'] or result['candidates'] != protocol['batches'] * spec['batch_size']:
            raise ValueError('trial did not process exactly the prepared batch/candidate count')
        pairs[spec['case'], spec['stage'], spec['batch_size'], spec['seed']][spec['backend']] = result
        groups[spec['case'], spec['stage'], spec['batch_size']].append(result)
    for pair in pairs.values():
        cpu, gpu = pair['cpu'], pair['cuda']
        for key in ('input_plan_sha256', 'corpus_sha256', 'core_native_sha256', 'physical_profiles', 'inventory_profile'):
            if cpu[key] != gpu[key]:
                raise ValueError(f'CPU/CUDA {key} differs')
    rows = []
    for (case, stage, batch), results in groups.items():
        times = {backend: [r['total_seconds'] for r in results if r['backend'] == backend] for backend in ('cpu', 'cuda')}
        means = {backend: statistics.mean(values) for backend, values in times.items()}
        rows.append(dict(case=case, stage=stage, batch_size=batch, batches=protocol['batches'],
                         candidates=protocol['batches'] * batch, mean_total_seconds=means,
                         stdev_total_seconds={k: statistics.stdev(v) if len(v) > 1 else 0. for k, v in times.items()},
                         outcomes={backend: {key: sum(m.get(key, 0) for r in results if r['backend'] == backend
                             for m in r.get('measurements', ())) for key in ('valid', 'converged', 'failed', 'disturbance_trials')}
                             for backend in ('cpu', 'cuda')},
                         cpu_over_gpu_time=means['cpu'] / means['cuda']))
    return dict(groups=rows)


def run(output):
    protocol = json.loads((output / 'protocol.json').read_text())
    if protocol['python'] != sys.executable:
        raise ValueError('use the recorded Python interpreter')
    mcts.verify_inputs(protocol)
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       QT_QPA_PLATFORM='offscreen', MPLCONFIGDIR=str(output / 'mpl-cache'))
    for spec in protocol['trials']:
        mcts.verify_inputs(protocol)
        if Path(spec['output']).exists():
            raise FileExistsError(spec['output'])
        print(f"START {spec['case']} {spec['stage']} B={spec['batch_size']} seed={spec['seed']} {spec['backend']}", flush=True)
        with Path(spec['output']).with_suffix('.log').open('x') as log:
            subprocess.run(spec['command'], cwd=ROOT, env=environment, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    mcts.write_json(output / 'summary.json', summarize(protocol))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    preparation = commands.add_parser('prepare')
    preparation.add_argument('--source', type=Path, required=True)
    preparation.add_argument('--batch-sizes', nargs='+', type=mcts.positive, default=[32, 64, 128, 256])
    preparation.add_argument('--batches', type=mcts.positive, default=10)
    preparation.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    preparation.add_argument('--iterations', type=mcts.positive, default=4096, help='auxiliary MCTS only')
    execution = commands.add_parser('trial')
    execution.add_argument('--case', required=True)
    execution.add_argument('--stage', choices=('posegen', 'simulation'), required=True)
    execution.add_argument('--backend', choices=('cpu', 'cuda'), required=True)
    execution.add_argument('--batch-size', type=mcts.positive, required=True)
    execution.add_argument('--seed', type=int, required=True)
    commands.add_parser('run')
    commands.add_parser('summarize')
    for command in commands.choices.values():
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        if len(set(args.batch_sizes)) != len(args.batch_sizes) or len(set(args.seeds)) != len(args.seeds):
            parser.error('batch sizes and seeds must be unique')
        prepare(args)
    elif args.command == 'trial':
        trial(args)
    elif args.command == 'run':
        run(args.output.resolve())
    else:
        mcts.write_json(args.output / 'summary.json', summarize(json.loads((args.output / 'protocol.json').read_text())))


if __name__ == '__main__':
    main()
