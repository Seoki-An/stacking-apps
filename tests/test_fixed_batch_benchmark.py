"""Equal batch counts and inputs, checked without invoking a native solver."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import benchmark_excavator_fixed_batches as fixed
from benchmark_excavator_cuda_mcts import configured_profile, full_scene_profile, record_evaluation_batches
from stacking_common.profiles.mcts import load_mcts_profile
from stacking_excavator import ExcavatorApplication


def test_plan_has_exact_batch_count_and_no_repeated_candidate_within_batch():
    plan = fixed.batch_indices(300, 256, 10, 2)
    assert len(plan) == 10
    assert all(len(batch) == len(set(batch)) == 256 for batch in plan)
    assert plan == fixed.batch_indices(300, 256, 10, 2)
    assert plan != fixed.batch_indices(300, 256, 10, 1)
    with pytest.raises(ValueError, match='distinct requests'):
        fixed.batch_indices(64, 128, 10, 0)


def test_failed_candidates_do_not_shorten_the_number_of_batches():
    calls = []

    def invoke(batch):
        calls.append(batch)
        return [False] * len(batch)

    records = fixed.measure_batches([[0, 1], [2, 3], [4, 5]], invoke, list,
                                    lambda results: dict(failed=len(results)))
    assert len(calls) == len(records) == 3
    assert sum(r['candidates'] for r in records) == 6
    assert sum(r['failed'] for r in records) == 6


def test_incomplete_batch_is_rejected():
    with pytest.raises(ValueError, match='different number'):
        fixed.measure_batches([[0, 1]], lambda batch: [1], list, lambda results: {})


def test_cpu_solver_workers_preserve_input_order():
    class Solver:
        def solve(self, value):
            return value * 2

    with ThreadPoolExecutor(max_workers=3) as executor:
        values = fixed.solve_cpu_batch([Solver(), Solver(), Solver()], executor,
                                       [(i,) for i in range(10)])
    assert values == [i * 2 for i in range(10)]


def test_measurement_wrapper_forwards_full_scene_keyword():
    def evaluate(states, actions, fidelity, *, full_scene):
        assert full_scene is True
        return ['evaluated'] * len(actions)

    search = SimpleNamespace(_evaluate_transitions=evaluate)
    records = record_evaluation_batches(search)
    assert search._evaluate_transitions([1, 2], [3, 4], 'long', full_scene=True) == ['evaluated', 'evaluated']
    assert records == [dict(jobs=2, full_scene=True)]


def test_posegen_chunk_override_changes_resolved_instance_capacity():
    profile = load_mcts_profile(fixed.ROOT / 'apps/excavator/config/mcts_cuda.yml')
    options = SimpleNamespace(backend='cuda', seed=2, workers=2, posegen_batch_size=128,
                              iterations=None, generation_batch_size=None,
                              evaluation_batch_size=None, root_candidates=None)
    resolved = configured_profile(profile, options)
    assert resolved.parallel.posegen_capacity.batch == 128
    assert profile.parallel.posegen_capacity.batch == 1024


def test_full_scene_benchmark_does_not_mutate_platform_profile():
    profile = ExcavatorApplication.from_repository(fixed.ROOT).simulation_profile
    original = profile.placement.structural.freeze_radius
    assert full_scene_profile(profile).placement.structural.freeze_radius is None
    assert profile.placement.structural.freeze_radius == original


def test_fixed_preparation_never_invokes_search_or_native_work(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('prepare must not execute computation')

    monkeypatch.setattr(fixed.subprocess, 'run', forbidden)
    monkeypatch.setattr(ExcavatorApplication, 'build_mcts', forbidden)
    monkeypatch.setattr(ExcavatorApplication, 'build_pose_solver', forbidden)
    monkeypatch.setattr(ExcavatorApplication, 'load_inventory', forbidden)
    # The auxiliary preparer is tested against the real YAML in its own suite.
    def auxiliary(args):
        args.output.mkdir(parents=True)
        fixed.mcts.write_json(args.output / 'protocol.json', dict(
            input_sha256={}, python=fixed.sys.executable, status='prepared',
            cpu_workers=12, gpu_result_workers=2, seeds=args.seeds))

    monkeypatch.setattr(fixed.mcts, 'prepare', auxiliary)
    monkeypatch.setattr(fixed, 'load_corpus', lambda *a: [
        dict(state=SimpleNamespace(placed_object_indices=[])) for _ in range(4)])
    source = tmp_path / 'source.stack'
    source.write_bytes(b'recorded source')
    output = tmp_path / 'prepared'
    fixed.main(['prepare', '--source', str(source), '--output', str(output),
                '--batch-sizes', '2', '--batches', '3', '--seeds', '0'])
    protocol = json.loads((output / 'protocol.json').read_text())
    assert len(protocol['trials']) == 12
    assert protocol['batches'] == 3
    assert not list((output / 'runs').iterdir())
    assert not (output / 'summary.json').exists()
    fixed.mcts.verify_inputs(protocol)


def paired_results(tmp_path):
    specs = []
    for seed, seconds in enumerate((9., 15.)):
        for backend in ('cpu', 'cuda'):
            path = tmp_path / f'{backend}-{seed}.json'
            spec = dict(case='middle', stage='posegen', backend=backend, seed=seed,
                        batch_size=32, input_plan_sha256=f'plan-{seed}', output=str(path))
            result = dict(spec, batches=3, candidates=96,
                          total_seconds=seconds if backend == 'cpu' else seconds / 3,
                          corpus_sha256='same-corpus', core_native_sha256='same-native',
                          physical_profiles={'freeze_radius': None}, inventory_profile={'inventory_name': 'real'})
            fixed.mcts.write_json(path, result)
            specs.append(spec)
    return dict(trials=specs, batches=3)


def test_summary_uses_total_time_for_identical_work(tmp_path):
    summary = fixed.summarize(paired_results(tmp_path))
    row = summary['groups'][0]
    assert row['batches'] == 3 and row['candidates'] == 96
    assert row['mean_total_seconds'] == dict(cpu=12., cuda=4.)
    assert row['cpu_over_gpu_time'] == 3.


@pytest.mark.parametrize('change', ['batch_count', 'input_plan', 'physics', 'corpus'])
def test_summary_refuses_unequal_work_or_physics(tmp_path, change):
    protocol = paired_results(tmp_path)
    path = Path(protocol['trials'][1]['output'])
    result = json.loads(path.read_text())
    if change == 'batch_count':
        result['batches'] -= 1
    elif change == 'input_plan':
        result['input_plan_sha256'] = 'different'
    elif change == 'corpus':
        result['corpus_sha256'] = 'different'
    else:
        result['physical_profiles'] = {'freeze_radius': 3.}
    fixed.mcts.write_json(path, result)
    with pytest.raises(ValueError):
        fixed.summarize(protocol)
