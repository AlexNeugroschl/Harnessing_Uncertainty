from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.allocation_study.protocol import Design, preset, config, balanced, schedule, jobs, definition, final_temperatures
from benchmarks.allocation_study.runner import allowance, parser
from benchmarks.artifacts import write_json


def test_workloads_are_fixed_and_separate_from_time_allowance(tmp_path):
    pilot, long = preset('overnight'), preset('long')
    assert len(pilot.seeds) == 3 and len(pilot.arms) == 4 and pilot.rounds == 16
    assert len(long.seeds) == 8 and len(long.arms) == 8 and long.rounds == 40
    draft = {'identity': 'science', 'design': long.to_dict()}
    assert allowance(tmp_path, draft, None) == 192.
    assert allowance(tmp_path, draft, 192.) == 192.
    assert allowance(tmp_path, draft, None) == 192.
    assert draft['design'] == long.to_dict()
    assert sum(len(final_temperatures(a, long)) for a in long.arms) == 10
    assert final_temperatures('action', long) == final_temperatures('uniform', long) == (1., .4)
    assert all(final_temperatures(a, long) == (1.,) for a in long.arms if a not in ('action', 'uniform'))
    with pytest.raises(ValueError):
        allowance(tmp_path, {'identity': 'other'}, 144.)
    with pytest.raises(ValueError):
        replace(long, seeds=long.seeds[:4]).validate()
    legacy = long.to_dict()
    legacy.pop('protocol_version')
    with pytest.raises(ValueError, match='separate root'):
        Design.from_dict(legacy)


def test_conditions_preserve_sampling_hardware_and_emp_g_terms(tmp_path):
    d = preset('long')
    source = {'adapter': '/saved', 'adapter_sha256': 'hash'}
    for arm in d.arms:
        cfg = config(tmp_path, source, arm, 30, d)
        assert cfg.policy.temperature == cfg.policy.top_p == 1.
        assert cfg.policy.micro_batch_size == cfg.policy.score_batch_size == 2
        assert cfg.train.games_per_iter == 1 and cfg.train.group_size == 4
        assert cfg.train.initial_adapter == '/saved'
        assert cfg.train.initial_adapter_sha256 == 'hash'
        assert cfg.train.mini_batches == 2 and cfg.train.iterations == 40
        assert cfg.advantage.curiosity.weight == (0. if arm in ('empg', 'grpo') else .3 if arm == 'covgpo' else .005)
        assert cfg.advantage.method == ('grpo' if arm in ('grpo', 'covgpo') else 'empg')
        if arm not in ('grpo', 'covgpo'):
            assert cfg.advantage.use_g and cfg.advantage.use_f and cfg.advantage.zeta > 0


def test_family_balanced_panels_schedules_and_rotated_complete_cohort():
    bench = SimpleNamespace(task_type=lambda t: t.split(':')[0])
    tasks = [f'{kind}:{i}' for kind in 'abcdef' for i in range(40)]
    selected = balanced(tasks, bench, 24, 9)
    assert all(sum(t.startswith(k) for t in selected) == 4 for k in 'abcdef')
    d = preset('long')
    stream = schedule(tasks, bench, d, 30)
    assert len(stream) == 40 and len(set(stream)) == 40
    assert all(len({t[0] for t in stream[i:i+6]}) == 6 for i in range(0, 36, 6))
    study = {'design': d.to_dict(), 'arms': list(d.arms), 'blocks': d.blocks}
    workload = list(jobs(study))
    assert len(workload) == 8*8*4
    assert all(j['target'] == 10 for j in workload[:64])
    assert workload[8]['arm'] == d.arms[1]


def test_confirmation_retains_96_tasks_when_two_families_have_only_15_available():
    bench = SimpleNamespace(task_type=lambda t: t.split(':')[0])
    capacities = dict(a=15, b=15, c=18, d=20, e=21, f=27)
    tasks = [f'{kind}:{i}' for kind, count in capacities.items() for i in range(count)]
    with pytest.raises(ValueError, match='Not enough'):
        balanced(tasks, bench, 96, 7)
    chosen = balanced(tasks, bench, 96, 7, capacity_aware=True)
    assert len(chosen) == len(set(chosen)) == 96
    counts = {k: sum(t.startswith(k+':') for t in chosen) for k in capacities}
    assert counts['a'] == counts['b'] == 15
    assert min(counts.values()) == 15 and max(counts.values()) == 17


def test_panel_selection_excludes_all_previous_and_pilot_games(tmp_path, monkeypatch):
    from empg.envs import base
    from benchmarks.allocation_study import protocol
    splits = {}
    for split, count in [('train', 220), ('valid_seen', 24), ('valid_unseen', 24)]:
        splits[split] = []
        for kind in 'abcdef':
            for i in range(count):
                path = tmp_path/split/kind/str(i)/'game.tw-pddl'
                write_json(path, {})
                write_json(path.parent/'traj_data.json', {})
                splits[split].append(str(path))
    class Bench:
        def tasks(self, split):
            return splits[split]
        def task_type(self, path):
            return Path(path).parents[1].name
        def close(self):
            pass
    monkeypatch.setattr(base, 'make_benchmark', lambda *a, **kw: Bench())
    monkeypatch.setattr(protocol, 'code_manifest', lambda: {})
    source = {'adapter': '/sft', 'adapter_sha256': 'hash', 'weights_sha256': 'tensors',
              'supervised_tasks': splits['train'][:4], 'previous_development_tasks': splits['valid_seen'][:4]}
    history = {'identity': 'old', 'tasks': {'confirmation': splits['valid_unseen'][:6],
                                         'development': splits['valid_seen'][4:8]}}
    pilot = definition(tmp_path, source, preset('overnight'), history)
    long = definition(tmp_path, source, preset('long'), history, pilot)
    for panel in ('train', 'development', 'calibration_train'):
        assert not set(pilot['tasks'][panel]) & set(long['tasks'][panel])
    assert pilot['tasks']['calibration'] == long['tasks']['calibration']
    assert not set(long['tasks']['confirmation']) & set(history['tasks']['confirmation'])
    assert len(long['tasks']['confirmation']) == 96
    assert not pilot['tasks']['confirmation']
    for seed, probe in long['tasks']['train_probe_by_seed'].items():
        assert set(probe) <= set(long['schedules'][seed])
