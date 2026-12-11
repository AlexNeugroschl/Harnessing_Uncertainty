"""Study-level integrity, budgeting and interrupted execution on a tiny CPU model."""
from dataclasses import replace
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.artifacts import write_json
from benchmarks.confidence.protocol import (
    ARMS, Protocol, arm_config, checkpoints, digest, select_workload, specs,
)
from benchmarks.confidence.reporting import normalized_auc, report
from benchmarks.confidence.runner import Budget, read_canonical
from benchmarks.confidence import engine
from benchmarks.nonstationary.forked.state import capture, restore, object_digest, load_state


def test_runtime_freezes_balanced_workload_and_preserves_three_seeds():
    p = Protocol()
    profile = {'round_seconds': [100., 110., 105.],
               'evaluation_seconds_per_task': [2., 3.], 'startup_seconds': 30.}
    workload = select_workload(p, profile, 1000.)
    assert workload['predicted_total_seconds'] <= 12*3600*.95
    u = workload['updates']
    assert workload['checkpoints'] == [0, u//2, u]
    jobs = list(specs(p, u))
    assert len(jobs) == 24
    assert {j['target'] for j in jobs[:12]} == {u//2}
    for seed in p.seeds:
        for arm in ARMS:
            assert [j['target'] for j in jobs if j['seed'] == seed and j['arm'] == arm] == [u//2, u]
    with pytest.raises(RuntimeError, match='no arm or seed was dropped'):
        select_workload(p, {**profile, 'round_seconds': [1000.]}, 40000.)


@pytest.mark.parametrize('change', [
    {'hours': float('nan')}, {'seeds': (1, 1, 2)}, {'pilot_seed': 10},
    {'min_updates': 6}, {'timing_margin': float('nan')}, {'completion_reserve': .5},
])
def test_invalid_protocol_rejected(change):
    with pytest.raises(ValueError):
        replace(Protocol(), **change).validate()


def test_configs_only_differ_in_the_predeclared_curiosity_terms(tmp_path):
    from empg.config import config_dict
    comparable = []
    for arm in ARMS:
        cfg = arm_config(arm, tmp_path, 10, 16)
        assert cfg.train.iterations == 16 and cfg.train.group_size == 4
        assert cfg.train.games_per_iter == 2 and cfg.env['workers'] == 4
        assert cfg.policy.temperature == cfg.policy.top_p == 1.
        assert cfg.advantage.zeta > 0 and cfg.advantage.use_g and cfg.advantage.use_f
        value = config_dict(cfg)
        value.pop('name');value['advantage'].pop('curiosity')
        comparable.append(value)
    assert all(c == comparable[0] for c in comparable)


def test_budget_is_cumulative_across_resumes_and_does_not_reset(tmp_path):
    now = [0.]
    path = tmp_path/'budget.json'
    with Budget(path, 'study', 1., clock=lambda: now[0]) as budget:
        now[0] = 100.
        assert budget.spent == 100. and budget.remaining == 3500.
    now[0] = 5000.  # Inactive time is not charged to training.
    with Budget(path, 'study', 1., clock=lambda: now[0]) as budget:
        now[0] += 50.
        assert budget.spent == 150. and budget.remaining == 3450.
    with pytest.raises(ValueError, match='different study'):
        Budget(path, 'other', 1.)


def test_auc_uses_the_whole_fixed_grid_and_canonical_plan_rejects_changes(tmp_path):
    assert normalized_auc([(0, 0.), (4, .5), (8, 1.)], 8) == .5
    with pytest.raises(ValueError, match='complete frozen'):
        normalized_auc([(0, 0.), (8, 1.)], 8)
    value = {'protocol': 'test'}
    value['identity'] = digest(value)
    path = tmp_path/'plan.json';write_json(path, value)
    assert read_canonical(path) == value
    value['protocol'] = 'changed';write_json(path, value)
    with pytest.raises(ValueError, match='definition changed'):
        read_canonical(path)


class TinyPolicy:
    def __init__(self, cfg):
        self.model = torch.nn.Linear(2, 1)
        self.cfg = cfg

    def save(self, path):
        destination = Path(path);destination.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), destination/'adapter.pt')


class TinyEngine:
    def __init__(self, cfg, study):
        self.cfg, self.study = cfg, study
        random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed)
        self.policy = TinyPolicy(cfg.policy)
        self.optimizer = torch.optim.AdamW(self.policy.model.parameters(), lr=cfg.train.lr, foreach=False)
        self.task_rng = np.random.default_rng(cfg.seed)
        self.update_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 1]))

    def capture(self, history):
        return capture(self.policy, self.optimizer, self.task_rng, self.update_rng, history)

    def restore(self, state):
        restore(state, self.policy, self.optimizer, self.task_rng, self.update_rng)

    def step(self, iteration):
        chosen = self.task_rng.choice(4, 2, replace=False).tolist()
        draw = float(self.update_rng.random())+random.random()+float(np.random.random())
        for _ in range(2):
            self.optimizer.zero_grad(set_to_none=True)
            (self.policy.model(torch.randn(2, 2)).square().mean()+draw*0).backward()
            self.optimizer.step()
        return {'iteration': iteration, 'tasks': chosen, 'rollout_seed': iteration,
            'trajectory_sha256': digest({'seed': self.cfg.seed, 'iteration': iteration, 'tasks': chosen}),
            'optimizer_steps': 2, 'episodes': self.cfg.train.games_per_iter*self.cfg.train.group_size, 'n_steps': 16,
            'intrinsic_effective_abs': self.cfg.advantage.curiosity.weight, 'success': .5,
            't_rollout': 1., 't_update': 1.}

    def close(self):
        pass


def fake_observe(e, state, tasks, temperature, seed):
    return {'temperature': temperature, 'sampling_seed': seed, 'success': .5,
        'per_task': [{'task': t, 'won': bool(i % 2), 'steps': 2, 'invalid': 0} for i, t in enumerate(tasks)],
        'seconds': 1., 'state_sha256': object_digest(state)}


def tiny_study(monkeypatch):
    monkeypatch.setattr(engine, 'Engine', TinyEngine)
    monkeypatch.setattr(engine, 'observe', fake_observe)
    monkeypatch.setattr(engine, 'execution_identity', lambda cfg: {'vram_bytes': 0, 'device': 'cpu'})
    return {'identity': 'test', 'protocol': Protocol().to_dict(),
        'runtime': {'vram_bytes': 0, 'device': 'cpu'},
        'workload': {'updates': 8, 'checkpoints': [0, 4, 8]},
        'tasks': {'development': ['dev1', 'dev2'], 'confirmation': ['final1', 'final2']}}


@pytest.mark.parametrize('games_per_round', [1, 2])
def test_all_arms_resume_and_report_only_complete_paired_cohorts(tmp_path, monkeypatch, games_per_round):
    study = tiny_study(monkeypatch)
    study['workload']['training_episodes_per_round'] = 4*games_per_round
    p = Protocol()
    for job in specs(p, 8):
        cfg = arm_config(job['arm'], tmp_path, job['seed'], 8)
        cfg = replace(cfg, train=replace(cfg.train, games_per_iter=games_per_round))
        engine.run_branch(tmp_path, study, **job, cfg=cfg)
    result = report(tmp_path, study, plot=False)
    assert result['complete'] and len(result['runs']) == 12
    assert len(result['effects']) == 9
    assert all(e['paired_seed_deltas'] == [0., 0., 0.] for e in result['effects'])
    assert all(r['training_episodes'] == 32*games_per_round for r in result['runs'])
    study['additional_contrasts'] = [['empg_cur_uncertain', 'empg_cur_constant', 'secondary']]
    assert len(report(tmp_path, study, plot=False)['effects']) == 12
    # A completed branch is verified instead of retrained.
    engine.run_branch(tmp_path, study, 10, 'empg', 8)
    marker = tmp_path/'branches/empg_cur_matched_s12/complete.json'
    marker.unlink()
    partial = report(tmp_path, study, plot=False)
    assert not partial['complete']
    assert all(e['control'] != 'empg_cur_matched' for e in partial['effects'])


def test_interrupted_evaluation_resumes_from_committed_optimizer_state(tmp_path, monkeypatch):
    study = tiny_study(monkeypatch)
    continuous, resumed = tmp_path/'continuous', tmp_path/'resumed'
    engine.run_branch(continuous, study, 10, 'empg', 8)
    def fail_at_midpoint(e, state, *args):
        if len(state['history']) == 4:
            raise RuntimeError('simulated interruption')
        return fake_observe(e, state, *args)
    monkeypatch.setattr(engine, 'observe', fail_at_midpoint)
    with pytest.raises(RuntimeError, match='simulated'):
        engine.run_branch(resumed, study, 10, 'empg', 8)
    assert (resumed/'branches/empg_s10/snapshots/u0004/state.json').exists()
    assert not (resumed/'branches/empg_s10/evaluations/u0004.json').exists()
    monkeypatch.setattr(engine, 'observe', fake_observe)
    engine.run_branch(resumed, study, 10, 'empg', 8)
    identity = digest({'study': study['identity'], 'seed': 10, 'arm': 'empg'})
    states = [load_state(r/'branches/empg_s10/snapshots/u0008/state.pt', identity)[0]
              for r in (continuous, resumed)]
    assert object_digest(states[0]) == object_digest(states[1])
    # A completed evidence file cannot be silently edited.
    (resumed/'branches/empg_s10/metrics.json').write_text('[]')
    with pytest.raises(ValueError, match='missing or changed'):
        engine.verify_branch(resumed/'branches/empg_s10', study, 10, 'empg')


def test_real_observer_restores_state_and_temperature_on_failure(monkeypatch):
    e = TinyEngine(arm_config('empg', '.', 10, 8), {})
    state = e.capture([])
    original = e.policy.cfg
    from contextlib import nullcontext
    e.policy.generation = nullcontext
    e.policy.sampling = lambda _: nullcontext()
    e.bench = SimpleNamespace(task_type=lambda _: 'test')
    def broken(*args, **kwargs):
        torch.rand(3);e.task_rng.random();e.optimizer.param_groups[0]['lr'] = 9.
        raise RuntimeError('failed observer')
    monkeypatch.setattr(engine, 'run_episodes', broken)
    with pytest.raises(RuntimeError, match='failed observer'):
        engine.observe(e, state, ['task'], .4, 17)
    assert e.policy.cfg == original
    assert object_digest(e.capture([])) == object_digest(state)


def test_completed_report_binds_shared_baseline_and_first_rollout(tmp_path, monkeypatch):
    study = tiny_study(monkeypatch)
    for arm in ARMS:
        engine.run_branch(tmp_path, study, 10, arm, 8)
    marker_path = tmp_path/'branches/empg_cur_matched_s10/complete.json'
    marker = json.loads(marker_path.read_text())
    marker['first_rollout_sha256'] = 'different';write_json(marker_path, marker)
    with pytest.raises(RuntimeError, match='first rollout'):
        report(tmp_path, study, plot=False)
    marker['first_rollout_sha256'] = digest({'seed': 10, 'iteration': 1,
        'tasks': json.loads((tmp_path/'branches/empg_s10/metrics.json').read_text())[0]['tasks']})
    write_json(marker_path, marker)
    base_path = tmp_path/'baselines/s10.json'
    base = json.loads(base_path.read_text());base['success'] = 1.;write_json(base_path, base)
    with pytest.raises(ValueError, match='initial evaluation'):
        report(tmp_path, study, plot=False)


def test_pinned_model_identity_detects_local_tensor_changes(tmp_path, monkeypatch):
    (tmp_path/'model.safetensors').write_bytes(b'base model')
    (tmp_path/'config.json').write_text('{}')
    monkeypatch.setattr(engine, 'runtime_identity', lambda cfg: {'resolved_model_source': str(tmp_path)})
    monkeypatch.setattr(engine.importlib.metadata, 'version', lambda _: 'fixed')
    first = engine.execution_identity(None)
    (tmp_path/'model.safetensors').write_bytes(b'changed model')
    second = engine.execution_identity(None)
    assert first['base_model_files'] != second['base_model_files']


def test_prerequisite_failure_does_not_launch_gpu_work(tmp_path, monkeypatch):
    from benchmarks.confidence import runner
    monkeypatch.setattr(runner, 'mechanism_ready', lambda: None)
    args = runner.parser().parse_args(['--no-wait'])
    with pytest.raises(RuntimeError, match='not complete'):
        runner.wait_for_mechanism(args)
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **kw:
                        SimpleNamespace(stdout='123, active training worker\n'))
    with pytest.raises(RuntimeError, match='already active'):
        runner.require_idle_gpu(wait_seconds=0)


def test_gpu_handoff_waits_for_context_release_without_ignoring_busy_processes(monkeypatch):
    from benchmarks.confidence import runner
    now = [0.]
    outputs = iter(['4073, [Not Found]\n', '4073, [Not Found]\n', ''])
    monkeypatch.setattr(runner.shutil, 'which', lambda _: '/mock/nvidia-smi')
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout=next(outputs)))
    runner.require_idle_gpu(wait_seconds=10, clock=lambda: now[0], sleep=lambda dt: now.__setitem__(0, now[0]+dt))
    assert now[0] == 4.


def failed_preparation(root):
    from benchmarks.nonstationary.forked.state import file_digest
    definition = {'protocol': Protocol().to_dict(), 'code': {'historical': True}}
    definition['identity'] = digest(definition)
    write_json(root/'definition.json', definition)
    directory = root/'preparation';directory.mkdir(exist_ok=True)
    (directory/'evidence.bin').write_bytes(b'saved pilot evidence')
    score = {'success': 0., 'per_task': [{'won': False} for _ in range(6)]}
    profile = {'identity': definition['identity'], 'passed': False, 'replay_passed': True,
        'memory_check': {'passed': True}, 'successful_training_episodes': 1,
        'training': [{'episodes': 8, 'success': 1/8 if i == 5 else 0.} for i in range(8)],
        'initial_development': score, 'final_development': score,
        'round_seconds': [450., 517.], 'evaluation_seconds_per_task': [39., 35.],
        'startup_seconds': 97., 'artifacts': {'evidence.bin': file_digest(directory/'evidence.bin')}}
    write_json(directory/'profile.json', profile)
    write_json(root/'budget.json', {'identity': definition['identity'], 'spent_seconds': 4774.})
    return definition, profile


def test_failed_pilot_diagnosis_keeps_the_gate_and_exposes_budget_shortfall(tmp_path):
    from benchmarks.confidence.preparation import qualification, report_preparation
    definition, profile = failed_preparation(tmp_path)
    original = (tmp_path/'preparation/profile.json').read_bytes()
    q = qualification(profile)
    assert q['failed_checks'] == ['development_has_success']
    assert q['training_episodes'] == 64 and q['successful_training_episodes'] == 1
    result = report_preparation(tmp_path, definition)
    assert not result['costs']['minimum_fits']
    assert result['costs']['minimum_total_seconds'] > 24*3600
    assert (tmp_path/'preparation/profile.json').read_bytes() == original
    (tmp_path/'preparation/evidence.bin').write_bytes(b'changed')
    with pytest.raises(ValueError, match='missing or changed'):
        report_preparation(tmp_path, definition)


def test_known_failed_pilot_stops_before_loading_model_or_using_gpu(tmp_path, monkeypatch):
    from benchmarks.confidence import runner
    from benchmarks.confidence.preparation import PreparationRejected
    failed_preparation(tmp_path)
    monkeypatch.setattr(runner, 'definition', lambda *_: pytest.fail('should not create a new design'))
    monkeypatch.setattr(runner, 'wait_for_mechanism', lambda *_: pytest.fail('should not launch GPU work'))
    with pytest.raises(PreparationRejected, match='1/64.*0/6'):
        runner.run(runner.parser().parse_args([]), tmp_path)
    assert json.loads((tmp_path/'system_run.json').read_text())['status'] == 'qualification_failed'


def test_preflight_failure_is_recorded_instead_of_leaving_waiting_status(tmp_path, monkeypatch):
    from benchmarks.confidence import runner
    definition = {'protocol': Protocol().to_dict()};definition['identity'] = digest(definition)
    monkeypatch.setattr(runner, 'definition', lambda *_: definition)
    monkeypatch.setattr(runner, 'wait_for_mechanism', lambda *_: {'identity': 'mechanism'})
    def busy():
        raise RuntimeError('GPU remains occupied')
    monkeypatch.setattr(runner, 'require_idle_gpu', busy)
    with pytest.raises(RuntimeError, match='GPU remains'):
        runner.run(runner.parser().parse_args([]), tmp_path)
    state = json.loads((tmp_path/'system_run.json').read_text())
    assert state['status'] == 'failed' and state['error'] == 'GPU remains occupied'
    assert not (tmp_path/'budget.json').exists()


def test_parent_surfaces_worker_qualification_error_instead_of_only_exit_code(tmp_path, monkeypatch, capsys):
    from benchmarks.confidence import runner
    from benchmarks import process
    from benchmarks.confidence.preparation import PreparationRejected, rejection_message
    reference = tmp_path/'reference'
    reference.mkdir()
    definition, profile = failed_preparation(reference)
    root = tmp_path/'run';root.mkdir()
    monkeypatch.setattr(runner, 'definition', lambda *_: definition)
    monkeypatch.setattr(runner, 'wait_for_mechanism', lambda *_: {'identity': 'mechanism'})
    monkeypatch.setattr(runner, 'require_idle_gpu', lambda: None)
    monkeypatch.setattr(runner.shutil, 'disk_usage', lambda _: SimpleNamespace(free=50*2**30))
    def worker_failed(command, timeout):
        failed_preparation(root)
        write_json(root/'logs/preparation.failure.json', {'identity': definition['identity'],
            'kind': 'PreparationRejected', 'message': rejection_message(profile)})
        raise runner.subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(process, 'run_process', worker_failed)
    with pytest.raises(PreparationRejected, match='1/64.*0/6'):
        runner.run(runner.parser().parse_args([]), root)
    assert '1/64' in capsys.readouterr().err
    assert json.loads((root/'system_run.json').read_text())['status'] == 'qualification_failed'
