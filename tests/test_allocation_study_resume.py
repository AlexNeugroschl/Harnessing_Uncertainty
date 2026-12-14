from contextlib import nullcontext
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.allocation_study import engine, storage
from benchmarks.allocation_study.protocol import preset, config, jobs
from benchmarks.allocation_study.reporting import report, compare, holm
from benchmarks.artifacts import write_json
from benchmarks.confidence.protocol import digest
from benchmarks.nonstationary.forked.state import capture, restore, object_digest, load_state
from empg.rollout import Step, Trajectory


class TinyEngine:
    interrupted_round = None

    def __init__(self, cfg, study):
        self.cfg, self.study = cfg, study
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        model = torch.nn.Linear(2, 1)
        def save(path):
            target = Path(path)
            target.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), target/'adapter.pt')
        self.policy = SimpleNamespace(model=model, measurements={}, without_probes=nullcontext, save=save)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, foreach=False)
        self.task_rng = np.random.default_rng(cfg.seed)
        self.update_rng = np.random.default_rng(cfg.seed+1)

    def capture(self, history):
        return capture(self.policy, self.optimizer, self.task_rng, self.update_rng, history)

    def restore(self, state):
        restore(state, self.policy, self.optimizer, self.task_rng, self.update_rng)

    def round(self, arm, iteration):
        task = self.study['schedules'][str(self.cfg.seed)][iteration-1]
        extra = random.random()+float(np.random.random())+self.task_rng.random()+self.update_rng.random()
        for _ in range(2):
            self.optimizer.zero_grad(set_to_none=True)
            value = self.policy.model(torch.randn(2, 2))
            ((value-1.).square().mean()*(1+self.cfg.advantage.curiosity.weight)+extra*0).backward()
            self.optimizer.step()
        if iteration == self.interrupted_round:
            raise RuntimeError('simulated process crash before commit')
        trajectories = [Trajectory(task, 0, [Step([1], [2], '', 'look', True, state_keys={'obs': 'end'})],
                                   won=bool(i % 2), init_keys={'obs': 'start'}) for i in range(4)]
        self.policy.measurements = {(task, i, 1): {'value': i} for i in range(4)}
        signature = digest({'seed': self.cfg.seed, 'iteration': iteration, 'task': task})
        return {'iteration': iteration, 'tasks': [task], 'trajectory_sha256': signature,
            'probe_sha256': signature, 'episodes': 4, 'optimizer_steps': 2,
            't_rollout': 1., 't_update': 1., 'success': .5, 'probe_response_tokens': 32,
            'executed_response_tokens': 8}, trajectories

    def close(self):
        pass


def fake_observe(e, state, tasks, temperature, sampling_seed):
    return {'temperature': temperature, 'sampling_seed': sampling_seed,
        'state_sha256': object_digest(state), 'success': .5, 'seconds': 1.,
        'per_task': [{'task': t, 'type': t.split(':')[0], 'won': bool(i % 2), 'steps': 2,
                      'invalid': 0, 'failed_actions': 0} for i, t in enumerate(tasks)]}


def make_study(monkeypatch, stage='overnight'):
    from benchmarks.confidence import engine as base
    monkeypatch.setattr(engine, 'Engine', TinyEngine)
    monkeypatch.setattr(engine, 'execution_identity', lambda cfg: {'device': 'cpu', 'vram_bytes': 0})
    monkeypatch.setattr(base, 'observe', fake_observe)
    design = preset(stage, 16)
    source = {'adapter': '/source', 'adapter_sha256': 'hash'}
    instance = TinyEngine(config('.', source, 'empg', design.seeds[0], design), {})
    # Each training seed initializes different tiny weights, unlike real SFT.
    # Force the same loaded weights while preserving independently seeded RNGs.
    weights = instance.capture([])['weights']
    original_init = TinyEngine.__init__
    def init(self, cfg, study):
        original_init(self, cfg, study)
        with torch.no_grad():
            for name, parameter in self.policy.model.named_parameters():
                parameter.copy_(weights[name])
    monkeypatch.setattr(TinyEngine, '__init__', init)
    tasks = [f'{kind}:{i}' for kind in 'abcdef' for i in range(4)]
    return {'identity': 'fixed-study', 'definition_identity': 'fixed-definition', 'design': design.to_dict(),
        'source': source, 'arms': list(design.arms), 'checkpoints': design.checkpoints, 'blocks': design.blocks,
        'initial_weights_sha256': object_digest(weights), 'runtime': {'device': 'cpu', 'vram_bytes': 0},
        'forecast': {'round_reserve_seconds': 0.}, 'primary': 'test contrast',
        'schedules': {str(s): ['training']*16 for s in design.seeds},
        'tasks': {'development': tasks, 'confirmation': [f'{k}:confirmation{i}' for k in 'abcdef' for i in range(16)]
                  if stage == 'long' else [],
                  'train_probe_by_seed': {str(s): tasks[:12] for s in design.seeds}}}


def test_crash_before_commit_replays_full_state_and_publishes_identical_final_history(tmp_path, monkeypatch):
    study = make_study(monkeypatch)
    continuous, interrupted = tmp_path/'continuous', tmp_path/'interrupted'
    engine.train_branch(continuous, study, 'action', 50, 16)
    monkeypatch.setattr(TinyEngine, 'interrupted_round', 7)
    with pytest.raises(RuntimeError, match='simulated process crash'):
        engine.train_branch(interrupted, study, 'action', 50, 16)
    assert (interrupted/'branches/action_s50/snapshots/u0006/state.json').exists()
    monkeypatch.setattr(TinyEngine, 'interrupted_round', None)
    engine.train_branch(interrupted, study, 'action', 50, 16)
    identity = digest({'study': study['identity'], 'seed': 50, 'arm': 'action'})
    values = [load_state(p/'branches/action_s50/snapshots/u0016/state.pt', identity)[0]
              for p in (continuous, interrupted)]
    assert object_digest(values[0]) == object_digest(values[1])
    engine.verify_complete(interrupted/'branches/action_s50', study)
    assert len(list((interrupted/'branches/action_s50/snapshots').glob('u*/state.json'))) == 2


def test_evaluation_resumes_only_missing_chunks_and_detects_tampering(tmp_path, monkeypatch):
    from benchmarks.confidence import engine as base
    study = make_study(monkeypatch)
    design = preset('overnight', 16)
    e = TinyEngine(config('.', study['source'], 'empg', 50, design), study)
    state = e.capture([])
    calls = []
    def interrupted(e, state, tasks, temperature, seed):
        calls.append(list(tasks))
        if len(calls) == 2:
            raise RuntimeError('evaluation crash')
        return fake_observe(e, state, tasks, temperature, seed)
    monkeypatch.setattr(base, 'observe', interrupted)
    with pytest.raises(RuntimeError, match='evaluation crash'):
        storage.evaluate_cell(e, state, study['tasks']['development'], 1., tmp_path/'cell', study)
    assert (tmp_path/'cell/chunk_0000.json').exists()
    def recovered(*args):
        calls.append(list(args[2]))
        return fake_observe(*args)
    monkeypatch.setattr(base, 'observe', recovered)
    cell = storage.evaluate_cell(e, state, study['tasks']['development'], 1., tmp_path/'cell', study)
    assert len(calls) == 3 and len(calls[-1]) == 8
    assert cell['success'] == .5
    path = tmp_path/'cell/chunk_0000.json'
    value = json.loads(path.read_text());value['score']['success'] = 0.
    write_json(path, value)
    with pytest.raises(ValueError, match='missing or changed'):
        storage.evaluate_cell(e, state, study['tasks']['development'], 1., tmp_path/'cell', study)


def test_complete_pilot_report_and_partial_cohort_rules(tmp_path, monkeypatch):
    study = make_study(monkeypatch)
    engine.frozen_baseline(tmp_path, study)
    for job in jobs(study):
        engine.train_branch(tmp_path, study, **job)
    result = report(tmp_path, study, verify=True, plot=False)
    assert result['complete'] and len(result['runs']) == 12
    assert result['readiness']['learning_signal_observed'] is False
    assert all(r['development_auc'] == .5 for r in result['runs'])
    (tmp_path/'branches/action_s50/complete.json').unlink()
    assert not report(tmp_path, study, verify=True, plot=False)['complete']


def test_confirmation_cannot_begin_before_all_conditions_finish(tmp_path, monkeypatch):
    study = make_study(monkeypatch, 'long')
    with pytest.raises(FileNotFoundError):
        engine.frozen_baseline(tmp_path, study, confirmation=True)
    assert not (tmp_path/'frozen').exists()


def test_full_eight_method_eight_seed_confirmation_and_frozen_reference(tmp_path, monkeypatch):
    study = make_study(monkeypatch, 'long')
    engine.frozen_baseline(tmp_path, study)
    for job in jobs(study):
        engine.train_branch(tmp_path, study, **job)
    assert not (tmp_path/'training_complete.json').exists()
    engine.frozen_baseline(tmp_path, study, confirmation=True)
    assert (tmp_path/'training_complete.json').exists()
    for seed in study['design']['seeds']:
        for arm in study['arms']:
            engine.confirm_branch(tmp_path, study, arm, seed)
    result = report(tmp_path, study, verify=True, plot=False)
    assert result['complete'] and len(result['runs']) == 64
    assert len(result['effects']) == 8
    assert sum(e['priority'] == 'primary' for e in result['effects']) == 1
    assert all(e['n_seeds'] == 8 and e['n_tasks'] == 96 for e in result['effects'])
    assert len(result['final_success']) == 10
    assert all(e['mean_delta'] == 0 for e in result['effects'])
    assert result['frozen_sft_success']['confirmation_t1.0'] == .5
    (tmp_path/'branches/token_s60/complete.json').unlink()
    result = report(tmp_path, study, verify=True, plot=False)
    assert not result['complete']
    assert not any(e['control'] == 'token' for e in result['effects'])


def test_crossed_uncertainty_and_complete_seed_requirement():
    def cells(win):
        return [{'seed': s, 'per_task': [{'task': f'{k}:{i}', 'type': k, 'won': win}
            for k in 'abcdef' for i in range(4)]} for s in range(6)]
    result = compare(cells(False), cells(True), bootstrap=100)
    assert result['mean_delta'] == 1.
    assert result['seed_deltas'] == [1.]*6
    assert result['exact_sign_flip_p'] == 2/64
    assert result['degenerate_observed_differences']
    with pytest.raises(ValueError, match='complete'):
        compare(cells(False)[:4], cells(True)[:4], bootstrap=100)
    assert holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])
