from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.artifacts import write_json
from benchmarks.nonstationary import adaptation_diagnostic as diagnostic
from benchmarks.nonstationary.forked.protocol import Protocol
from benchmarks.nonstationary.forked.state import capture, file_digest, object_digest, save_state


def tiny_engine():
    policy = SimpleNamespace(model=torch.nn.Linear(2, 1), save=lambda path: None)
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=.001)
    policy.model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    engine = SimpleNamespace(policy=policy, optimizer=optimizer,
                             task_rng=np.random.default_rng(1), update_rng=np.random.default_rng(2))
    state = capture(policy, optimizer, engine.task_rng, engine.update_rng, [])
    return engine, state


def test_duration_checkpoints_include_original_control_and_extended_training():
    assert diagnostic.checkpoints(32) == [0, 8, 16, 24, 32]
    assert diagnostic.checkpoints(16) == [0, 8, 16]
    assert diagnostic.checkpoints(17) == [0, 8, 16, 17]


def test_runtime_check_only_tolerates_small_recorded_memory_reservations():
    original = {'vram_bytes': 8*2**30, 'device': 'RTX 5060', 'torch': 'same', 'train': {'group_size': 4}}
    current = {**original, 'vram_bytes': original['vram_bytes']-28*2**20}
    result = diagnostic.check_runtime(original, current)
    assert result['vram_delta_bytes'] == -28*2**20
    for bad in [{**current, 'device': 'other'}, {**current, 'torch': 'changed'},
                {**current, 'vram_bytes': 7*2**30}, {**current, 'train': {'group_size': 8}}]:
        with pytest.raises(ValueError, match='configuration differ'):
            diagnostic.check_runtime(original, bad)


def test_original_control_replay_rejects_any_changed_numerical_result():
    row = dict(trajectory_sha256='tokens', tasks=['a', 'b'], rollout_seed=17,
               pg_loss=.1, kl=.2, adv_std=.3, grad_norm=.4)
    diagnostic.assert_control_replay(row, deepcopy(row))
    for key in row:
        altered = deepcopy(row)
        altered[key] = 'different'
        with pytest.raises(RuntimeError, match=key):
            diagnostic.assert_control_replay(altered, row)


def test_eight_round_checkpoint_requires_identical_weights_and_adam_state():
    _, state = tiny_engine()
    marker = {'final_weights_sha256': object_digest(state['weights']),
              'final_optimizer_sha256': object_digest(state['optimizer'])}
    diagnostic.assert_checkpoint_replay(state, marker)
    for key in marker:
        changed = {**marker, key: 'different'}
        with pytest.raises(RuntimeError, match='checkpoint replay differs'):
            diagnostic.assert_checkpoint_replay(state, changed)


def test_resume_ignores_uncommitted_snapshot_but_rejects_corrupt_latest_commit(tmp_path):
    _, state = tiny_engine()
    for update in (2, 4):
        save_state(tmp_path/'snapshots'/f'u{update:04d}'/'state.pt', state,
                   {'identity': 'test', 'post_update': update})
    partial = tmp_path/'snapshots/u0006/state.pt'
    partial.parent.mkdir();partial.write_bytes(b'partial')
    restored, marker = diagnostic.latest_snapshot(tmp_path, 'test')
    assert marker['post_update'] == 4 and object_digest(restored) == object_digest(state)
    (tmp_path/'snapshots/u0004/state.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='state or its training identity changed'):
        diagnostic.latest_snapshot(tmp_path, 'test')


def test_pruning_keeps_probe_checkpoints_and_latest_only(tmp_path):
    _, state = tiny_engine()
    for update in (2, 4, 8, 10):
        save_state(tmp_path/'snapshots'/f'u{update:04d}'/'state.pt', state,
                   {'identity': 'test', 'post_update': update})
    diagnostic.prune_snapshots(tmp_path, {8, 10}, 'test')
    assert sorted(p.name for p in (tmp_path/'snapshots').iterdir()) == ['u0008', 'u0010']
    with pytest.raises(ValueError, match='ownership'):
        diagnostic.prune_snapshots(tmp_path, {8, 10}, 'other')


def test_pruning_never_follows_an_escaping_symlink(tmp_path):
    outside = tmp_path/'outside';outside.mkdir()
    write_json(outside/'state.json', {'identity': 'test', 'post_update': 2})
    base = tmp_path/'pilot/snapshots';base.mkdir(parents=True)
    (base/'u0002').symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match='escaped'):
        diagnostic.prune_snapshots(tmp_path/'pilot', set(), 'test')
    assert (outside/'state.json').exists()


def test_temperature_cells_share_exact_weights_and_leave_training_state_unchanged(tmp_path, monkeypatch):
    engine, state = tiny_engine()
    experiment = {'identity': 'test', 'splits': ['train', 'valid_seen'], 'temperatures': [.4, 1.]}
    weights = object_digest(state['weights'])
    calls = []
    def panel(policy, cfg, protocol, split, temperature):
        now = capture(policy, engine.optimizer, engine.task_rng, engine.update_rng, [])
        assert object_digest(now['weights']) == weights
        calls.append((split, temperature))
        with torch.no_grad():
            next(policy.model.parameters()).add_(1.)
        random.random();torch.rand(2);engine.task_rng.random()
        return {'split': split, 'temperature': temperature, 'tasks': [split+':a'],
                'success': .5, 'env_return': 0., 'repeats': []}
    monkeypatch.setattr(diagnostic, 'temperature_panel', panel)
    result = diagnostic.evaluate_snapshot(engine, state, SimpleNamespace(seed=10), Protocol(),
                                          experiment, tmp_path, 8)
    assert calls == [('train', .4), ('train', 1.), ('valid_seen', .4), ('valid_seen', 1.)]
    after = capture(engine.policy, engine.optimizer, engine.task_rng, engine.update_rng, [])
    assert object_digest(after) == object_digest(state)
    assert result['optimizer_steps'] == 16
    diagnostic.evaluate_snapshot(engine, state, SimpleNamespace(seed=10), Protocol(), experiment, tmp_path, 8)
    assert len(calls) == 4
    altered = deepcopy(state);next(iter(altered['weights'].values())).add_(1.)
    with pytest.raises(ValueError, match='different diagnostic checkpoint'):
        diagnostic.evaluate_snapshot(engine, altered, SimpleNamespace(seed=10), Protocol(), experiment, tmp_path, 8)


def test_failed_observer_restores_full_state_and_does_not_publish_partial_evaluation(tmp_path, monkeypatch):
    engine, state = tiny_engine()
    def panel(*args):
        with torch.no_grad():
            next(engine.policy.model.parameters()).add_(1.)
        raise RuntimeError('interrupted evaluation')
    monkeypatch.setattr(diagnostic, 'temperature_panel', panel)
    with pytest.raises(RuntimeError, match='interrupted evaluation'):
        diagnostic.evaluate_snapshot(engine, state, SimpleNamespace(seed=10), Protocol(),
            {'identity': 'test', 'splits': ['train'], 'temperatures': [.4]}, tmp_path, 8)
    assert object_digest(capture(engine.policy, engine.optimizer, engine.task_rng, engine.update_rng, [])) == object_digest(state)
    assert not (tmp_path/'evaluations/u0008.json').exists()


def test_complete_marker_requires_unchanged_evidence(tmp_path):
    write_json(tmp_path/'status.json', {'status': 'complete'})
    write_json(tmp_path/'complete.json', {'identity': 'test', 'updates': 32,
        'artifacts': {'status.json': file_digest(tmp_path/'status.json')}})
    assert diagnostic.verify_completed(tmp_path, {'identity': 'test', 'updates': 32})['updates'] == 32
    write_json(tmp_path/'status.json', {'status': 'running'})
    with pytest.raises(ValueError, match='evidence changed'):
        diagnostic.verify_completed(tmp_path, {'identity': 'test', 'updates': 32})
