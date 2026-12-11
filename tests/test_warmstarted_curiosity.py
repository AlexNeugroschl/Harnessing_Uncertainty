"""Common-adapter initialization, disjoint task panels and hardware-only budgeting."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.artifacts import write_json
from benchmarks.confidence.protocol import ARMS, Protocol
from benchmarks.warmstarted.protocol import HARDWARE, allocate, config, definition
from benchmarks.warmstarted.calibration import select_hardware, numerical_match


def source():
    return {'adapter': '/saved/adapter', 'adapter_sha256': 'adapter-hash',
            'supervised_tasks': [], 'previous_development_tasks': []}


def test_every_arm_uses_identical_hardware_and_common_adapter(tmp_path):
    from empg.config import config_dict
    comparable = []
    for arm in ARMS:
        cfg = config(tmp_path, source(), arm, 10, 24, 'expanded')
        assert cfg.train.initial_adapter == '/saved/adapter'
        assert cfg.train.initial_adapter_sha256 == 'adapter-hash'
        assert cfg.train.lr == 3e-6 and cfg.train.mini_batches == 2
        assert cfg.train.games_per_iter == 1 and cfg.train.group_size == 4
        assert cfg.policy.micro_batch_size == cfg.policy.score_batch_size == 8
        assert cfg.policy.micro_batch_tokens == 4096
        assert cfg.policy.max_new_tokens == 512 and cfg.train.max_steps == 50
        assert cfg.advantage.use_g and cfg.advantage.use_f and cfg.advantage.zeta > 0
        value = config_dict(cfg)
        value.pop('name');value['advantage'].pop('curiosity')
        comparable.append(value)
    assert all(c == comparable[0] for c in comparable)


def test_hardware_selection_requires_memory_and_numerical_checks_and_useful_speedup():
    reference = {'passed': True, 'median_seconds': 10.}
    for candidate, expected in [({'passed': False, 'median_seconds': 5.}, 'reference'),
                                ({'passed': True, 'median_seconds': 9.8}, 'reference'),
                                ({'passed': True, 'median_seconds': 8.}, 'expanded')]:
        assert select_hardware({'reference': reference, 'expanded': candidate}) == expected
    with pytest.raises(RuntimeError, match='Reference'):
        select_hardware({'reference': {'passed': False}})
    row = dict(pg_loss=.1, entropy_mean=.2, adv_std=.3, grad_norm=.4)
    assert numerical_match(row, dict(row))
    assert not numerical_match(row, {**row, 'grad_norm': .8})


def profile():
    return {'startup_seconds': 60., 'checkpoint_seconds': 1., 'rates': {
        'rollout_per_action': .08, 'update_per_action': .10,
        'eval_bulk_per_action': .08, 'eval_tail_per_action': .16}}


def test_allocation_prices_full_horizons_and_does_not_shrink_cohort():
    p = Protocol(hours=12., timing_margin=1.25)
    plan = allocate(p, profile(), 600.)
    assert plan['predicted_total_seconds'] <= 12*3600*.95
    assert plan['checkpoints'] == [0, plan['updates']//2, plan['updates']]
    assert plan['optimizer_steps_per_arm_seed'] == 2*plan['updates']
    assert plan['round_seconds_with_margin'] == (200*.18+1)*1.25
    assert plan['training_episodes_per_arm_seed'] == 4*plan['updates']
    with pytest.raises(RuntimeError, match='balanced workload'):
        allocate(replace(p, hours=.1), profile(), 600.)
    bad = profile();bad['rates']['update_per_action'] = float('nan')
    with pytest.raises(ValueError, match='timing'):
        allocate(p, bad, 600.)
    without_tail = allocate(replace(p, confirmation_tasks=16), profile(), 600.)
    assert plan['fixed_seconds_with_margin']-without_tail['fixed_seconds_with_margin'] == pytest.approx(480.)


def test_adapter_is_loaded_before_fresh_optimizer_and_warm_generation(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from benchmarks.confidence import engine
    from empg import config as config_module
    from benchmarks.nonstationary.forked.state import object_digest
    events = []
    class Policy:
        def __init__(self, cfg, seed):
            self.model = torch.nn.Linear(1, 1)
        def load_adapter(self, path):
            events.append('load')
            with torch.no_grad():
                self.model.weight.fill_(7.)
        def parameters(self):
            return self.model.parameters()
        def freeze_reference(self):
            assert self.model.weight.item() == 7.
            events.append('freeze_reference')
        def generation(self):
            assert self.model.weight.item() == 7.
            events.append('generation')
            return nullcontext()
        def close(self):
            pass
    monkeypatch.setattr(engine, 'setup_execution', lambda: None)
    monkeypatch.setattr(engine, 'LLMPolicy', Policy)
    monkeypatch.setattr(engine, 'make_benchmark', lambda *a, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(config_module, 'adapter_fingerprint', lambda _: 'adapter-hash')
    cfg = config(tmp_path, source(), 'empg', 10, 8)
    instance = engine.Engine(cfg, {'reference_policy': 'initial_adapter'})
    try:
        assert events == ['load', 'freeze_reference', 'generation']
        assert instance.capture([])['optimizer']['state'] == {}
        assert instance.policy.model.weight.item() == 7.
    finally:
        instance.close()


def test_task_selection_excludes_supervised_and_previous_development_panels(tmp_path, monkeypatch):
    from empg.envs import base
    from benchmarks.warmstarted import protocol as module
    kinds = ('Clean', 'Cool', 'Heat', 'Look', 'Pick', 'Pick2')
    paths = {}
    for split, count in [('train', 24), ('valid_seen', 12), ('valid_unseen', 6)]:
        paths[split] = []
        for kind in kinds:
            for i in range(count):
                path = tmp_path/split/kind/str(i)/'game.tw-pddl'
                write_json(path, {});write_json(path.parent/'traj_data.json', {})
                paths[split].append(str(path))
    class Benchmark:
        def tasks(self, split):
            return paths[split]
        def task_type(self, task):
            return Path(task).parents[1].name
        def close(self):
            pass
    selected_source = {**source(), 'supervised_tasks': paths['train'][:6],
                       'previous_development_tasks': paths['valid_seen'][:6]}
    monkeypatch.setattr(base, 'make_benchmark', lambda *a, **kw: Benchmark())
    monkeypatch.setattr(module, 'code_manifest', lambda: {})
    study = definition(tmp_path, selected_source, Protocol())
    tasks = study['tasks']
    assert not set(tasks['train']) & set(selected_source['supervised_tasks'])
    assert not set(tasks['development']+tasks['calibration']) & set(selected_source['previous_development_tasks'])
    flattened = [t for panel in tasks.values() for t in panel]
    assert len(flattened) == len(set(flattened))
    assert len({Benchmark().task_type(t) for t in tasks['calibration_train']}) == 6


def test_source_adapter_and_provenance_are_content_verified(tmp_path, monkeypatch):
    from benchmarks.confidence.protocol import digest
    from benchmarks.nonstationary.forked.state import artifact_manifest
    from benchmarks.warmstarted.protocol import source_evidence
    from benchmarks.warmstart import reporting
    original = {'tasks': {'train': ['supervised-game'], 'development': ['screening-game']}}
    original['identity'] = digest(original)
    write_json(tmp_path/'experiment.json', original)
    write_json(tmp_path/'execution.json', {'runtime': {'base_model_files': {'model': 'same'}}})
    write_json(tmp_path/'training/snapshots/u0002/state.json', {'weights_sha256': 'actual-source-tensors'})
    write_json(tmp_path/'adapter/adapter_config.json', {})
    (tmp_path/'adapter/adapter_model.safetensors').write_bytes(b'saved LoRA weights')
    write_json(tmp_path/'complete.json', {'identity': original['identity'], 'optimizer_steps': 2,
                                        'artifacts': artifact_manifest(tmp_path)})
    monkeypatch.setattr(reporting, 'report', lambda *a: {'complete': True, 'readiness': 'improved_and_usable',
                                                       'after': {'development_success': .5}})
    result = source_evidence(tmp_path)
    assert result['weights_sha256'] == 'actual-source-tensors'
    assert result['supervised_tasks'] == ['supervised-game']
    (tmp_path/'adapter/adapter_model.safetensors').write_bytes(b'changed weights')
    with pytest.raises(ValueError, match='missing or changed'):
        source_evidence(tmp_path)


def test_branch_rejects_a_policy_that_did_not_load_the_common_weights(tmp_path, monkeypatch):
    from benchmarks.confidence import engine
    from benchmarks.nonstationary.forked.state import capture
    class TinyEngine:
        def __init__(self, cfg, study):
            self.policy = SimpleNamespace(model=torch.nn.Linear(1, 1))
            self.optimizer = torch.optim.AdamW(self.policy.model.parameters())
            self.task_rng, self.update_rng = np.random.default_rng(1), np.random.default_rng(2)
        def capture(self, history):
            return capture(self.policy, self.optimizer, self.task_rng, self.update_rng, history)
        def close(self):
            pass
    monkeypatch.setattr(engine, 'Engine', TinyEngine)
    monkeypatch.setattr(engine, 'execution_identity', lambda _: {'device': 'cpu', 'vram_bytes': 0})
    study = {'identity': 'test', 'workload': {'updates': 8, 'checkpoints': [0, 4, 8]},
             'initial_weights_sha256': 'different adapter tensors', 'runtime': {'device': 'cpu', 'vram_bytes': 0}}
    cfg = config(tmp_path, source(), 'empg', 10, 8)
    with pytest.raises(ValueError, match='verified common adapter'):
        engine.run_branch(tmp_path, study, 10, 'empg', 4, cfg=cfg)
