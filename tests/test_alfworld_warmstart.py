"""Native label validation, exact supervised objective and paired result semantics."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks.artifacts import write_json
from benchmarks.warmstart.data import Spec, demonstration, teacher_response, config
from benchmarks.warmstart.training import supervised_update, windows
from benchmarks.warmstart.reporting import report
from empg.policy import LLMPolicy, PolicyConfig


@pytest.mark.parametrize('changes', [{'train_tasks': 5}, {'epochs': 0}, {'seed': -1},
    {'learning_rate': float('nan')}, {'hours': 0}, {'streams': (17, 17)}])
def test_spec_rejects_invalid_design(changes):
    with pytest.raises(ValueError):
        replace(Spec(), **changes).validate()


def test_fixed_supervised_windows_preserve_all_examples_and_curiosity_is_off(tmp_path):
    examples = [{} for _ in range(19)]
    spec = Spec(epochs=2, batch_examples=8)
    plan = windows(examples, spec)
    assert plan == windows(examples, spec) and len(plan) == 6
    for epoch in (1, 2):
        assert sorted(i for e, batch in plan if e == epoch for i in batch) == list(range(19))
    cfg = config(tmp_path, spec)
    assert cfg.advantage.curiosity.weight == 0. and not cfg.nonstationary.enabled
    assert cfg.policy.temperature == cfg.policy.top_p == 1.
    assert cfg.train.lr == spec.learning_rate


def tiny_policy():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(7)
    policy = LLMPolicy.__new__(LLMPolicy)
    policy.cfg = PolicyConfig(dtype='float32', backend='hf', micro_batch_size=1,
        micro_batch_tokens=64, score_batch_size=1, head_backend='analytic', head_chunk_size=8,
        gradient_checkpointing=False)
    policy.model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        attention_dropout=0., tie_word_embeddings=False)).eval()
    policy.tokenizer = SimpleNamespace(pad_token_id=0)
    policy.device, policy.use_lora, policy._plain_head = 'cpu', False, True
    return policy


def test_token_mean_accumulation_matches_pooled_response_only_cross_entropy():
    policy = tiny_policy()
    pooled = tiny_policy()
    examples = [{'prompt_ids': [1, 2], 'response_ids': [3]},
                {'prompt_ids': [4, 5, 6], 'response_ids': [7, 8, 9]}]
    optimizer = torch.optim.SGD(policy.parameters(), lr=.01)
    reference = torch.optim.SGD(pooled.parameters(), lr=.01)
    pooled.model.train()
    logp, _, mask = pooled.forward_logprobs([r['prompt_ids'] for r in examples],
                                          [r['response_ids'] for r in examples])
    loss = -logp[mask].sum()/4
    loss.backward();reference.step()
    stats = supervised_update(policy, optimizer, examples, [0, 1], max_grad_norm=1e9)
    assert stats['response_tokens'] == 4 and stats['optimizer_steps'] == 1
    assert stats['loss'] == pytest.approx(float(loss.detach()), abs=1e-6)
    for actual, expected in zip(policy.parameters(), pooled.parameters()):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-5)


class ScriptedBenchmark:
    def __init__(self, fail=False, won=True):
        self.fail, self.won, self.closed = fail, won, False
    def make_env(self, task):
        benchmark = self
        class Env:
            def reset(self):
                return 'public initial observation', {'task': 'get object', 'admissible': ['take object'], 'won': False}
            def step(self, action):
                return 'public feedback', 1., True, {'won': benchmark.won, 'diagnostics': {'failed': benchmark.fail}}
            def close(self):
                benchmark.closed = True
        return Env()
    def prompt(self, task, observation, admissible, history):
        return task+' '+observation


def test_teacher_labels_are_replayed_and_never_invent_reasoning(tmp_path):
    task = tmp_path/'game.tw-pddl';write_json(task, {'walkthrough': ['take object']})
    benchmark = ScriptedBenchmark()
    rows = demonstration(benchmark, str(task))
    assert benchmark.closed and len(rows) == 1 and rows[0]['won']
    assert rows[0]['prompt'] == 'get object public initial observation'
    assert rows[0]['response'] == '<think></think>\n<action>take object</action>'
    with pytest.raises(ValueError):
        teacher_response('<untrusted>')
    for bad in (ScriptedBenchmark(fail=True), ScriptedBenchmark(won=False)):
        with pytest.raises(ValueError):
            demonstration(bad, str(task))
        assert bad.closed
    write_json(task, {'walkthrough': ['inadmissible action']})
    with pytest.raises(ValueError, match='Inadmissible'):
        demonstration(ScriptedBenchmark(), str(task))


def write_evaluations(root, before_won, after_won):
    study = {'identity': 'study', 'spec': replace(Spec(), development_tasks=6).to_dict(),
        'tasks': {'development': ['d1', 'd2', 'd3', 'd4', 'd5', 'd6'], 'train_probe': ['train']},
        'readiness': {'minimum_after_success': .125, 'minimum_paired_improvement': .10}}
    for name, won in [('before', before_won), ('after', after_won)]:
        def cell(tasks, stream):
            records = [{'task': task, 'won': bool(i < won)} for i, task in enumerate(tasks)]
            return {'sampling_seed': stream, 'temperature': 1., 'state_sha256': name,
                    'success': np.mean([r['won'] for r in records]), 'per_task': records, 'seconds': 1.}
        write_json(root/'evaluations'/f'{name}.json', {'identity': 'study', 'stage': name,
            'state_sha256': name, 'development': [cell(study['tasks']['development'], s) for s in (17, 29)],
            'train_probe': cell(['train'], 17), 'training_nll': {'nll_per_response_token': 2. if name == 'before' else 1.}})
    return study


def test_zero_success_is_a_completed_negative_result_not_an_execution_failure(tmp_path):
    study = write_evaluations(tmp_path, 0, 0)
    result = report(tmp_path, study)
    assert result['complete'] and result['readiness'] == 'not_yet_usable'
    assert result['development_success_delta'] == 0. and result['training_nll_decreased']
    (tmp_path/'evaluations/after.json').unlink()
    incomplete = report(tmp_path, study)
    assert not incomplete['complete'] and incomplete['readiness'] == 'incomplete'
    assert 'development_success_delta' not in incomplete


def test_positive_result_is_paired_by_task_and_rejects_panel_changes(tmp_path):
    study = write_evaluations(tmp_path, 0, 2)
    result = report(tmp_path, study)
    assert result['readiness'] == 'improved_and_usable'
    assert result['development_success_delta'] == pytest.approx(1/3)
    assert len(result['paired_task_deltas']) == 6
    path = tmp_path/'evaluations/after.json'
    data = json.loads(path.read_text());data['development'][0]['per_task'][0]['task'] = 'wrong'
    write_json(path, data)
    with pytest.raises(ValueError, match='panel'):
        report(tmp_path, study)


def test_interrupted_supervised_worker_restores_full_optimizer_state(tmp_path, monkeypatch):
    from benchmarks.warmstart import training
    from benchmarks.nonstationary.forked.state import file_digest, load_state, object_digest
    from benchmarks.confidence.protocol import digest
    from empg.trainer import seed_everything
    spec = Spec(train_tasks=6, development_tasks=6, batch_examples=4)
    study = {'identity': 'worker', 'spec': spec.to_dict(),
        'tasks': {'development': [f'd{i}' for i in range(6)], 'train_probe': ['train']},
        'readiness': {'minimum_after_success': .125, 'minimum_paired_improvement': .10}}
    class CPUEngine(training.Engine):
        def __init__(self, cfg):
            seed_everything(cfg.seed)
            self.cfg, self.policy = cfg, tiny_policy()
            self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=cfg.train.lr, foreach=False)
            self.task_rng, self.update_rng = np.random.default_rng(1), np.random.default_rng(2)
        def close(self):
            pass
    monkeypatch.setattr(training, 'Engine', CPUEngine)
    monkeypatch.setattr(training, 'execution_identity', lambda _: {'vram_bytes': 0, 'device': 'cpu'})
    def observe(e, state, tasks, temperature, stream):
        return {'temperature': temperature, 'sampling_seed': stream, 'success': 0.,
            'state_sha256': object_digest(state), 'seconds': .1,
            'per_task': [{'task': t, 'won': False} for t in tasks]}
    monkeypatch.setattr(training, 'observe', observe)
    examples = [{'prompt_ids': [1, 2+i], 'response_ids': [3, 4+i, 5]} for i in range(8)]
    def prepare(root):
        path = root/'data/demonstrations.json'
        write_json(path, {'examples': examples})
        marker = {'identity': study['identity'], 'artifacts': {'demonstrations.json': file_digest(path)}}
        write_json(root/'data/complete.json', marker)
        return digest({'study': study['identity'], 'data': marker['artifacts'], 'smoke': False})
    continuous, resumed = tmp_path/'continuous', tmp_path/'resumed'
    identity = prepare(continuous);prepare(resumed)
    training.train_worker(continuous, study)
    actual_update = training.supervised_update
    count = [0]
    def interrupted(*a, **kw):
        count[0] += 1
        if count[0] == 2:
            raise RuntimeError('simulated interruption')
        return actual_update(*a, **kw)
    monkeypatch.setattr(training, 'supervised_update', interrupted)
    with pytest.raises(RuntimeError, match='simulated'):
        training.train_worker(resumed, study)
    monkeypatch.setattr(training, 'supervised_update', actual_update)
    training.train_worker(resumed, study)
    states = [load_state(r/'training/snapshots/u0004/state.pt', identity)[0] for r in (continuous, resumed)]
    for key in ('weights', 'optimizer', 'torch_rng', 'task_rng', 'update_rng', 'python_rng', 'numpy_rng'):
        assert object_digest(states[0][key]) == object_digest(states[1][key])
    result = report(resumed, study)
    assert result['complete'] and result['readiness'] == 'not_yet_usable'
    assert result['supervised_optimizer_steps'] == 4
