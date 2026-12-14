from dataclasses import replace

import numpy as np
import pytest
import torch

from benchmarks.allocation_study.method import bonuses, coverage_fallback
from benchmarks.allocation_study.diagnostics import round_diagnostics, aggregate_seed_diagnostics
from benchmarks.allocation_study.protocol import preset, config
from benchmarks.allocation_study.reporting import allocation_evidence
from empg.advantages import compute_advantages
from empg.rollout import Step, Trajectory


def trajectory(observations, *, group=0, won=False, invalid=False):
    steps = [Step([1, 2], [3, 4], '', 'look', not invalid, obs=obs,
                  state_keys={'obs': obs, 'parsed': obs}) for obs in observations]
    return Trajectory('task', group, steps, won, 10.*won,
                      init_keys={'obs': 'start', 'parsed': 'start'})


def cfg(arm='covgpo'):
    return config('.', {'adapter': '/source', 'adapter_sha256': 'hash'}, arm, 60, preset('long'))


def measurements(trajectories):
    rows = {}
    for i, t in enumerate(trajectories):
        for turn, step in enumerate(t.steps, 1):
            rows[(t.task, i, turn)] = {'prompt_ids': step.prompt_ids, 'response_ids': step.response_ids,
                'action_entropy': (turn-1)/max(1, len(t.steps)-1), 'invalid_probes': 0,
                'truncated_probes': 0}
    return rows


def test_coverage_reference_worked_example_and_trainer_centering():
    # Paper Table 4: coverage [.8,.5,.2,.1], population std sqrt(.075).
    ts = [trajectory([f'new{j}' for j in range(n)]+['start']*(10-n)) for n in (8, 5, 2, 1)]
    correction, audit = coverage_fallback(ts, cfg())
    expected = .3*(np.array([.8, .5, .2, .1])-.4)/(np.sqrt(.075)+1e-6)
    np.testing.assert_allclose(correction, np.repeat(expected, 10), atol=1e-14)
    actual = compute_advantages([0]*4, [0]*4, np.repeat(np.arange(4), 10), [0]*40,
        cfg().advantage, intrinsic=correction, step_rewards=np.zeros(40))
    np.testing.assert_allclose(actual, correction, atol=1e-14)
    assert audit['effective_scale'] == .3 and audit['active_groups'] == 1


def test_coverage_deployed_group_fraction_raw_text_and_unequal_lengths():
    # One eligible group out of two => lambda_eff=.15, including a zero-spread
    # group in the eligibility fraction, as in deployed Algorithm 2.
    ts = [trajectory(['start', 'New', 'new']), trajectory(['start']),
          trajectory(['end'], group=1, won=True), trajectory(['end'], group=1)]
    correction, audit = coverage_fallback(ts, cfg())
    assert audit['coverage_rates'] == [2/3, 0., 1., 1.]
    assert audit['eligible_group_fraction'] == .5
    assert audit['effective_scale'] == .15
    rates = np.array([2/3]*3+[0.])
    np.testing.assert_allclose(correction[:4], .15*(rates-rates.mean())/(rates.std()+1e-6))
    np.testing.assert_array_equal(correction[4:], [0., 0.])
    assert abs(correction.mean()) < 1e-14


def test_coverage_does_not_replace_informative_negative_format_scores():
    ts = [trajectory(['new'], invalid=True), trajectory(['start'])]
    correction, audit = coverage_fallback(ts, cfg())
    np.testing.assert_array_equal(correction, [0., 0.])
    assert audit['eligible_group_fraction'] == 0.
    # Equal coverage => zero fallback, rather than division by zero.
    correction, audit = coverage_fallback([trajectory(['new']), trajectory(['new'])], cfg())
    np.testing.assert_array_equal(correction, [0., 0.])
    assert audit['eligible_group_fraction'] == 1. and audit['active_groups'] == 0


def test_inverse_control_reverses_priority_with_the_same_novelty_budget():
    ts = [trajectory(['a', 'b', 'c', 'd'])]
    m = measurements(ts)
    action = bonuses(ts, m, cfg('action'), 'action', 1)
    inverse = bonuses(ts, m, cfg('inverse'), 'inverse', 1)
    uniform = bonuses(ts, m, cfg('uniform'), 'uniform', 1)
    assert action.sum() == pytest.approx(inverse.sum()) == pytest.approx(uniform.sum())
    assert action[0] < action[-1] and inverse[0] > inverse[-1]
    np.testing.assert_allclose(action, inverse[::-1])


def test_diagnostics_keep_missing_failure_feedback_out_of_nonfailure_denominator():
    ts = [trajectory(['start', 'a', 'a', 'b'])]
    ts[0].steps[1].diagnostics = {'failed': True}
    ts[0].steps[3].diagnostics = {'failed': False}
    result = round_diagnostics(ts, measurements(ts), cfg('action'))
    assert result['steps'] == 4 and result['novel_steps'] == 2
    assert sum(row['feedback_known'] for row in result['signals']['action']) == 2
    assert sum(row['failed_feedback'] for row in result['signals']['action']) == 1
    summary = aggregate_seed_diagnostics([{'mechanism': result}, {'mechanism': result}])
    assert summary['steps'] == 8
    assert summary['signals']['action'][0]['rates']['failed_feedback'] is None
    assert summary['signals']['action'][1]['rates']['failed_feedback'] == 1.
    with pytest.raises(ValueError, match='incomplete'):
        aggregate_seed_diagnostics([{'mechanism': result}, {}])


def test_win_over_empg_does_not_establish_allocation_and_pending_is_exploratory():
    primary = {'priority': 'primary', 'temperature': 1., 'control': 'uniform',
               'mean_delta': .1, 'exact_sign_flip_p': .01}
    assert allocation_evidence([primary], complete=False, stage='long')['status'] == 'exploratory_or_incomplete'
    assert allocation_evidence([primary], complete=True, stage='long')['status'] == 'allocation_not_established'
    controls = [{'priority': 'secondary', 'temperature': 1., 'control': c,
                 'mean_delta': .1, 'holm_p': .04} for c in ('token', 'shuffled', 'inverse')]
    assert allocation_evidence([primary, *controls], complete=True, stage='long')['status'] == 'allocation_supported_in_this_setting'
    controls[1]['mean_delta'] = -.01
    assert allocation_evidence([primary, *controls], complete=True, stage='long')['status'] == 'allocation_not_established'


def test_coverage_correction_reaches_real_optimizer_and_zero_map_is_identical():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from empg.policy import LLMPolicy, PolicyConfig
    from empg.trainer import update
    from benchmarks.nonstationary.forked.state import object_digest
    torch.manual_seed(5)
    p = LLMPolicy.__new__(LLMPolicy)
    p.model = Qwen2ForCausalLM(Qwen2Config(vocab_size=37, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, pad_token_id=0))
    p.cfg = PolicyConfig(lora_r=0, micro_batch_size=2, gradient_checkpointing=False)
    p.device, p.use_lora, p._plain_head = 'cpu', False, True
    p.tokenizer = type('Tokenizer', (), {'pad_token_id': 0})()
    c = cfg()
    c = replace(c, policy=p.cfg, train=replace(c.train, initial_adapter=None, kl_coef=0., entropy_coef=0.))
    ts = [trajectory(['new', 'other']), trajectory(['start', 'start'])]
    for step in ts[1].steps:
        step.response_ids = [5, 6]
    before = {k: v.detach().clone() for k, v in p.model.state_dict().items()}
    stats = update(p, torch.optim.AdamW(p.parameters(), lr=1e-3, weight_decay=0.), ts, c, np.random.default_rng(0),
                   intrinsic_provider=lambda data: coverage_fallback(data, c)[0])
    assert stats['adv_std'] > 0. and stats['optimizer_steps'] == 2
    assert any(not torch.equal(v, before[k]) for k, v in p.model.state_dict().items())
    p.model.load_state_dict(before)
    # Mixed outcomes never trigger; compare full weights and Adam, not only loss.
    ts[0].won, ts[0].reward = True, 10.
    opt = torch.optim.AdamW(p.parameters(), lr=1e-3)
    update(p, opt, ts, c, np.random.default_rng(0), intrinsic_provider=lambda data: coverage_fallback(data, c)[0])
    expected = object_digest((p.model.state_dict(), opt.state_dict()))
    p.model.load_state_dict(before)
    plain = replace(c, advantage=replace(c.advantage, curiosity=replace(c.advantage.curiosity, weight=0.)))
    opt = torch.optim.AdamW(p.parameters(), lr=1e-3)
    update(p, opt, ts, plain, np.random.default_rng(0))
    assert object_digest((p.model.state_dict(), opt.state_dict())) == expected
