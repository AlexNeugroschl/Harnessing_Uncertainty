from dataclasses import replace

import numpy as np
import pytest

from empg.confidence_curiosity import gate_novelty
from empg.advantages import compute_advantages, normalize_entropy, scale_g, clarity_f, next_step_entropy
from empg.curiosity import intrinsic_rewards


@pytest.mark.parametrize('mode', ['uncertain', 'matched', 'shuffled'])
def test_gate_controls_preserve_counterfactual_trajectory_budgets_and_novelty_support(mode):
    c = np.array([1, 0, 1, 1, 0, 1, 1, 1], dtype=float)
    h = np.array([.1, .8, .9, .2, .7, .6, .1, .7])
    tr = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    result = gate_novelty(c, h, tr, mode, rng=np.random.default_rng(17))
    assert np.all(result[c == 0] == 0)
    for trajectory in [0, 1]:
        mask = tr == trajectory
        assert result[mask].sum() == pytest.approx((c*h)[mask].sum())
        # Global centering preserves the same per-trajectory budget comparison.
        assert (result-result.mean())[mask].sum() == pytest.approx((c*h-(c*h).mean())[mask].sum())


def test_matched_control_supports_weighted_count_novelty_without_a_dose_change():
    c = np.array([1., .5, .2]);h = np.array([.1, .2, .9])
    result = gate_novelty(c, h, np.zeros(3, dtype=int), 'matched')
    assert result.sum() == pytest.approx((c*h).sum())
    np.testing.assert_allclose(result/c, np.full(3, (c*h).sum()/c.sum()))


def test_shuffled_gate_is_reproducible_and_does_not_silently_use_global_rng():
    c = np.ones(10);h = np.linspace(0, 1, 10);tr = np.zeros(10, dtype=int)
    a = gate_novelty(c, h, tr, 'shuffled', rng=np.random.default_rng(29))
    b = gate_novelty(c, h, tr, 'shuffled', rng=np.random.default_rng(29))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, h)
    np.testing.assert_array_equal(np.sort(a), h)
    with pytest.raises(ValueError, match='explicit RNG'):
        gate_novelty(c, h, tr, 'shuffled')
    with pytest.raises(ValueError, match='first-visit'):
        gate_novelty([.5], [.8], [0], 'shuffled', rng=np.random.default_rng(1))


@pytest.mark.parametrize('c,h,tr', [([1], [float('nan')], [0]), ([1], [1.1], [0]),
    ([-1], [.5], [0]), ([1], [.5], [-1]), ([1], [.5], [.5]), ([1, 0], [.5], [0, 0])])
def test_gate_rejects_invalid_or_misaligned_uncertainty(c, h, tr):
    with pytest.raises(ValueError, match='aligned vectors'):
        gate_novelty(c, h, tr)


def test_gate_zero_novelty_and_constant_normalized_entropy_are_defined():
    np.testing.assert_array_equal(gate_novelty([0, 0], [1, 1], [0, 0], 'matched'), [0, 0])
    np.testing.assert_array_equal(gate_novelty([1, 1], normalize_entropy([.5, .5]), [0, 0]), [0, 0])


def test_uncertain_arm_adds_current_entropy_novelty_without_flipping_empg_clarity():
    from benchmarks.common import load
    a = load('empg_cur_uncertain', 'smoke').advantage
    constant = load('empg_cur_constant', 'smoke').advantage
    assert a.method == 'empg' and a.zeta == constant.zeta == .05
    assert a.use_g and a.use_f and a.curiosity.modulate == 'uncertain'
    assert replace(a.curiosity, modulate='none') == constant.curiosity
    seqs = [['a', 'b', 'b'], ['a', 'c', 'd']]
    tr = np.array([0, 0, 1, 1]);h = np.array([.1, .2, .8, .4])
    normalized = normalize_entropy(h, a.entropy_eps)
    intrinsic = intrinsic_rewards(seqs, [0, 0], [False, False], a.curiosity, h_norm=normalized)
    c = np.array([1, 0, 1, 1])
    np.testing.assert_allclose(intrinsic, a.curiosity.weight*gate_novelty(c, normalized, tr))
    expected = a.zeta*clarity_f(next_step_entropy(normalized, tr), a.k_prime)+intrinsic
    expected -= expected.mean()
    np.testing.assert_allclose(compute_advantages([0, 0], [0, 0], tr, h, a, intrinsic=intrinsic), expected)


@pytest.mark.parametrize('mode', ['uncertain_matched', 'uncertain_shuffled'])
def test_training_intrinsic_controls_preserve_weighted_episode_budgets(mode):
    from benchmarks.common import load
    cfg = load('empg_cur_matched' if mode == 'uncertain_matched' else 'empg_cur_shuffled', 'smoke').advantage.curiosity
    seqs = [['a', 'b', 'b', 'c'], ['a', 'd', 'e']]
    h = np.array([.1, .9, .8, .6, .2]);tr = np.array([0, 0, 0, 1, 1])
    original = intrinsic_rewards(seqs, [0, 0], [False, True], replace(cfg, modulate='uncertain'), h_norm=h)
    actual = intrinsic_rewards(seqs, [0, 0], [False, True], cfg, h_norm=h, rng=np.random.default_rng(17))
    np.testing.assert_allclose(np.bincount(tr, weights=actual), np.bincount(tr, weights=original))
    assert cfg.modulate == mode and cfg.mode == 'step'


@pytest.mark.parametrize('fields', [{'modulate': 'typo'}, {'modulate': 'uncertain_matched', 'mode': 'trajectory'},
    {'modulate': 'uncertain_shuffled', 'bonus': 'inv_sqrt'}, {'modulate': 'uncertain_shuffled', 'bonus': 'first_visit', 'cap': 2.5}])
def test_configuration_rejects_unsupported_or_misleading_gate_controls(fields):
    from empg.curiosity import CuriosityConfig
    with pytest.raises(ValueError):
        CuriosityConfig(**fields).validate()


def test_alfworld_failure_diagnostic_uses_public_feedback_only():
    from empg.envs.alfworld_env import ALFWorldEnv, ParsedState
    from types import SimpleNamespace
    env = ALFWorldEnv.__new__(ALFWorldEnv)
    env.parsed = ParsedState()
    env._info = lambda infos: {'won': False}
    for observation, failed in [('Nothing happens.', True), ('You arrive at the desk.', False)]:
        env.env = SimpleNamespace(step=lambda actions: ([observation], [0.], [False], {}))
        _, _, _, info = env.step('look')
        assert info['diagnostics']['failed'] is failed
        assert info['diagnostics']['failure_signal_source'] == 'public_nothing_happens_feedback'
