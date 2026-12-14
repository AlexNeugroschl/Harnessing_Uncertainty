"""Execution changes must preserve scores, masking, optimizer work and gradients."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from empg.config import Config
from empg.policy import LLMPolicy, PolicyConfig, token_microbatches
from empg.rollout import Step, Trajectory
from empg.trainer import update


def tiny_policy():
    torch.manual_seed(3)
    policy = LLMPolicy.__new__(LLMPolicy)
    policy.model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=37, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, pad_token_id=0))
    policy.cfg = PolicyConfig(lora_r=0, micro_batch_size=2, gradient_checkpointing=False)
    policy.device, policy.use_lora, policy._plain_head = "cpu", False, True
    policy.tokenizer = type("Tokenizer", (), {"pad_token_id": 0})()
    policy.model.eval()
    return policy


def test_larger_score_batches_preserve_response_order_padding_and_entropy():
    policy = tiny_policy()
    prompts = [[1, 2], [1, 2, 3, 4], [2], [1, 2, 3]]
    responses = [[3, 4, 5], [6], [7, 8], [9, 10, 11, 12]]
    expected_lp, expected_ent = policy.score(prompts, responses)
    policy.cfg.score_batch_size = 3
    actual_lp, actual_ent = policy.score(prompts, responses)
    for a, b in zip(actual_lp + actual_ent, expected_lp + expected_ent):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("method", ["grpo", "empg"])
def test_analytic_head_and_larger_microbatches_preserve_full_update(method):
    policy = tiny_policy()
    cfg = Config(policy=policy.cfg)
    cfg.advantage.method = method
    cfg.train.kl_coef = 0.
    cfg.train.entropy_coef = .001
    cfg.train.reward_mode = "step"
    cfg.train.mini_batch_size = 3
    cfg.train.shuffle = False
    cfg.train.dual_clip = 3.
    trajs = [Trajectory("task", 0, [Step([1, 2], [3, 4], "", "look", True),
                                  Step([2, 3, 4], [5], "", "look", False)]),
             Trajectory("task", 0, [Step([1], [6, 7, 8], "", "look", True),
                                  Step([1, 2, 3, 4], [9, 10], "", "look", True)])]
    trajs[0].won = True
    for traj in trajs:
        traj.init_keys = {"obs": "initial"}
        for i, step in enumerate(traj.steps):
            step.state_keys = {"obs": f"state {i}"}
    initial = {k: v.detach().clone() for k, v in policy.model.state_dict().items()}
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    reference = update(policy, optimizer, trajs, cfg, np.random.default_rng(1))
    expected = {k: v.detach().clone() for k, v in policy.model.state_dict().items()}
    policy.model.load_state_dict(initial)
    pc = replace(policy.cfg, score_batch_size=4, micro_batch_size=3, micro_batch_tokens=12,
                 head_backend="analytic")
    policy.cfg = pc
    actual = update(policy, torch.optim.AdamW(policy.parameters(), lr=1e-4), trajs,
                    replace(cfg, policy=pc), np.random.default_rng(1))
    assert reference["optimizer_steps"] == actual["optimizer_steps"] == 2
    for k, v in policy.model.state_dict().items():
        torch.testing.assert_close(v, expected[k], atol=2e-6, rtol=1e-4)
    for key in ["pg_loss", "kl", "entropy_mean", "adv_std"]:
        assert actual[key] == pytest.approx(reference[key], abs=1e-5)


def test_token_budget_bounds_padding_without_dropping_or_reordering_rows():
    lengths = [3, 4, 9, 10, 11]
    batches = list(token_microbatches(range(5), lengths, 4, 20))
    assert batches == [[0, 1], [2, 3], [4]]
    assert [i for batch in batches for i in batch] == list(range(5))
    assert all(len(batch) * max(lengths[i] for i in batch) <= 20 for batch in batches)
    with pytest.raises(ValueError, match="sequence length"):
        list(token_microbatches([0], [21], 4, 20))


def test_intrinsic_provider_preserves_the_exact_existing_optimizer_path():
    from benchmarks.nonstationary.forked.state import object_digest
    policy = tiny_policy()
    cfg = Config(policy=policy.cfg)
    cfg.train.kl_coef = 0.
    cfg.train.entropy_coef = .001
    cfg.train.mini_batches = 2
    cfg.train.shuffle = False
    cfg.advantage.curiosity.weight = .005
    cfg.advantage.curiosity.bonus = 'first_visit'
    trajectories = []
    for won in (False, True):
        trajectory = Trajectory('task', 0, won=won, reward=10.*won, init_keys={'obs': 'start'})
        trajectory.steps = [Step([1, 2], [3, 4], '', 'look', True, state_keys={'obs': 'new'}),
                            Step([1, 2], [5], '', 'look', True, state_keys={'obs': 'new'})]
        trajectories.append(trajectory)
    initial = {k: v.detach().clone() for k, v in policy.model.state_dict().items()}
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    reference = update(policy, optimizer, trajectories, cfg, np.random.default_rng(3))
    expected_weights = object_digest(policy.model.state_dict())
    expected_optimizer = object_digest(optimizer.state_dict())
    policy.model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    actual = update(policy, optimizer, trajectories, cfg, np.random.default_rng(3),
                    intrinsic_provider=lambda _: np.array([.005, 0., .005, 0.]))
    assert object_digest(policy.model.state_dict()) == expected_weights
    assert object_digest(optimizer.state_dict()) == expected_optimizer
    assert reference['pg_loss'] == actual['pg_loss']


def test_native_reward_signal_updates_policy_without_binary_success():
    policy = tiny_policy()
    cfg = Config(policy=policy.cfg)
    cfg.advantage.method = "grpo"
    cfg.train.kl_coef, cfg.train.entropy_coef = 0., 0.
    cfg.train.reward_mode, cfg.train.reward_source = "step", "environment"
    cfg.train.mini_batches = 1
    trajectories = [Trajectory("t", 0, [Step([1, 2], [3, 4], "", "look", True)], env_return=-1.),
                    Trajectory("t", 0, [Step([1, 2], [5, 6], "", "look", True)], env_return=1.)]
    for tr in trajectories:
        tr.init_keys = {"obs": "start"}
        tr.steps[0].state_keys = {"obs": "end"}
    before = {k: v.clone() for k, v in policy.model.state_dict().items()}
    stats = update(policy, torch.optim.AdamW(policy.parameters(), lr=1e-3), trajectories,
                   cfg, np.random.default_rng(0))
    assert stats["success"] == 0. and stats["adv_std"] > 0.
    assert any(not torch.equal(v, before[k]) for k, v in policy.model.state_dict().items())


def test_selective_checkpointing_preserves_gradients_without_adding_hooks():
    policy = tiny_policy()
    policy.cfg.gradient_checkpointing = True
    policy.model.gradient_checkpointing_enable()
    prompts, responses = [[1, 2], [1, 2, 3]], [[4, 5], [6]]
    policy.model.train()
    lp, ent, mask = policy.forward_logprobs(prompts, responses, True)
    expected = torch.autograd.grad((lp + .001 * ent)[mask].sum(), policy.parameters())
    hooks = sum(len(module._forward_hooks) for module in policy.model.modules())
    for threshold, checkpointed in [(20, False), (1, True), (20, False)]:
        policy.cfg.checkpoint_min_tokens = threshold
        lp, ent, actual_mask = policy.forward_logprobs(prompts, responses, True)
        actual = torch.autograd.grad((lp + .001 * ent)[actual_mask].sum(), policy.parameters())
        assert policy.model.is_gradient_checkpointing == checkpointed
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        assert sum(len(module._forward_hooks) for module in policy.model.modules()) == hooks


def test_duplicate_scores_preserve_values_order_and_independent_outputs():
    policy = tiny_policy()
    prompts = [[1, 2], [1], [1, 2], [1, 2]]
    responses = [[3, 4], [5], [3, 4], [4, 3]]
    expected = policy.score(prompts, responses)
    policy.cfg.deduplicate_responses = True
    actual = policy.score(prompts, responses)
    for a, b in zip(actual[0] + actual[1], expected[0] + expected[1]):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    preserved = actual[0][2].clone()
    actual[0][0].zero_()
    torch.testing.assert_close(actual[0][2], preserved)
    with pytest.raises(ValueError, match="matching"):
        policy.score(prompts, responses[:1])


@pytest.mark.parametrize("method", ["grpo", "empg"])
@pytest.mark.parametrize("signed", [False, True])
def test_weighted_duplicate_rows_preserve_multi_epoch_updates_and_minibatch_boundaries(method, signed):
    policy = tiny_policy()
    cfg = Config(policy=policy.cfg)
    cfg.advantage.method = method
    cfg.advantage.curiosity.weight = .05
    cfg.train.kl_coef, cfg.train.entropy_coef = 0., .001
    cfg.train.reward_mode, cfg.train.reward_source, cfg.train.mini_batch_size = "step", "environment", 6
    cfg.train.ppo_epochs, cfg.train.shuffle, cfg.train.dual_clip = 2, False, 3.
    trajectories = []
    for won, outcome in zip((True, False, True, False), (.9, -.3, .5, -.7)):
        tr = Trajectory("t", 0, [Step([1, 2], [3, 4], "", "look", True),
                                Step([1, 2], [5, 6], "", "look", True)],
                        won=won, reward=10. * won, env_return=outcome, init_keys={"obs": "start"})
        tr.steps[0].state_keys = {"obs": "new"}
        tr.steps[1].state_keys = {"obs": "new"}
        trajectories.append(tr)
    initial = {k: v.detach().clone() for k, v in policy.model.state_dict().items()}
    reference = update(policy, torch.optim.AdamW(policy.parameters(), lr=1e-4), trajectories, cfg, np.random.default_rng(0))
    expected = {k: v.detach().clone() for k, v in policy.model.state_dict().items()}
    policy.model.load_state_dict(initial)
    policy.cfg.deduplicate_responses = True
    policy.cfg.deduplicate_advantage_sign = signed
    actual = update(policy, torch.optim.AdamW(policy.parameters(), lr=1e-4), trajectories, cfg, np.random.default_rng(0))
    assert actual["optimizer_steps"] == reference["optimizer_steps"] == 4
    assert actual["unique_scored_steps"] == 2 and reference["unique_scored_steps"] == 8
    assert actual["gradient_rows"] <= reference["gradient_rows"]
    if signed:
        assert actual["gradient_rows"] < reference["gradient_rows"]
    for key, value in policy.model.state_dict().items():
        torch.testing.assert_close(value, expected[key], atol=2e-6, rtol=1e-4)
    for key in ("pg_loss", "kl", "entropy_mean", "adv_std", "clipfrac"):
        assert actual[key] == pytest.approx(reference[key], abs=1e-5)


@pytest.mark.parametrize("ratio", [.5, 1., 1.5, 5.])
@pytest.mark.parametrize("dual_clip", [0., 3.])
def test_signed_aggregation_preserves_loss_gradients_and_statistics(ratio, dual_clip):
    from empg.loss import policy_loss
    from empg.trainer import collapse_signed_update_rows
    parameter = torch.tensor([[0., -.5], [-1., -.2]], dtype=torch.float64, requires_grad=True)
    mapping = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1])
    advantages = np.array([.2, 1.7, -.4, -2.9, 0., 0., .3, 2.3])
    keys = ["a"] * 6 + ["b"] * 2
    mask = torch.tensor([[1., 1.], [1., 0.]], dtype=torch.float64)
    old, ref = parameter.detach() - np.log(ratio), parameter.detach() + .1

    def loss(rows, values, weights):
        ix = mapping[rows]
        return policy_loss(parameter[ix], old[ix], ref[ix],
            torch.tensor(values, dtype=torch.float64)[:, None].expand(-1, 2), mask[ix] * weights[:, None],
            dual_clip=dual_clip, entropy=parameter[ix].exp(), entropy_coef=.01, tensor_stats=True)

    full, expected_stats = loss(np.arange(8), advantages, torch.ones(8))
    expected_gradient = torch.autograd.grad(full, parameter, retain_graph=True)[0]
    rows, counts, means = collapse_signed_update_rows(np.arange(8), keys, advantages)
    assert list(rows) == [0, 2, 4, 6]
    weighted, stats = loss(rows, [means[i] for i in rows], torch.tensor([counts[i] for i in rows]))
    torch.testing.assert_close(weighted, full, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(weighted, parameter)[0], expected_gradient, atol=1e-12, rtol=1e-12)
    for key in stats:
        torch.testing.assert_close(stats[key], expected_stats[key], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("ratio", [.5, 1., 1.5, 5.])
def test_duplicate_weighting_preserves_clipping_kl_entropy_and_gradients(ratio):
    from empg.loss import policy_loss
    from empg.trainer import collapse_update_rows
    parameter = torch.tensor([[0., -.5], [-1., -.2]], requires_grad=True)
    mapping = torch.tensor([0, 0, 0, 1])
    advantages = np.array([1., -1., 1., .5])
    old = parameter.detach() - np.log(ratio)
    ref = parameter.detach() + .1
    full, expected_stats = policy_loss(parameter[mapping], old[mapping], ref[mapping],
        torch.tensor(advantages)[:, None].expand(-1, 2), torch.ones(4, 2), dual_clip=3.,
        entropy=parameter[mapping].exp(), entropy_coef=.01, tensor_stats=True)
    expected = torch.autograd.grad(full, parameter, retain_graph=True)[0]
    rows, counts = collapse_update_rows(np.arange(4), ["a", "a", "a", "b"], advantages)
    ix = mapping[rows]
    weighted, stats = policy_loss(parameter[ix], old[ix], ref[ix],
        torch.tensor(advantages[rows])[:, None].expand(-1, 2),
        torch.tensor([counts[i] for i in rows])[:, None].expand(-1, 2), dual_clip=3.,
        entropy=parameter[ix].exp(), entropy_coef=.01, tensor_stats=True)
    torch.testing.assert_close(weighted, full)
    torch.testing.assert_close(torch.autograd.grad(weighted, parameter)[0], expected)
    for key in stats:
        torch.testing.assert_close(stats[key], expected_stats[key])
