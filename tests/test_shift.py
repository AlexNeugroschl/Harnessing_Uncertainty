"""Discriminating transitions, honest recovery accounting, and matched controls."""
import dataclasses
import json

import numpy as np
import pytest

from benchmarks.adaptation import summarize
from benchmarks.common import load
from benchmarks.nonstationary import matrix
from benchmarks.nonstationary.reporting import early_effects
from empg.nonstationary import NonstationaryConfig, shift_evidence


def panel(wins, *, regime="novelty", iteration=4):
    return {"all": wins / 8, "iteration": iteration, "regime": regime,
            "protocol": {"split": "valid_seen", "sampling_seed": 0,
                         "intervention": {"change": "rules", "regime": regime}},
            "per_task": [{"task": str(i), "won": i < wins} for i in range(8)]}


def test_shift_gate_requires_competence_and_a_real_paired_shock():
    nc = load("grpo", "novelgym_shift").nonstationary
    assert shift_evidence(panel(8, regime="baseline"), panel(4), nc)["passed"]
    assert not shift_evidence(panel(8, regime="baseline"), panel(8), nc)["passed"]
    assert not shift_evidence(panel(4, regime="baseline"), panel(0), nc)["passed"]
    bad = panel(4)
    bad["per_task"][0]["task"] = "unpaired"
    with pytest.raises(ValueError, match="paired"):
        shift_evidence(panel(8, regime="baseline"), bad, nc)
    bad = panel(4)
    bad["protocol"]["sampling_seed"] = 9
    with pytest.raises(ValueError, match="protocol"):
        shift_evidence(panel(8, regime="baseline"), bad, nc)


def test_v5_dense_probes_are_predeclared_for_stationary_and_switch():
    cfg = load("grpo", "novelgym_shift")
    assert cfg.nonstationary.probe_iterations(16) == [0, 4, 5, 6, 7, 8, 12, 16]
    stationary = dataclasses.replace(cfg.nonstationary, schedule="stationary")
    assert stationary.probe_iterations(16) == cfg.nonstationary.probe_iterations(16)
    with pytest.raises(ValueError, match="shift gate"):
        dataclasses.replace(cfg.nonstationary, probe_every=0).validate(16)


def test_zero_curiosity_is_an_actual_matched_ablation():
    args = matrix.parser().parse_args(["--tier", "novelgym_shift", "--novelties", "tool_swap",
                                       "--schedules", "switch", "--runs", "runs/test_shift",
                                       "--treatments", "none", "constant"])
    zero, constant = matrix.plan(args)
    a, b = dataclasses.asdict(zero["cfg"]), dataclasses.asdict(constant["cfg"])
    assert a["advantage"]["curiosity"]["weight"] == 0
    assert b["advantage"]["curiosity"]["weight"] == .05
    for data in (a, b):
        data.pop("name")
        data["advantage"]["curiosity"]["weight"] = 0
    assert a == b  # policy, entropy, optimizer, seeds, task panel and probes match


def test_primary_v5_design_preserves_all_four_methods_and_exact_stationary_reuse():
    args = matrix.parser().parse_args(["--tier", "novelgym_shift_12h", "--novelties", "tool_resource_swap",
        "--runs", "runs/test_shift", "--seeds", "0", "1", "--treatments", "none", "constant", "oracle", "detected"])
    jobs = matrix.plan(args)
    assert len(jobs) == 16 and sum("alias_of" not in j for j in jobs) == 14
    assert all(j["cfg"].nonstationary.stationary_regime == "novelty" for j in jobs)
    assert all(j["treatment"] == "oracle_x3" and j["schedule"] == "stationary" for j in jobs if "alias_of" in j)


def test_reserve_blocks_keep_zero_curiosity_and_all_boost_controls():
    from benchmarks.nonstationary import overnight
    args = overnight.parser().parse_args(["--tier", "novelgym_shift_12h", "--novelty", "tool_resource_swap",
                                         "--treatments", "none", "constant", "oracle", "detected"])
    argv = overnight.matrix_argv(args, "checkpoint", None, 12, {}, reserve=True)
    reserve = matrix.parser().parse_args(argv)
    assert reserve.treatments == ["none", "constant", "oracle", "detected"]
    assert reserve.schedules == ["switch"] and reserve.seeds == [2]


def test_already_robust_policy_does_not_masquerade_as_one_update_recovery():
    nc = load("grpo", "novelgym_shift").nonstationary
    result = summarize([{"iteration": 4}, {"iteration": 5}],
        [panel(8, regime="baseline"), panel(8), panel(8, iteration=5)], nc)
    assert result["recovery_updates"] == 0
    assert not result["adaptation_interpretable"]
    assert result["recovery_status"] == "already above threshold before change"


def test_shortfall_area_weights_update_intervals_and_early_costs_weight_episodes():
    nc = load("grpo", "novelgym_shift").nonstationary
    batches = [dict(iteration=i, episodes=n, n_steps=n * 20, success=success,
                    failed_actions=n * errors, first_harvest_step_sum=n * 4,
                    first_harvest_observed_episodes=n) for i, n, success, errors in
               [(5, 2, 0., 4), (6, 6, 1., 0), (7, 2, 1., 0), (8, 2, 1., 0)]]
    probes = [panel(8, regime="baseline"), panel(0), panel(4, iteration=5), panel(8, iteration=6)]
    result = summarize(batches, probes, nc)
    assert result["heldout_shortfall_auc_updates"] == pytest.approx(.85)
    assert result["early_failed_actions_per_episode"] == pytest.approx(8 / 12)
    assert result["early_success"] == pytest.approx(10 / 12)
    assert result["early_window_complete"] and result["recovery_updates"] == 2
    # Coarser probes imply a coarser interpolant; the observed curve can change.
    result2 = summarize(batches, [probes[0], probes[1], panel(8, iteration=6)], nc)
    assert result2["heldout_shortfall_auc_updates"] == pytest.approx(.9)
    # Sampling density alone does not change a truly straight deficit segment.
    linear_nc = dataclasses.replace(nc, recovery_fraction=1.)
    dense = summarize(batches, probes, linear_nc)
    coarse = summarize(batches, [probes[0], probes[1], panel(8, iteration=6)], linear_nc)
    assert dense["heldout_shortfall_auc_updates"] == coarse["heldout_shortfall_auc_updates"] == 1.


def test_early_comparisons_use_paired_seeds_and_keep_cohorts_separate():
    records = [dict(complete=True, depth=8, novelty="tool_swap", schedule="switch", seed=seed,
                    treatment=arm, adaptation={"early_window_complete": True, "early_success": value})
               for arm, seed, value in [("none", 0, .1), ("none", 1, .2), ("constant", 0, .4),
                                         ("oracle_x3", 0, .9), ("oracle_x3", 2, 1.)]]
    effects = early_effects(records)
    assert len(effects) == 3
    assert all(r["seeds"] == [0] for r in effects)
    assert next(r for r in effects if r["candidate"] == "constant")["delta"] == pytest.approx(.3)


@pytest.mark.parametrize("depth", [2, 8, 16])
@pytest.mark.parametrize("novelty", ["tool_swap", "tool_resource_swap"])
def test_native_swap_requires_incompatible_tools_and_both_regimes_are_solvable(depth, novelty):
    pytest.importorskip("gym_novel_gridworlds2")
    from empg.envs.novelgym_env import NovelGymBenchmark, nominal_solution_length
    from benchmarks.nonstationary.warmup import expert_actions
    bench = NovelGymBenchmark(recipe_depth=depth, suite_version=5, novelty=novelty)
    old = bench.make_env(bench.tasks("train")[0])
    bench.intervention = {"regime": "novelty", "change": "rules"}
    new = bench.make_env(bench.tasks("train")[0])
    try:
        assert old.reset() == new.reset()  # no regime in observation, actions or keys
        for env, correct, wrong in ((old, "axe", "pickaxe"), (new, "pickaxe", "axe")):
            env.step(f"select_{correct}")
            env.step(f"select_{wrong}")  # selecting both cannot prepare both simultaneously
            env.step("approach_log")
            before = env._info(False, 0)["state_keys"]
            _, reward, done, info = env.step("break_block")
            assert info["intervention_metrics"]["action_failures"] == 1 and not reward and not done
            assert before == info["state_keys"]  # failed loop earns no progress novelty
            env.reset()
            if env.regime == "novelty":
                for old_action in expert_actions(depth, "tool_swap"):
                    _, reward, done, info = env.step(old_action)
                assert not reward and not done and not info["won"]  # the complete old plan fails
                env.reset()
            actions = list(expert_actions(depth, "tool_swap"))
            actions[0] = f"select_{correct}"
            if novelty == "tool_resource_swap" and env.regime == "novelty":
                actions = ["approach_birch_log" if a == "approach_log" else a for a in actions]
            assert len(actions) == nominal_solution_length(depth, "tool_swap", env.regime)
            for action in actions:
                _, reward, done, info = env.step(action)
                assert not info["intervention_metrics"]["action_failures"]
            assert done and reward == 1 and info["won"]
    finally:
        old.close()
        new.close()


def test_v5_warmup_uses_only_valid_baseline_targets_and_final_panel_is_fresh():
    pytest.importorskip("gym_novel_gridworlds2")
    from empg.envs.novelgym_env import NovelGymBenchmark
    from benchmarks.nonstationary.warmup import weighted_baseline_examples
    bench = NovelGymBenchmark(recipe_depth=2, suite_version=5, novelty="tool_swap")
    rows = list(weighted_baseline_examples(bench, bench.tasks("train")[0], 1., np.random.default_rng(1), .05))
    assert rows[0][1:] == ("select_axe", .95) and rows[1][1:] == ("select_pickaxe", .05)
    assert all(int(task.split(":")[-1]) >= 5000000 for task in bench.tasks("valid_unseen"))
    with pytest.raises(ValueError, match="version 5"):
        NovelGymBenchmark(suite_version=4, novelty="tool_swap")


def test_resource_affordance_examples_never_demonstrate_changed_plank_recipe():
    pytest.importorskip("gym_novel_gridworlds2")
    from empg.envs.novelgym_env import NovelGymBenchmark
    from benchmarks.nonstationary.warmup import weighted_baseline_examples
    bench = NovelGymBenchmark(recipe_depth=2, suite_version=5, novelty="tool_resource_swap")
    class AlwaysDetour:
        def random(self):
            return 0.
    rows = list(weighted_baseline_examples(bench, bench.tasks("train")[0], 1., AlwaysDetour(), .05, .05))
    birch = [(prompt, weight) for prompt, action, weight in rows if action == "approach_birch_log"]
    assert birch and all(weight == .05 for _, weight in birch)
    assert any(action == "break_block" and '"ahead":"birch_log"' in prompt for prompt, action, _ in rows)
    for prompt, action, weight in rows:
        if action == "craft_planks":
            inventory = json.loads(next(line for line in prompt.splitlines() if line.startswith('{"position"')))["inventory"]
            assert inventory.get("log", 0) > 0  # baseline ingredient, never only birch


@pytest.mark.parametrize("augmented", [False, True])
def test_inventory_curriculum_solves_native_baseline_when_resources_are_depleted(augmented):
    pytest.importorskip("gym_novel_gridworlds2")
    from empg.envs.novelgym_env import NovelGymBenchmark
    from benchmarks.nonstationary.warmup import weighted_baseline_examples
    class AlwaysDetour:
        def random(self):
            return 0.
    bench = NovelGymBenchmark(recipe_depth=8, suite_version=5, novelty="tool_resource_swap")
    rows = list(weighted_baseline_examples(bench, bench.tasks("train")[0], 1., AlwaysDetour(), .05, .2,
                                          float(augmented)))
    states = [(json.loads(next(line for line in prompt.splitlines() if line.startswith('{"position"'))), action)
              for prompt, action, _ in rows]
    if augmented:
        assert any(s["inventory"].get("log", 0) > 1 and s["inventory"].get("planks") and
                   action.startswith("craft_component_") for s, action in states)
        assert all(action != "approach_log" for s, action in states)  # all logs already collected
    else:
        assert all(action != "approach_birch_log" for s, action in states if s["inventory"].get("birch_log"))


def test_actual_training_stops_before_changed_rule_update_when_switch_is_uninformative(tmp_path, monkeypatch):
    pytest.importorskip("gym_novel_gridworlds2")
    import torch
    from contextlib import nullcontext
    from empg import trainer
    class RobustPolicy:
        def __init__(self, cfg, **kwargs):
            self.cfg, self.p = cfg, torch.nn.Parameter(torch.tensor(0.))
        def parameters(self):
            return [self.p]
        def generation(self):
            return nullcontext()
        def sampling(self, seed):
            return nullcontext()
        def generate(self, prompts, greedy=False):
            actions = []
            for prompt in prompts:
                state = json.loads(next(line for line in prompt.splitlines() if line.startswith('{"position"')))
                inventory = state["inventory"]
                if inventory.get("planks"):
                    action = "craft_pogo_stick" if inventory.get("component_01") else "craft_component_01"
                elif inventory.get("log"):
                    action = "craft_planks"
                elif state["selected"] is None:
                    action = "select_axe"
                elif state["ahead"] != "log":
                    action = "approach_log"
                elif state["selected"] == "axe" and "\nOperation failed.\n" in prompt:
                    action = "select_pickaxe"
                else:
                    action = "break_block"
                actions.append("action: " + action)
            return [[1]] * len(prompts), [[2]] * len(prompts), actions
        def truncated(self, ids):
            return False
        def close(self):
            pass
    updates = []
    def update(policy, optimizer, trajectories, cfg, rng, **kwargs):
        updates.append(kwargs["iteration"])
        stats = {key: 0. for key in ("reward", "invalid_rate", "entropy_mean", "kl", "revisit_rate",
                                    "any_success_frac", "resp_len_p99", "trunc_rate", "action_failure_rate")}
        stats.update(success=1., ep_len=9., episodes=len(trajectories), episodes_with_failure=0)
        return stats
    monkeypatch.setattr(trainer, "LLMPolicy", RobustPolicy)
    monkeypatch.setattr(trainer, "update", update)
    monkeypatch.setattr(trainer, "gpu_memory_check", lambda *args: {})
    cfg = load("grpo", "novelgym_shift", [f"out_dir={tmp_path}", "env.novelty=tool_swap", "train.iterations=4", "train.games_per_iter=1",
        "train.group_size=2", "nonstationary.switch_iteration=3", "nonstationary.probe_tasks=4",
        "nonstationary.probe_every=2"])
    with pytest.raises(RuntimeError, match="Non-informative switch"):
        trainer.train(cfg, log=lambda *args: None)
    assert updates == [1, 2]
    gate = json.loads((cfg.run_dir / "shift_gate.json").read_text())
    assert not gate["passed"] and gate["changed_rule_success_before_learning"] == 1.
    assert not (cfg.run_dir / "training_complete.json").exists()
    assert len((cfg.run_dir / "metrics.jsonl").read_text().splitlines()) == 2
    from benchmarks.nonstationary import reporting
    monkeypatch.setattr(reporting, "plot_curves", lambda *args: None)
    monkeypatch.setattr(reporting, "plot_behavior_curves", lambda *args: None)
    payload = reporting.report([dict(cfg=cfg, depth=2, novelty="tool_swap", schedule="switch", seed=0,
                                     treatment="constant")], tmp_path / "report")
    assert not payload["runs"][0]["complete"]
    assert "qualification failed" in payload["runs"][0]["adaptation"]["recovery_status"]


def test_compound_change_rejects_old_wood_even_after_correct_tool_is_found():
    pytest.importorskip("gym_novel_gridworlds2")
    from empg.envs.novelgym_env import NovelGymEnv
    env = NovelGymEnv("craft:2:7", novelty="tool_resource_swap", regime="novelty")
    try:
        env.reset()
        for action in ("select_pickaxe", "approach_log", "break_block"):
            assert not env.step(action)[3]["intervention_metrics"]["action_failures"]
        before = env._info(False, 0)["state_keys"]
        assert env.step("craft_planks")[3]["intervention_metrics"]["action_failures"]
        assert before == env._info(False, 0)["state_keys"]
        for action in ("approach_birch_log", "break_block", "craft_planks"):
            assert not env.step(action)[3]["intervention_metrics"]["action_failures"]
        assert env.entity.inventory["planks"] == 1
    finally:
        env.close()


def test_resource_focus_rewards_approach_but_not_repeating_it_or_failed_crafting():
    pytest.importorskip("gym_novel_gridworlds2")
    from empg.envs.novelgym_env import NovelGymEnv
    from empg.curiosity import CuriosityConfig, intrinsic_rewards
    env = NovelGymEnv("craft:2:7", novelty="tool_resource_swap", regime="novelty")
    try:
        env.reset()
        env.step("select_pickaxe")
        _, _, _, log = env.step("approach_log")
        _, _, _, birch = env.step("approach_birch_log")
        _, _, _, repeat = env.step("approach_birch_log")
        _, _, _, failure = env.step("craft_planks")
        assert log["state_keys"]["progress"] == birch["state_keys"]["progress"]
        assert log["state_keys"]["progress_focus"] != birch["state_keys"]["progress_focus"]
        keys = [p["state_keys"]["progress_focus"] for p in (log, birch, repeat, failure)]
        bonus = intrinsic_rewards([keys], [0], [False], CuriosityConfig(weight=.05, bonus="first_visit"))
        np.testing.assert_allclose(bonus, [.05, 0., 0.])
    finally:
        env.close()
