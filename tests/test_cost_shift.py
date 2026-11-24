import dataclasses
import json

import pytest

from benchmarks.adaptation import summarize
from benchmarks.common import load
from benchmarks.statistics import paired_comparison
from empg.nonstationary import shift_evidence


def panel(value, regime="novelty", iteration=4):
    return {"all": 1., "env_return": value, "regime": regime, "iteration": iteration,
            "protocol": {"split": "valid_seen", "intervention": {"regime": regime}},
            "per_task": [{"task": str(i), "won": True, "env_return": value} for i in range(8)]}


def test_success_ceiling_can_still_have_an_informative_return_shock():
    nc = load("grpo", "novelgym_cost").nonstationary
    old, changed = panel(.91, "baseline"), panel(.89)
    gate = shift_evidence(old, changed, nc)
    assert gate["passed"] and gate["pre_change_success"] == gate["changed_rule_success_before_learning"] == 1
    assert gate["return_drop"] == pytest.approx(.02)
    assert shift_evidence(old, panel(.895), nc)["passed"]  # exactly the 0.015 drop, allowing float roundoff
    assert not shift_evidence(old, panel(.91), nc)["passed"]
    rows = [{"iteration": 4}, {"iteration": 5}]
    result = summarize(rows, [old, changed, panel(.91, iteration=5)], nc)
    assert result["adaptation_interpretable"] and result["recovery_updates"] == 1
    assert result["recovery_metric"] == "env_return" and result["recovery_target"] == pytest.approx(.905)
    assert result["heldout_shortfall_auc_updates"] == pytest.approx(.0075)


def test_return_bootstrap_uses_actual_continuous_returns_not_win_labels():
    left, right = panel(.67), panel(.65)
    left["seed"] = right["seed"] = 0
    assert paired_comparison([left], [right], bootstrap=10)["delta"] == 0
    result = paired_comparison([left], [right], bootstrap=10, metric="env_return")
    assert result["delta"] == pytest.approx(-.02) and result["metric"] == "env_return"
    from benchmarks.nonstationary.reporting import paired_interaction
    cells = []
    for value in (.60, .65, .64, .65):
        run = panel(value)
        run["seed"] = 0
        cells.append([run])
    assert paired_interaction(cells)["delta"] == 0
    assert paired_interaction(cells, "env_return")["delta"] == pytest.approx(.04)


def test_native_action_cost_makes_feedback_recovery_more_expensive_than_correct_initial_choice():
    pytest.importorskip("gym_novel_gridworlds2")
    from empg.envs.novelgym_env import NovelGymEnv
    from benchmarks.nonstationary.warmup import expert_actions
    def run(regime, recover):
        env = NovelGymEnv("craft:2:7", novelty="tool_swap", regime=regime, action_cost=.01)
        total = 0.
        try:
            obs, info = env.reset()
            assert "every action costs 0.01" in info["task"]
            actions = list(expert_actions(2, "tool_swap"))
            if regime == "novelty":
                actions[0] = "select_pickaxe"
                if recover:
                    actions = ["select_axe", "approach_log", "break_block", "select_pickaxe", "break_block",
                               *actions[3:]]
            for action in actions:
                _, reward, done, info = env.step(action)
                total += reward
            assert done and info["won"]
            return total, len(actions)
        finally:
            env.close()
    old, old_steps = run("baseline", False)
    adapted, adapted_steps = run("novelty", False)
    recovering, recovery_steps = run("novelty", True)
    assert old == adapted == pytest.approx(1 - .01 * old_steps)
    assert adapted_steps == old_steps == 9 and recovery_steps == 11
    assert adapted - recovering == pytest.approx(.02)


def test_report_separates_return_effects_when_every_policy_completes_every_task(tmp_path):
    from benchmarks.evaluate import evaluation_protocol, eval_path
    from benchmarks.nonstationary import matrix
    from empg.config import config_dict, config_fingerprint
    args = matrix.parser().parse_args(["--tier", "novelgym_cost", "--novelties", "tool_swap",
        "--runs", str(tmp_path / "runs"), "--out", str(tmp_path / "report"),
        "--treatments", "none", "constant", "oracle"])
    jobs = matrix.plan(args)
    for job in jobs:
        if "alias_of" in job:
            continue
        cfg = job["cfg"]
        cfg.run_dir.mkdir(parents=True)
        (cfg.run_dir / "config.json").write_text(json.dumps(config_dict(cfg)))
        (cfg.run_dir / "training_complete.json").write_text(json.dumps({"config_fingerprint": config_fingerprint(cfg)}))
        value = .64 if job["schedule"] == "stationary" else {"none": .60, "constant": .62, "oracle_x3": .65}[job["treatment"]]
        eval_path(cfg).write_text(json.dumps({"seed": cfg.seed, "all": 1., "env_return": value,
            "protocol": evaluation_protocol(cfg), "config_fingerprint": config_fingerprint(cfg),
            "per_task": [{"task": "t", "won": True, "env_return": value}]}))
    result = matrix.report(jobs, tmp_path / "report")
    assert all(r["delta"] == 0 for r in result["comparisons"])
    constant = next(r for r in result["return_comparisons"]
                    if r["schedule"] == "switch" and r["candidate"] == "constant")
    assert constant["delta"] == pytest.approx(.02)
    interaction = next(r for r in result["return_comparisons"]
                       if r["schedule"] == "switch-minus-stationary" and r["candidate"] == "constant")
    assert interaction["delta"] == pytest.approx(.02)
