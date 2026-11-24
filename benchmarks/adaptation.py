"""Fixed-panel probes using the loaded policy and reusable environment workers."""

import dataclasses
import csv
import json
import random
import time

import numpy as np

from benchmarks.evaluate import evaluate
from empg.envs.base import make_benchmark


class AdaptationProbes:
    def __init__(self, policy, cfg, log=print):
        nc = cfg.nonstationary
        self.policy, self.log = policy, log
        self.cfg = dataclasses.replace(cfg, eval=nc.probe_eval_config(cfg.eval))
        self.bench = make_benchmark(cfg.benchmark, **cfg.env)
        self.file = (cfg.run_dir / "adaptation_probes.jsonl").open("w")
        self.seconds = 0.0
        self.shift_gate = None

    def run(self, iteration, **training_cost):
        start = time.perf_counter()
        # Evaluation must not perturb either legacy global RNG, including in
        # serial env mode. policy.sampling separately isolates torch/vLLM RNG.
        py_state, np_state = random.getstate(), np.random.get_state()
        panels = {}
        try:
            # One wake/sleep (or HF merge/unmerge) for ALL regimes. Each evaluate
            # still resets its sampling stream, so regime order cannot alter it.
            with self.policy.sampling(self.cfg.nonstationary.probe_seed), self.policy.generation():
                for regime in self.cfg.nonstationary.probe_regimes:
                    self.log(f"  adaptation probe after update {iteration}: {regime}")
                    result, _ = evaluate(self.policy, self.cfg, self.log, regime=regime, benchmark=self.bench)
                    result.update(iteration=iteration, regime=regime, **training_cost)
                    panels[regime] = result
                    self.file.write(json.dumps(result) + "\n")
                    self.file.flush()
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            self.seconds += time.perf_counter() - start
        nc = self.cfg.nonstationary
        if nc.minimum_shift_drop and nc.schedule == "switch" and iteration == nc.switch_iteration - 1:
            from empg.nonstationary import shift_evidence
            from benchmarks.artifacts import write_json
            self.shift_gate = shift_evidence(panels[nc.initial_regime], panels[nc.final_regime], nc)
            write_json(self.cfg.run_dir / "shift_gate.json", self.shift_gate)

    def require_shift(self):
        if self.shift_gate is not None and not self.shift_gate["passed"]:
            raise RuntimeError("Non-informative switch: development shift gate failed; see shift_gate.json. "
                               "Stopped before changed-rule training; do not count this as a recovery result.")

    def close(self):
        try:
            self.file.close()
        finally:
            if hasattr(self.bench, "close"):
                self.bench.close()


def summarize(rows, probes, nc):
    """Descriptive per-run adaptation, never treat missing recovery as zero.

    Recovery uses the latest pre-switch old-regime held-out success as its
    reference. It is first observed threshold crossing, not a convergence claim.
    """
    if nc.schedule == "recurring":
        events = []
        points = nc.change_points()
        for index, point in enumerate(points):
            end = points[index + 1] if index + 1 < len(points) else float("inf")
            event = dataclasses.replace(nc, schedule="switch", switch_iteration=point, switch_iterations=[],
                        initial_regime=nc.regime_at(point - 1), final_regime=nc.regime_at(point))
            events.append(summarize([r for r in rows if r["iteration"] < end],
                                    [p for p in probes if p["iteration"] < end], event))
        return {"schedule": "recurring", "change": nc.change, "events": events,
                "switch_iteration": nc.switch_iteration, "completed_iterations": rows[-1]["iteration"] if rows else 0,
                "shift_observed": any(e["shift_observed"] for e in events),
                "post_boundary_episodes": sum(r.get("episodes", 0) for r in rows if r["iteration"] >= nc.switch_iteration),
                "post_boundary_env_return": sum(r.get("env_return_sum", 0) for r in rows if r["iteration"] >= nc.switch_iteration),
                "recovery_updates": None,
                "adaptation_interpretable": bool(events) and all(e["adaptation_interpretable"] for e in events),
                "competence_status": "see per-change events", "probe_count": len(probes)}
    post = [r for r in rows if r["iteration"] >= nc.switch_iteration]
    result = {"schedule": nc.schedule, "change": nc.change,
              "switch_iteration": nc.switch_iteration,
              "shift_observed": nc.schedule == "switch" and bool(post),
              "completed_iterations": rows[-1]["iteration"] if rows else 0,
              "post_boundary_episodes": sum(r.get("episodes", 0) for r in post),
              "post_boundary_env_steps": sum(r.get("n_steps", 0) for r in post),
              "post_boundary_env_return": sum(r.get("env_return_sum", 0) for r in post),
              "recovery_target": None, "recovery_updates": None,
              "recovery_env_steps": None, "recovery_response_tokens": None,
              "recovery_training_seconds": None, "probe_count": len(probes)}
    result.update(adaptation_interpretable=False, competence_status="no pre-switch probe")
    early = [r for r in post if r["iteration"] < nc.switch_iteration + 4]
    for label, batches in (("early", early), ("post", post)):
        episodes = sum(r.get("episodes", 0) for r in batches)
        result[f"{label}_episodes"] = episodes
        if episodes and all("failed_actions" in r for r in batches):
            failures = sum(r["failed_actions"] for r in batches)
            steps = sum(r.get("n_steps", 0) for r in batches)
            result.update({f"{label}_failed_actions": failures,
                           f"{label}_failed_actions_per_episode": failures / episodes,
                           f"{label}_steps_per_episode": steps / episodes,
                           f"{label}_env_return_per_episode": sum(r.get("env_return_sum", 0.) for r in batches) / episodes,
                           f"{label}_success": sum(r["success"] * r["episodes"] for r in batches) / episodes,
                           f"{label}_first_harvest_steps_censored_mean": sum(r["first_harvest_step_sum"] for r in batches) / episodes,
                           f"{label}_harvest_observed_fraction": sum(r["first_harvest_observed_episodes"] for r in batches) / episodes})
    result["early_window_updates"] = 4
    result["early_window_complete"] = len(early) == 4
    if nc.schedule != "switch":
        result["competence_status"] = "not applicable (stationary)"
        return result
    before = [p for p in probes if p["iteration"] < nc.switch_iteration and p["regime"] == nc.initial_regime]
    after = [p for p in probes if p["iteration"] >= nc.switch_iteration and p["regime"] == nc.final_regime]
    if not before:
        return result
    reference = max(before, key=lambda p: p["iteration"])
    counterfactual = [p for p in probes if p["iteration"] == reference["iteration"] and p["regime"] == nc.final_regime]
    if counterfactual:
        result["immediate_shift_success"] = counterfactual[-1]["all"]
        result["immediate_shift_drop"] = reference["all"] - counterfactual[-1]["all"]
    result["pre_shift_success"] = reference["all"]
    successes = sum(bool(r["won"]) for r in reference["per_task"]) if "per_task" in reference else None
    result["pre_shift_successes"] = successes
    competent = (reference["all"] >= nc.competence_min_success and successes is not None and
                 successes >= nc.competence_min_successes)
    result["competence_status"] = ("established" if competent else "insufficient pre-switch success"
                                   if successes is not None else "missing per-task probe data")
    score = (lambda p: p["env_return"]) if nc.shift_metric == "env_return" else (lambda p: p["all"])
    result["recovery_metric"] = nc.shift_metric
    epsilon = 1e-12 if nc.shift_metric == "env_return" else 0.
    metric_drop = score(reference) - score(counterfactual[-1]) if counterfactual else None
    result["immediate_metric_drop"] = metric_drop
    affected = metric_drop is not None and metric_drop > epsilon
    if nc.minimum_shift_drop:
        affected = affected and metric_drop >= nc.minimum_shift_drop - epsilon
    result["adaptation_interpretable"] = competent and affected and bool(after) and result["shift_observed"]
    if after:
        result["post_shift_success"] = after[-1]["all"]
    if nc.shift_metric == "success" and reference["all"] <= 0:
        return result
    target = (score(reference) - nc.recovery_tolerance if nc.shift_metric == "env_return"
              else reference["all"] * nc.recovery_fraction)
    result["recovery_target"] = target
    if counterfactual and score(counterfactual[-1]) >= target - epsilon:
        result.update(recovery_status="already above threshold before change", recovery_updates=0,
                      recovery_env_steps=0, recovery_response_tokens=0, recovery_training_seconds=0.,
                      adaptation_interpretable=False)
        return result
    result["recovery_status"] = "not observed"
    curve = ([counterfactual[-1]] if counterfactual else []) + sorted(after, key=lambda p: p["iteration"])
    result["heldout_shortfall_auc_updates"] = sum(
        (b["iteration"] - a["iteration"]) * (max(0., target - score(a)) + max(0., target - score(b))) / 2
        for a, b in zip(curve, curve[1:])) if len(curve) > 1 else None
    result["shortfall_definition"] = f"trapezoidal area of observed positive {nc.shift_metric} threshold deficits times updates"
    recovered = next((p for p in after if score(p) >= target - epsilon), None)
    boundary = next((r for r in rows if r["iteration"] == nc.switch_iteration - 1), {})
    if recovered:
        result["recovery_status"] = "first observed crossing"
        result["recovery_updates"] = recovered["iteration"] - nc.switch_iteration + 1
        earlier = [p["iteration"] for p in curve if p["iteration"] < recovered["iteration"]]
        lower = max(earlier) - nc.switch_iteration + 2 if earlier else 0
        result["recovery_updates_interval"] = [lower, result["recovery_updates"]]
        for label, key in (("env_steps", "env_steps_total"), ("response_tokens", "response_tokens_total"),
                           ("training_seconds", "seconds_total")):
            if key in recovered and key in boundary:
                result[f"recovery_{label}"] = recovered[key] - boundary[key]
    return result


def write_report(runs, out, seeds=None, arms=None):
    from benchmarks.report import read_jsonl, run_dirs
    from empg.config import Config, _build
    summaries, panels = [], []
    for directory, arm in run_dirs(runs, seeds, arms):
        config_file = directory / "config.json"
        if arm == "base" or not config_file.exists():
            continue
        cfg = _build(Config, json.loads(config_file.read_text()))
        if not cfg.nonstationary.enabled:
            continue
        rows = read_jsonl(directory / "metrics.jsonl")
        probes = read_jsonl(directory / "adaptation_probes.jsonl")
        summary = summarize(rows, probes, cfg.nonstationary)
        summary.update(method=arm, seed=cfg.seed, curiosity_weight=cfg.advantage.curiosity.weight,
                       probe_seconds_total=rows[-1].get("probe_seconds_total", 0.) if rows else 0.)
        summaries.append(summary)
        panels.append((f"{arm} s{cfg.seed}", probes, cfg.nonstationary))
    if not summaries:
        return ""
    (out / "adaptation_summary.json").write_text(json.dumps(summaries, indent=2))
    fields = list(dict.fromkeys(k for r in summaries for k in r))
    with (out / "adaptation_runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(summaries)
    text = ("## Adaptation to environment changes\n\n"
            "Extrinsic returns exclude curiosity and formatting penalties. Post-boundary totals use the "
            "configured switch boundary even in stationary controls. Recovery is the first held-out probe "
            "reaching the configured success fraction or returning within the configured tolerance of old-regime return. "
            "Missing recovery, disabled probes, and a zero pre-switch reference are reported as unavailable. "
            "Shortfall is a trapezoidal area over update intervals, not oracle regret. Policies already above "
            "threshold before the switch have zero recovery updates and are excluded from adaptation interpretation.\n\n"
            "Pre-switch competence must meet both the configured success-rate and successful-task thresholds. "
            "Insufficient competence makes adaptation conclusions inconclusive, even if a descriptive recovery crossing exists.\n\n"
            "| Method | Seed | Schedule | Shift reached | Post-boundary episodes | Extrinsic return | Recovery updates | Competence |\n"
            "|---|---:|---|---|---:|---:|---:|---|\n")
    for r in summaries:
        recovery = r["recovery_updates"] if r["recovery_updates"] is not None else "unavailable"
        text += (f"| {r['method']} | {r['seed']} | {r['schedule']} | {r['shift_observed']} | "
                 f"{r['post_boundary_episodes']} | {r['post_boundary_env_return']:.3f} | {recovery} | {r['competence_status']} |\n")
    (out / "adaptation.md").write_text(text)
    if any(p for _, p, _ in panels):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 5))
        for label, probes, nc in panels:
            for regime in nc.probe_regimes:
                values = [p for p in probes if p["regime"] == regime]
                if values:
                    ax.plot([p["env_steps_total"] for p in values], [p["all"] for p in values],
                            marker=".", linestyle="--" if regime == "baseline" else "-",
                            label=f"{label}, {regime}")
        ax.set(xlabel="Training environment steps (probes excluded)", ylabel="Held-out success", ylim=(-.02, 1.02))
        ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(out / "adaptation_curves.png", dpi=150)
        plt.close(fig)
    return text
