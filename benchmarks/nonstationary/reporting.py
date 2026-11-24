"""Paired effects, competence checks and learning curves."""

import json
from pathlib import Path
from .artifacts import write_json as _write, read_jsonl


def report(jobs, out):
    from benchmarks.adaptation import summarize
    from benchmarks.evaluate import eval_path
    from benchmarks.statistics import paired_comparison
    from empg.config import config_matches
    from benchmarks.suite import _finished, _matching_eval
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    completed, records, panels = {}, [], {}
    for job in jobs:
        cfg = jobs[job["alias_of"]]["cfg"] if "alias_of" in job else job["cfg"]
        identity = {k: job[k] for k in ("depth", "novelty", "schedule", "seed", "treatment")}
        saved = cfg.run_dir / "config.json"
        if saved.exists() and not config_matches(json.loads(saved.read_text()), cfg):
            raise ValueError(f"configuration mismatch: {saved}")
        rows = read_jsonl(cfg.run_dir / "metrics.jsonl")
        probes = read_jsonl(cfg.run_dir / "adaptation_probes.jsonl")
        record = {**identity, "adaptation": summarize(rows, probes, cfg.nonstationary),
                  "curiosity_key": cfg.advantage.curiosity.key,
                  "optional_reserve": bool(job.get("optional_reserve", False)),
                  "updates": len(rows), "complete": False,
                  "last_curiosity_weight": rows[-1].get("curiosity_weight") if rows else None,
                  "detector_triggers": sum(bool(r.get("curiosity_detector_triggered")) for r in rows),
                  "env_steps": sum(r.get("n_steps", 0) for r in rows),
                  "response_tokens": rows[-1].get("response_tokens_total", 0) if rows else 0,
                  "training_seconds": rows[-1].get("seconds_total", 0) if rows else 0,
                  "peak_vram_gib": max((r.get("gpu_peak_gb", 0) for r in rows), default=0),
                  "mean_truncation": sum(r.get("trunc_rate", 0) for r in rows) / max(1, len(rows))}
        gate_path = cfg.run_dir / "shift_gate.json"
        if gate_path.exists():
            record["shift_gate"] = json.loads(gate_path.read_text())
            if not record["shift_gate"]["passed"]:
                record["adaptation"]["recovery_status"] = "qualification failed before changed-rule training"
        observed = [r for r in rows if r.get("regime") == "novelty"]
        if observed and "tool_selection_episodes" in observed[0]:
            episodes = sum(r["episodes"] for r in observed)
            record["changed_rule_behavior"] = {
                "episodes": episodes,
                "tool_selection_fraction": sum(r["tool_selection_episodes"] for r in observed) / episodes,
                "harvesting_fraction": sum(r["harvesting_episodes"] for r in observed) / episodes,
                "max_component_depth": max(r["max_component_depth"] for r in observed),
                "repeated_failed_actions": sum(r["repeated_failed_actions"] for r in observed)}
        if "alias_of" in job:
            record["reused_from"] = str(cfg.run_dir)
        # Final adapter/evaluation completion is required to enter comparisons.
        path = eval_path(cfg)
        if _finished(cfg) and _matching_eval(path, cfg):
            result = json.loads(path.read_text())
            cohort = "reserve" if job.get("optional_reserve") else "primary"
            key = (cohort, job["depth"], job["novelty"], job["schedule"], job["treatment"])
            completed.setdefault(key, []).append(result)
            record.update(complete=True, success=result["all"], env_return=result.get("env_return"))
        records.append(record)
        panels[str(cfg.run_dir)] = {"metrics": rows, "probes": probes}
    comparisons = []
    for (cohort, depth, novelty, schedule, candidate), right in completed.items():
        if candidate in ("none", "constant"):
            continue
        controls = ["constant", "none"]
        if candidate.startswith(("oracle_", "detected_")):
            suffix = candidate[candidate.index("_"):]
            controls += ["high" + suffix, "matched" + suffix]
        for control in controls:
            left = completed.get((cohort, depth, novelty, schedule, control), [])
            common = {r["seed"] for r in left} & {r["seed"] for r in right}
            if common:
                comparison = paired_comparison([r for r in left if r["seed"] in common],
                                               [r for r in right if r["seed"] in common])
                comparisons.append({"cohort": cohort, "depth": depth, "novelty": novelty, "schedule": schedule,
                                    "control": control, "candidate": candidate, **comparison})
    # Also report whether introducing curiosity helps at all.
    for (cohort, depth, novelty, schedule, candidate), right in completed.items():
        if candidate != "constant":
            continue
        left = completed.get((cohort, depth, novelty, schedule, "none"), [])
        common = {r["seed"] for r in left} & {r["seed"] for r in right}
        if common:
            comparisons.append({"cohort": cohort, "depth": depth, "novelty": novelty, "schedule": schedule,
                "control": "none", "candidate": candidate,
                **paired_comparison([r for r in left if r["seed"] in common], [r for r in right if r["seed"] in common])})
    # Does the treatment help more when rules actually change? Preserve the
    # seed/task pairing across all four cells; numeric rows below are effects,
    # not fabricated binary outcomes or additional observations.
    return_comparisons = []
    for (cohort, depth, novelty, schedule, candidate), switched_right in completed.items():
        if schedule != "switch" or candidate == "none":
            continue
        control = "none" if candidate == "constant" else "constant"
        cells = [completed.get((cohort, depth, novelty, s, t), []) for s, t in
                 (("switch", control), ("switch", candidate),
                  ("stationary", control), ("stationary", candidate))]
        for metric, target in (("won", comparisons), ("env_return", return_comparisons)):
            interaction = paired_interaction(cells, metric)
            if interaction is not None:
                target.append({"cohort": cohort, "depth": depth, "novelty": novelty, "schedule": "switch-minus-stationary",
                    "control": control, "candidate": candidate, "effect_type": "paired interaction", **interaction})
    for contrast in comparisons:
        if contrast["schedule"] == "switch-minus-stationary":
            continue
        key = tuple(contrast[k] for k in ("cohort", "depth", "novelty", "schedule"))
        left, right = (completed.get((*key, contrast[k]), []) for k in ("control", "candidate"))
        common = {r["seed"] for r in left} & {r["seed"] for r in right}
        left, right = ([r for r in arm if r["seed"] in common] for arm in (left, right))
        if not common or not all("env_return" in task for arm in (left, right) for run in arm for task in run["per_task"]):
            continue
        return_comparisons.append({k: contrast[k] for k in ("cohort", "depth", "novelty", "schedule", "control", "candidate")} |
                                  paired_comparison(left, right, metric="env_return"))
    early_comparisons = early_effects(records)
    payload = {"runs": records, "comparisons": comparisons, "return_comparisons": return_comparisons,
               "early_comparisons": early_comparisons}
    _write(out / "summary.json", payload)
    _write(out / "learning_curves.json", panels)
    text = ("# Curiosity after environment changes\n\n"
            "Custom text crafting suite on pinned NovelGridWorldsV2; these are not published NovelGym scores. "
            "Oracle boosts use privileged change timing; detected boosts use prior observed action failures. "
            "Matched controls match planned coefficient exposure, not realized intrinsic rewards. "
            "Only completed matched seed/task pairs enter comparisons. One-seed intervals describe task variability only. "
            "A degenerate interval is not evidence of equivalence. "
            "Time-admitted reserve replications are reported separately from the fixed primary study.\n\n"
            "Declared action costs, where enabled, are included in extrinsic return.\n\n"
            "| Cohort | Depth | Change | Schedule | Seed | Treatment | Success | Return | Competence | Recovery status | Observed updates | Steps | Seconds |\n"
            "|---|---|---|---|---:|---|---:|---:|---|---|---:|---:|---:|\n")
    for row in records:
        success = f"{100 * row['success']:.1f}%" if row["complete"] else "unavailable"
        cohort = "reserve" if row["optional_reserve"] else "primary"
        return_label = f"{row['env_return']:.4f}" if row.get("env_return") is not None else "unavailable"
        text += (f"| {cohort} | {row['depth']} | {row['novelty']} | {row['schedule']} | {row['seed']} | {row['treatment']} | "
                 f"{success} | {return_label} | {row['adaptation']['competence_status']} | "
                 f"{row['adaptation'].get('recovery_status', 'not applicable or unavailable')} | "
                 f"{row['adaptation']['recovery_updates'] if row['adaptation']['recovery_updates'] is not None else 'unavailable'} | "
                 f"{row['env_steps']} | {row['training_seconds']:.0f} |\n")
    text += ("\n| Cohort | Depth | Change | Schedule | Candidate − control | Difference | 95% interval | Paired seeds |\n"
             "|---|---|---|---|---|---:|---|---|\n")
    for row in comparisons:
        lo, hi = row["ci95"]
        text += (f"| {row['cohort']} | {row['depth']} | {row['novelty']} | {row['schedule']} | {row['candidate']} − {row['control']} | "
                 f"{100 * row['delta']:+.1f} pp | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {row['seeds']} |\n")
    if return_comparisons:
        text += ("\n| Cohort | Schedule | Candidate - control | Extrinsic return difference | 95% interval | Paired seeds |\n"
                 "|---|---|---|---:|---|---|\n")
        for row in return_comparisons:
            lo, hi = row["ci95"]
            text += (f"| {row['cohort']} | {row['schedule']} | {row['candidate']} - {row['control']} | "
                     f"{row['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {row['seeds']} |\n")
    text += ("\nEarly behavior uses the first four post-boundary training updates, with episode-weighted success and failure counts. "
             "Steps to first harvest are censored at episode termination when no harvest occurred; the observed-harvest "
             "fraction is reported alongside them. These measurements do not alter the configured extrinsic objective.\n\n"
             "| Cohort | Schedule | Candidate - control | Metric | Mean difference | Paired seed differences |\n"
             "|---|---|---|---|---:|---|\n")
    for row in early_comparisons:
        text += (f"| {row['cohort']} | {row['schedule']} | {row['candidate']} - {row['control']} | {row['metric']} | "
                 f"{row['delta']:+.4f} | {row['seed_deltas']} |\n")
    text += "\nRecovery metrics and per-change competence are in summary.json; update/probe trajectories are in learning_curves.json.\n"
    (out / "comparison.md").write_text(text, encoding="utf-8")
    plot_curves(jobs, panels, out)
    plot_behavior_curves(jobs, panels, out)
    return payload


def paired_interaction(cells, metric="won"):
    """Treatment effect under a switch minus its effect under stationary rules."""
    from benchmarks.statistics import paired_comparison
    common = set.intersection(*({r["seed"] for r in cell} for cell in cells))
    if not common or not all(metric in task for cell in cells for run in cell for task in run["per_task"]):
        return None
    controls, effects = [], []
    for seed in sorted(common):
        rows = [next(r for r in cell if r["seed"] == seed) for cell in cells]
        for left, right in ((rows[0], rows[1]), (rows[2], rows[3]), (rows[0], rows[2])):
            paired_comparison([left], [right], bootstrap=1, metric=metric)
        values = [{r["task"]: float(r[metric]) for r in cell["per_task"]} for cell in rows]
        metadata = {k: rows[0][k] for k in ("seed", "protocol")}
        controls.append({**metadata, "per_task": [{"task": t, metric: 0.} for t in values[0]]})
        effects.append({**metadata, "per_task": [{"task": t,
            metric: values[1][t] - values[0][t] - values[3][t] + values[2][t]} for t in values[0]]})
    return paired_comparison(controls, effects, metric=metric)


def early_effects(records):
    """Descriptive paired seed effects; rollouts are not independent replicates."""
    metrics = ("early_success", "early_env_return_per_episode", "early_failed_actions_per_episode", "early_steps_per_episode",
               "early_first_harvest_steps_censored_mean", "early_harvest_observed_fraction",
             "heldout_shortfall_auc_updates")
    groups = {}
    for row in records:
        if not row["complete"] or not row["adaptation"].get("early_window_complete"):
            continue
        key = ("reserve" if row.get("optional_reserve") else "primary", row["depth"], row["novelty"], row["schedule"])
        groups.setdefault(key, {}).setdefault(row["treatment"], {})[row["seed"]] = row["adaptation"]
    effects = []
    for (cohort, depth, novelty, schedule), arms in groups.items():
        for candidate, right in arms.items():
            for control in ("none", "constant"):
                if candidate == control or candidate == "none" or control not in arms:
                    continue
                left = arms[control]
                for metric in metrics:
                    seeds = sorted(s for s in left.keys() & right.keys()
                                   if left[s].get(metric) is not None and right[s].get(metric) is not None)
                    if not seeds:
                        continue
                    deltas = [right[s][metric] - left[s][metric] for s in seeds]
                    effects.append(dict(cohort=cohort, depth=depth, novelty=novelty, schedule=schedule,
                        candidate=candidate, control=control, metric=metric, seeds=seeds, seed_deltas=deltas,
                        delta=sum(deltas) / len(deltas),
                        note="descriptive paired training-seed differences; positive is better for success, return, and harvest fraction"))
    return effects


def _plot_group(job):
    return (job["depth"], job["novelty"], job["schedule"],
            f"reserve_s{job['seed']}" if job.get("optional_reserve") else "primary")


def plot_curves(jobs, panels, out):
    if not any(p["metrics"] for p in panels.values()):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = sorted({_plot_group(j) for j in jobs})
    for depth, novelty, schedule, cohort in groups:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for job in jobs:
            if _plot_group(job) != (depth, novelty, schedule, cohort) or "alias_of" in job:
                continue
            data = panels[str(job["cfg"].run_dir)]
            rows = data["metrics"]
            label = f"{job['treatment']} s{job['seed']}"
            x = [r["env_steps_total"] for r in rows]
            return_metric = job["cfg"].nonstationary.shift_metric == "env_return"
            for axis, key, title in ((axes[0, 0], "success", "Training success"),
                                      (axes[1, 0], "curiosity_weight", "Effective curiosity coefficient"),
                                      (axes[1, 1], "action_failure_rate", "Observed action failure rate")):
                if key == "success" and return_metric:
                    values = [r["env_return_sum"] / r["episodes"] for r in rows]
                    title = "Training extrinsic return"
                elif key == "action_failure_rate" and job["cfg"].advantage.curiosity.failure_signal == "episode":
                    values = [r.get("episodes_with_failure", float("nan")) / r["episodes"] for r in rows]
                    title = "Fraction of episodes with an observed failure"
                else:
                    values = [r.get(key, float("nan")) for r in rows]
                axis.plot(x, values, label=label)
                axis.set(title=title, xlabel="Training environment steps")
            for regime in ("baseline", "novelty"):
                probe = [p for p in data["probes"] if p["regime"] == regime]
                axes[0, 1].plot([p["env_steps_total"] for p in probe],
                                [p["env_return"] if return_metric else p["all"] for p in probe],
                                marker=".", linestyle="--" if regime == "baseline" else "-",
                                label=f"{label} {regime}")
            axes[0, 1].set(title="Held-out return" if return_metric else "Held-out success", xlabel="Training environment steps")
        for axis in axes.flat:
            if axis.lines:
                axis.legend(fontsize=6)
            axis.grid(alpha=.2)
        fig.suptitle(f"Depth {depth} / {novelty} / {schedule} / {cohort}")
        fig.tight_layout()
        suffix = "" if cohort == "primary" else "_" + cohort
        fig.savefig(out / f"curves_depth_{depth}_{novelty}_{schedule}{suffix}.png", dpi=150)
        plt.close(fig)


def plot_behavior_curves(jobs, panels, out):
    measured = [job for job in jobs if "alias_of" not in job and
                any("tool_selection_episodes" in r for r in panels[str(job["cfg"].run_dir)]["metrics"])]
    if not measured:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for identity in sorted({_plot_group(job) for job in measured}):
        depth, novelty, schedule, cohort = identity
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for job in measured:
            if _plot_group(job) != identity:
                continue
            rows = panels[str(job["cfg"].run_dir)]["metrics"]
            x = [r["iteration"] for r in rows]
            values = ([r["tool_selection_episodes"] / r["episodes"] for r in rows],
                      [r["harvesting_episodes"] / r["episodes"] for r in rows],
                      [r["max_component_depth"] for r in rows],
                      [r["intrinsic_effective_abs"] for r in rows])
            for axis, y in zip(axes.flat, values):
                axis.plot(x, y, marker=".", label=f"{job['treatment']} s{job['seed']}")
        for axis, title in zip(axes.flat, ("Episodes selecting a tool", "Episodes successfully harvesting",
                                         "Highest observed component stage", "Mean absolute centered intrinsic contribution")):
            axis.set(title=title, xlabel="Training update")
            axis.grid(alpha=.2)
            axis.legend(fontsize=6)
        axes[0, 0].set_ylim(0, 1.05)
        axes[0, 1].set_ylim(0, 1.05)
        axes[1, 0].set(ylim=(0, depth + .1), yticks=range(depth + 1))
        fig.suptitle(f"Observable behavior: depth {depth} / {novelty} / {schedule} / {cohort}")
        fig.tight_layout()
        suffix = "" if cohort == "primary" else "_" + cohort
        fig.savefig(out / f"behavior_depth_{depth}_{novelty}_{schedule}{suffix}.png", dpi=150)
        plt.close(fig)
