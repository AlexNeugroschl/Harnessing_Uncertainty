# Twelve-hour confidence-curiosity learning study

The December 8 preparation run failed its development-success qualification:
1/64 training successes, 0/6 development successes both before and after eight
rounds. Memory and complete-state replay passed. The conservative minimum-cost
forecast was 28.48 hours (29.98-hour cap with reserve), so this original design
also exceeds the intended twelve-hour budget. These are measured preparation
results, not a completed comparison. Baseline learnability and study scope must
be revised explicitly before another full run; increasing time alone does not
resolve the failed qualification.

`python run_confidence_study.py --report-only` now verifies and summarizes this
failed preparation without loading a model or running further training. Raw
profiles, logs and checkpoints are preserved. Rerunning a known failed pilot
returns its detailed qualification result immediately instead of repeating GPU
work. Changed code or study design requires a fresh root.

Run from the repository directory, connected to AC power:

```powershell
python run_confidence_study.py
```

Windows uses the existing Ubuntu GPU environment. The runner waits up to four
hours for the already queued diagnostic/mechanism workflow, verifies that all
mechanism arms exercised curiosity on identical data, and checks that no other
GPU compute job is active. Waiting is outside the study clock. Run one copy.
`--no-wait` returns immediately when the prerequisite is unfinished.
GPU availability also has a two-minute release grace period to accommodate
delayed CUDA cleanup. It never ignores an occupied process or kills another job.

The default root is `runs/confidence_curiosity/overnight/`. This is a stationary
ALFWorld experiment, separate from the earlier NovelGym rule-change studies.

## Design

The four arms are EMPG alone, EMPG with constant curiosity, EMPG with
uncertainty-gated curiosity, and EMPG with matched-budget curiosity. Each runs
seeds 10, 11 and 12. Within a seed, initial trainable weights, Adam state,
random streams, task order and first rollout must match. Training policies
can subsequently diverge. No arm, seed or task is replaced based on its score.

Every training round has two games with four sibling rollouts each, a 50-action
horizon and two AdamW steps. The policy is Qwen2.5-1.5B-Instruct with rank-16
LoRA and the existing optimized analytic entropy/scoring path, token-budgeted
microbatches, gradient checkpointing, bfloat16 and batched vLLM generation.
Four lightweight environment subprocesses run the native ALFWorld engine.
Sampling uses temperature 1 and top-p 1, matching the training scorer.

EMPG retains its gradient scaling and positive future-clarity bonus. Added
curiosity has coefficient 0.02 and uses episodic first visits to states parsed
from public actions/feedback. The uncertainty variant multiplies this novelty
by the current step's batch-normalized policy entropy. Entropy is a relative
proxy, not a calibrated error probability. The matched control redistributes
the uncertainty variant's raw bonus total uniformly over each trajectory's
novel steps. This equality is counterfactual on the same data; separately
trained policies need not collect equal realized bonuses. Both bonuses enter
the advantage before EMPG's final centering.

The fixed, stratified task panels contain 96 training games, 12 development
games and 18 unseen confirmation games, covering all six task types. A separate
six-game development panel is reserved for preparation. No confirmation score
is collected until each branch's final checkpoint. These small panels and three
seeds make this an exploratory learning experiment, not a benchmark replication
or a definitive test of general effectiveness.

## Preparation and the twelve-hour budget

A separate seed, 101, runs an eight-round baseline pilot. Preparation checks
maximum-context scoring/backward memory, exact rollout/update replay, complete
optimizer/RNG restoration, and evaluation that leaves training state unchanged.
The pilot requires at least one successful training episode, at least one
successful final development episode, and development success below 95% both
initially and finally. This checks usable task feedback and headroom; a pilot
that meets it has not necessarily established convergence or learning gains.

Observed maximum round and evaluation costs receive a 20% timing margin. The
allocator includes both process starts for every branch, checkpoint cost,
all planned evaluations, preparation already spent, and a 5% completion reserve.
It selects the largest common even training budget from 8 to 64 rounds. That
budget is frozen before any main-arm training. If eight rounds cannot fit, or
the pilot fails, the runner saves its evidence and stops instead of silently
shrinking the cohort. A timing forecast cannot guarantee a twelve-hour finish:
longer responses, slower hardware or policy changes can increase runtime.

The cumulative hard cap is twelve hours, including preparation. A five-second
heartbeat preserves time already spent across interruptions and resumes;
an abrupt power loss can leave at most the last heartbeat interval uncharged.
No extra training is added to fill an early finish, and main-study results
cannot change the selected budget. Completing an experiment early is valid.

## Learning curves and comparisons

Every seed has a shared initial development evaluation. Each arm is evaluated
at halfway and at the final round on the same development panel at temperature
1. Final unseen evaluations use both temperatures 1 and 0.4. Sampling streams
are fixed across methods. The complete training state is restored after every
evaluation, including when an observer fails.

The primary comparison is uncertainty-gated minus matched-budget curiosity in
development success AUC. AUC is the trapezoidal mean over the three fixed
checkpoints, not a dense measurement of sample efficiency. Secondary results
include uncertainty-gated versus EMPG, constant curiosity versus EMPG, and
final unseen success at both temperatures. Reports show every paired seed
difference and its mean; episodes are not treated as independent training seeds.
Incomplete seed cohorts are excluded from each contrast.

All branches reach the midpoint before the final pass. Arm order rotates
across seeds. Model, code, dataset, package versions and runtime fingerprints
are checked. Saved evidence has content hashes. Full checkpoints contain LoRA
weights, Adam state and Python/NumPy/PyTorch/CUDA/task/update RNGs. The initial
checkpoint and two latest commits are retained per branch; evaluation adapters
remain available. Reserve approximately 15 GB of free space.

## Commands and artifacts

```powershell
# CPU-only design validation; no GPU measurements or training budget yet.
python run_confidence_study.py --plan-only

# Native preparation only; time spent counts toward the same study cap.
python run_confidence_study.py --prepare-only

# Run or resume the frozen study.
python run_confidence_study.py

# Regenerate reports from saved evidence.
python run_confidence_study.py --report-only
```

The root contains `definition.json` (predeclared design), `experiment.json`
(frozen measured workload), `budget.json`, `system_run.json`, `preparation/`,
`baselines/`, `branches/` and `logs/`. Results are `results/summary.json`,
`results/report.md` and `results/learning_curves.png`.
When preparation does not qualify, `results/preparation_report.md` and
`results/preparation_summary.json` explain the gate and minimum workload cost.
Qualification rejection returns exit code 3 and is recorded separately from
infrastructure failure. Worker failures include the underlying error and log
path, rather than only the subprocess exit code.

Resuming preserves the original cap. To explicitly allow two additional hours
after exhausting it, use `--extra-hours 2`; this does not add training rounds.
Use a fresh `--root` for a changed method, dataset, code, or design budget
(`--hours`). Preserve the completed run when planning another experiment.
