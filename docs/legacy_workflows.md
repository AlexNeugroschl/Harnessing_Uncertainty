# Archived workflow guide

This preserves the previous project README for historical commands and protocols.
Descriptions such as "current" or "prepared" reflect that earlier document.
Use the [main research README](../README.md) for the active study and current results.
Commands below assume the repository root as the working directory.

# Harnessing Uncertainty

Research on uncertainty-conditioned curiosity for long-horizon tasks. The current
experiment compares curiosity variants on stationary ALFWorld from a verified
supervised starting policy. Earlier non-stationary experiments use a controlled
text crafting suite backed by the pinned NovelGridWorldsV2 engine. Tasks require
multi-stage plans; tool, recipe, resource, or reward rules can change during
training. These are custom experiments, not published NovelGym benchmark scores.

The controlled rule-change experiment compares zero curiosity, constant curiosity, a temporary
boost triggered by observed failures, and a matched total-coefficient control.
It includes stationary controls, paired training seeds, baseline competence
checks, and held-out evaluations. Earlier oracle and high-constant diagnostics
remain available through the historical runners.

## Run the prepared experiment

The literature-informed revision is a separate **novelty allocation study**:

```powershell
python run_allocation_study.py
python run_allocation_study.py --study long
```

Let any running original pilot finish first. The revision compares eight methods
over eight paired seeds, adds CovGPO and inverse-weighting controls, and makes
action-weighted versus uniform novelty the primary comparison. Both commands
resume across twelve-hour sessions; the larger fixed workload can need several
nights beyond 48 hours. See [the revised protocol and prior-art boundaries](../docs/novelty_allocation_study.md).
It tests a candidate empirical contribution; algorithmic novelty and publication
are not established.

The original **action-uncertainty pilot and confirmation study** remain available:

```powershell
python run_action_study.py
python run_action_study.py --study long
```

Run the pilot first. The longer study compares six methods across eight paired
seeds, with forty rounds per condition, a frozen supervised reference and 96
confirmation games. Both commands default to twelve-hour sessions and resume
committed rounds and evaluation batches when rerun. The larger fixed workload
can need more than 48 hours; it can be accumulated over multiple nights.
See [the study protocol and resume commands](../docs/action_uncertainty_study.md).

The completed **warm-started ALFWorld curiosity comparison** remains available:

```powershell
python run_warmstarted_curiosity.py --report-only
```

It compares four methods across three paired seeds from the verified saved
adapter, with fresh Adam state. Native GPU preparation selects between two
memory-qualified microbatch configurations and freezes a balanced workload
under a cumulative twelve-hour cap. See [the paired study protocol](../docs/warmstarted_curiosity.md).

The completed **baseline demonstration warm-start diagnostic** remains available:

```powershell
python run_alfworld_warmstart.py --report-only
```

It verifies native expert walkthroughs on 48 training games, applies two fixed
supervised epochs with curiosity disabled, and compares 24 development tasks
before and after using two matched sampling streams. A small training probe and
teacher-forced loss help distinguish imitation from task generalization.
Completed zero-success results are reported as negative research outcomes.
The GPU phase has a cumulative four-hour safety cap and can resume with the same
command. See [the warm-start protocol](../docs/alfworld_warmstart.md).

The larger confidence-curiosity runner remains available separately.
The December 8 baseline pilot did not qualify (1/64 training successes and 0/6
development successes). Its timings forecast about 28.5 hours for the original
four-method, three-seed minimum workload, including timing margins. That design
needs revision before another overnight run. Inspect the saved evidence with
`python run_confidence_study.py --report-only`; this uses no GPU training.

That runner waits for its prerequisite mechanism check, measures the native ALFWorld
workload, and freezes a common training budget for four methods and three seeds.
It saves complete optimizer/RNG checkpoints and resumes with the same command.
The cumulative twelve-hour cap includes preparation; prerequisite waiting is
outside that clock. See [the study protocol](../docs/confidence_study.md) for the
comparison, qualification gates, reporting and timing limitations.

The previous **v6 shared-checkpoint study** remains available:

```powershell
python run_novelgym_fork.py --prepare-only
python run_novelgym_fork.py --estimate-only
python run_novelgym_fork.py
```

The local prepared plan has 21 branches, three fixed seeds and eight post-change
rounds per branch. Its conservative forecast is 11.4 hours, with a 12.5-hour hard
cap to retain timing headroom. It has passed full-state replay, development shock
qualification and maximum-context/token-budget memory checks. The final code
suite passed 651 tests; its CUDA-specific check was also verified separately.
The completed study is stored in that directory. Its timing measurements were
collected on battery power; the AC run completed faster than the forecast.

## Duration and sampling-temperature diagnostic

```powershell
python run_adaptation_diagnostic.py
python run_adaptation_diagnostic.py --report-only
python -m benchmarks.nonstationary.adaptation_analysis
```

The follow-up restores the same baseline-only full states for seeds 10, 11 and
12 and trains the no-curiosity control for 32 post-change rounds. All training
settings match the completed study. The first eight rounds must reproduce its
trajectories, losses, final weights and Adam state exactly. Training remains at
temperature 1.0, as required by the current on-policy scorer.

At rounds 0, 8, 16, 24 and 32, identical weights are evaluated on fixed train and
development panels at temperatures 0.4 and 1.0, with two sampling streams. Final
test tasks are excluded. Evaluation restores the full training/RNG state between
cells. Full states are committed every two rounds; probe checkpoints and the
latest commit are retained to bound storage and allow resumption. Windows launch
requires AC power; `--plan-only` works on battery. Results are written under
`runs/nonstationary/adaptation_diagnostic/`. The six-hour limit is a safety cap.

This diagnostic separates training duration, sampling temperature and layout
generalization. It does not establish a curiosity benefit. Paired effects are
reported only for the complete fixed seed cohort.

The subsequent [confidence-curiosity plan](../benchmarks/configs/studies/confidence_curiosity.json)
uses stationary ALFWorld as the primary mechanism test and tool-rule changes as
a separate robustness test. `empg_cur_uncertain` adds current-step entropy-gated
novelty while retaining EMPG's positive future-clarity bonus; `empg_cur_constant`
provides the constant-coefficient comparison. Counterfactual matched-budget and
shuffled-bonus controls are also integrated and unit-tested. These controls
preserve each trajectory's raw curiosity budget on the same rollout. Entropy is
a relative uncertainty proxy, not a calibrated probability of making an error.

```powershell
python run_research_followup.py
```

The coordinator waits for all three diagnostic seeds, verifies their saved
artifacts, generates the duration/temperature analysis, then runs a five-arm GPU
mechanism check on stationary ALFWorld. Each arm starts with identical weights
and the same first rollout batch and takes two optimizer steps. This checks
bonus allocation, reproducibility and GPU execution; it cannot establish a
learning benefit. The learning budget for a multi-seed comparison remains to be
selected using development data. The mechanism check can also be launched with
`python run_confidence_smoke.py` after the diagnostic has finished.

## Shared-checkpoint study protocol

Preparation runs fresh-engine replay checks, trains one common old-rule prefix
per seed, verifies competence and an actual rule-change shock, and replays a
complete restored PPO update. Maximum-context memory checks and native timings
must pass before the fixed overnight plan is written. Preparation runs separately
from the twelve-hour experiment clock. It does not evaluate final tasks.

The shared baseline warmup is checked after 2, 4, 6, and 8 rounds and stops only
when old-rule success and return both meet their predeclared floors. It uses
zero curiosity and no changed-rule training. Failure at the cap stops preparation;
the threshold and seed cohort are preserved. The actual prefix length is frozen
for each seed and its detector uses that complete baseline history.

The study uses three fixed primary seeds (10, 11, 12). For each seed, all branches
start with identical weights, Adam moments, data/RNG streams, and observed failure
history. Changed-rule branches compare zero curiosity, constant 0.02 curiosity,
a single detected 0.04 boost for two updates, and a constant coefficient matched
to the detector's actual summed coefficient exposure. Matching coefficients does
not match realized intrinsic rewards, which depend on each policy's trajectories.
No-change branches retain the old rules and compare zero, constant, and detected
curiosity. These 21 branches replace the oracle diagnostic with a third fixed
seed and a dose control. There are no score-dependent reserve replications.

Each post-fork round uses eight training episodes (two groups of four) and exactly
two AdamW steps. The common baseline warmup uses sixteen episodes and four steps.
The smaller round reduces actual scoring/backward work; changing the mini-batch
count alone would still process the same data in one epoch. Sampling
streams follow episode identity and turn, with deterministic inference kernels
and deterministic training operations. Every worker must reproduce its seed's
baseline panel before learning. The detector can issue one complete boost window;
late or repeated triggers cannot silently increase exposure. The dose control
is assigned using only its donor's completed training coefficient trace.

All branches share the fixed 0.665 return target (canonical optimal return 0.67).
Recovery requires two consecutive observed crossings; a missing crossing is
right-censored. Reports include common-target shortfall, early failures/returns,
final return/success, retention, detector behavior, and paired seed/task effects.
The primary contrast is detected versus dose-matched curiosity on the
common-target shortfall area; lower is better. Detected versus constant/zero
curiosity and final return are secondary contrasts. Success, retention, and
stationary false alarms help interpret those effects. All contrasts are reported,
including failed or inconclusive results.
Old-rule competence must also satisfy a return floor before branching. The
experiment measures the effect of curiosity **after** the fork, rather than the
effect of different pre-change training histories.

Suite v6 uses fresh train layouts from 300,000, development layouts from
2,600,000, and final layouts from 6,000,000. Repeated development evaluations use
eight tasks and two independent sampling streams. Final evaluations use 32 tasks
and two streams; repeats are averaged within tasks, never counted as extra
training seeds. Eight or more post-fork rounds are required, with the largest
common budget fitted from actual GPU measurements. Preparation fails if the
complete fixed cohort does not fit. Three seeds still give exploratory evidence.

Files live in `runs/nonstationary/fork_12h/`: `experiment.json` records the
definition, `prefixes/` stores content-verified full training states, `plan.json`
freezes the workload and preparation evidence, `branches/` holds results, and
`results/` contains comparisons and curves. Completed branches resume only when
all artifact hashes match; an interrupted branch restarts from its common fork.
Use a fresh `--root` when changing the protocol. `--report-only` rebuilds reports.
Qualified baseline-only checkpoints can be reused with `--prefix-source PATH`.
This requires the identical baseline configuration and initializer and preserves
the original producer definition and full state provenance. Both development
panels are replayed before import. A source snapshot that reconstructs the
qualified producer's code can also reuse qualification when all numerical code,
numerical protocol parameters, configuration and runtime match; the wall-clock
allowance may differ. Planner changes alone do
not invalidate numerical evidence. Every real branch still replays its baseline
before learning. Changed
rule training and final outcomes are never imported into a starting checkpoint.
Baseline inference replay evidence can be reused when the baseline configuration
and core execution hash match, with its original producer recorded. Full training
replay, diverse-row timing, and memory evidence can be reused only with the
stricter numerical source verification above; fresh GPU profiling must confirm
the same hardware, library versions, and execution configuration.
Probe and final evaluation batch shapes are timed directly on development tasks.
The planner uses whole-panel timings, including both sampling streams and
inference session overhead, rather than scaling small-batch episode rates.
`--reuse-profile PATH` can reuse measured evaluation-shape timings when adjusting
the wall-clock allowance; it checks the current GPU, libraries, model and execution
configuration and records the original producer and content hash.

The completed v5 experiment remains available through
`python run_novelgym_shift.py --report-only`. See its
[v5 tool-swap protocol](../docs/shift_protocol.md). The original commands were:

```powershell
python run_novelgym_shift.py --prepare-only
python run_novelgym_shift.py --estimate-only
python run_novelgym_shift.py
```

This includes zero curiosity, constant curiosity, an oracle-timed boost, and a
failure-detected boost. Harvesting requires the axe before the switch and the
pickaxe afterward. Every action costs 0.01 reward, so extra recovery actions
remain measurable when all agents eventually finish. It measures early failures
and return recovery, and stops before
changed-rule learning if a development probe shows no meaningful shock.
The fresh root is `runs/nonstationary/shift_12h/`; preparation checks learnability
and calibrates the workload on your GPU before freezing a 12-hour plan.

The completed [v4 recovery study](../docs/recovery_protocol.md) remains available
through `run_novelgym_recovery.py`. Its final success was 100% for all tested
methods; every method had curiosity, and the old and new rules admitted a shared
axe-equipped solution. It did not establish whether curiosity was necessary.

## Historical v3 commands

Inspect or regenerate the completed v3 experiment from PowerShell:

```powershell
python run_novelgym_12h.py --estimate-only
python run_novelgym_12h.py --report-only
```

The v3 run completed in 11 hours 43 minutes with no changed-rule successes.
The first command inspects that frozen plan and the second rebuilds its reports.
Windows forwards to the existing Ubuntu-24.04 WSL GPU environment. Keep the
machine awake and plugged in while it runs.

Outputs live in `runs/nonstationary/12h/`: `plan.json` freezes the protocol,
`system_run.json` records progress, `matrix/` holds adapters and metrics, and
`results/` contains comparisons, paired intervals, and learning curves.

See [the 12-hour workflow](../docs/nonstationary_12h.md) for preparation on another
machine, exact controls, budget fitting, optional replications, and interruption
behavior. [Validation](../docs/nonstationary_validation.md) records real GPU checks
and their limits. A short integration run establishes functionality; the long run
is needed to measure whether curiosity boosts help.

## Setup and custom experiments

Inside the existing WSL environment:

```bash
source ~/venvs/empg-vllm/bin/activate
python -m pip install -r requirements-novelgym.txt
pytest tests -q
```

For a new installation, use `scripts/setup_wsl.sh` with `EMPG_VLLM=1` and
`EMPG_VENV=~/venvs/empg-vllm`, then install the native dependency above.

```powershell
python run_novelgym.py --estimate-only
python run_novelgym_warmup.py
python run_novelgym_calibrate.py --initial-adapter runs/novelgym_warmup/adapter --tune
```

[The research protocol](../docs/nonstationary_research.md) describes longer
dependency chains, recurring changes, dose sweeps, reward shifts, and the optional
official AdaExploreBench evaluation through `run_adaexplore.py`.

## Code organization

```text
run_novelgym_12h.py          prepare, validate, freeze, and execute the bounded study
run_novelgym_recovery.py     v4 development-gated study with more adaptation rounds
run_novelgym_shift.py        v5 tool swap, zero curiosity, and early recovery measures
run_novelgym_pilot.py        short-task learning gate with paired development probes
run_novelgym_diagnose.py     exact action-catalog and shared-rollout novelty diagnostics
run_novelgym.py              configurable non-stationary experiment matrix
run_novelgym_warmup.py       shared baseline-only skill initialization
run_novelgym_calibrate.py    native timing, competence, and memory checks
run_adaexplore.py            complementary official static/dynamic evaluation
benchmarks/nonstationary/
  overnight.py              whole-run deadline and optional seed replications
  matrix.py                 treatments, configuration, execution, and exact reuse
  budget.py calibration.py  measured workload fitting and GPU selection
  warmup.py                 recovery demonstrations and held-out competence gates
  reporting.py              paired comparisons and adaptation curves
  adaexplore.py             upstream runtime and batched local inference
benchmarks/configs/tiers/   native screen, longer suite, and 12-hour presets
empg/                       shared policy, rollout, curiosity, advantages, and PPO
empg/envs/novelgym_env.py    real native crafting transitions and text interface
tests/                      CPU invariants, native environments, and integration checks
docs/                       protocol, validation, and historical research notes
```

GPU execution uses batched vLLM generation, prefix caching, sleeping inference
workers during LoRA updates, bf16, bounded microbatches, and exact response-only
vocabulary scoring. Repeated identical responses share computation with their
original multiplicity, advantage, and optimizer boundaries preserved. Calibration
rejects settings that fail memory stress checks.

The [original ALFWorld replication guide](../docs/replication_guide.md),
[paper fidelity review](../docs/paper_fidelity_review.md), and historical code and
artifacts remain available. `run_benchmarks.py` retains the replication workflow;
the `run_novelgym*` commands are the main research entry points.
