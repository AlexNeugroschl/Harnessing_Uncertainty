# Warm-started ALFWorld curiosity comparison

```powershell
python run_warmstarted_curiosity.py
```

Run on AC power from the project directory. Windows uses the existing WSL
`empg-vllm` environment. The output root is
`runs/confidence_curiosity/warmstarted_12h/`. Preparation is resumable and runs
only once; completed evidence is verified before reuse. The cumulative cap is
twelve hours, including native preparation. A runtime forecast is not a promise
that every run will finish at exactly twelve hours.
Preparation prints its worker log path. Native scoring and backward-pass checks
can take several minutes between log messages; the cumulative budget heartbeat
continues in `budget.json`.

## Question and methods

Does adding state curiosity improve EMPG learning from a capable starting
policy, and does assigning that curiosity to relatively uncertain decisions
help beyond a comparable raw bonus budget?

| Arm | Added state curiosity |
|---|---|
| EMPG | None |
| Constant curiosity | 0.02 times first-visit novelty |
| Uncertainty-gated curiosity | 0.02 times current-step normalized entropy times novelty |
| Matched-budget curiosity | The uncertainty variant's counterfactual total, spread over each trajectory's novel steps |

All four retain EMPG gradient scaling and its positive future-clarity bonus.
Entropy is a relative proxy, not calibrated error probability. Matching raw
budgets is defined on identical observed trajectories. Independently trained
policies may visit different states and collect different realized totals.
The matched control is not assigned another method's future outcomes.

Seeds 10, 11 and 12 all load the exact saved adapter from
`runs/alfworld_warmstart/baseline/adapter/`. Its completed before/after evidence,
model hashes and LoRA tensor fingerprints are verified. **SFT optimizer moments
are not reused.** Each seed starts with fresh Adam state and its own task and
sampling streams. Within a seed all methods must have identical initial full
states and first rollout data. The actual loaded trainable tensors must match
the saved supervised checkpoint, preventing a silently ignored adapter.
The frozen KL reference is the same warm-started policy. Its LoRA tensors are
held on CPU and temporarily copied into the existing model for no-gradient
reference scoring, then the current tensors are restored even on an exception.
No second full model occupies GPU memory. Checkpoints reconstruct this fixed
reference from the verified source adapter when resuming.

This conditions the study on one shared supervised initialization. Three RL
seeds are independent training replications conditional on that initialization;
they do not measure variation across independently trained SFT adapters.

## Tasks, learning and evaluation

The predeclared main training pool has 96 games, excluding the 48 supervised
demonstration games and six separate native calibration games. Every training
round samples one game with four sibling rollouts, a 50-action
horizon and exactly two AdamW steps. Learning rate is 0.000003; sampling uses
temperature 1 and top-p 1 to match the scorer. Curiosity changes the advantage,
while extrinsic task success remains the evaluation objective.
One game per round keeps all four methods and all three seeds within the measured
overnight budget; four sibling outcomes still form each task's comparison group.
This is a short learning study, so a null result can also reflect insufficient
training rather than establish that curiosity never helps.

A new twelve-game development panel excludes the previous warm-start screening
panel and twelve independent development calibration games. The final unseen
panel has eighteen games. Selection is stratified by task type and fixed before
method outcomes are observed. Unseen tasks are never evaluated during
preparation or checkpoint selection.

Each seed has a shared initial development evaluation. Methods are evaluated
on that same panel at halfway and at the final round, at temperature 1. Final
unseen evaluation uses both temperatures 1 and 0.4. Training/RNG state is fully
restored after observer evaluation. Arm order rotates across seeds, and every
branch reaches the midpoint before the final pass.

The primary comparison is uncertainty-gated minus matched-budget curiosity in
development success AUC, estimated by the trapezoidal mean at the three fixed
checkpoints. Secondary contrasts include gated versus EMPG, constant versus
EMPG, gated versus constant, and final unseen success. Reports show every
paired seed difference and its mean. Only complete three-seed cohorts enter a
contrast; individual episodes are not independent training replications.

## GPU optimization and preparation

The numerical path uses Qwen2.5-1.5B-Instruct, rank-16 LoRA, bfloat16, gradient
checkpointing, exact bounded-memory analytic entropy/scoring, and token-budgeted
gradient accumulation. vLLM batches inference with at most sixteen sequences and
a 2,560-token model context, releasing GPU allocations before training.
Responses retain the 512-token ceiling; no prompt or demonstration is silently
truncated. Four subprocesses run native environments. Serving defaults to one
Torch/OMP/MKL thread to avoid spin-wait contention.

Preparation measures two choices on exactly the same native rollouts:

| Candidate | Scoring/update sequences | Padded-token ceiling per microbatch |
|---|---:|---:|
| Reference | 2 | 2,560 |
| Expanded | Up to 8 | 4,096 |

The token ceiling limits actual batch size; long inputs do not force eight
sequences into memory. Each must pass maximum-context, packed-response and
long-pair memory stress checks using
the actual scoring, entropy and backward path. These checks warm both kernels;
candidate order alternates across six fixed training games covering all
six task types. The expanded choice must pass numerical tolerance checks and
improve median native update time by at least 5%; otherwise the reference is
retained. A reference update must replay its exact weights, Adam and RNG state.
All curiosity bonus functions are also evaluated on the same real scored
calibration trajectories, verifying matched per-trajectory totals without
redundant optimizer updates. Native update timing uses the uncertainty-gated arm.

The local preparation completed on December 9, 2026, with exact reference-update
replay and all three reference memory checks passing. Reference training reserved
at most 4.77 GiB in those stress checks. Across six real update batches its median
was 71.63 seconds, versus 73.03 seconds for the expanded candidate, which also
failed numerical agreement. The frozen local plan therefore uses the reference,
ten rounds per method and seed, checkpoints 0/5/10, forty training episodes and
twenty optimizer steps per branch. Its forecast is 10.21 hours including 24.44
minutes of preparation, or about 9.80 hours remaining. These measurements describe
this prepared plan; fresh roots measure and allocate their own workload.

Final engineering validation passed 849 CPU tests and the separate CUDA BF16
entropy/gradient equivalence test. Two fresh GPU processes, with and without an
initial development observer, produced identical initial state, first rollout,
updated weights, Adam moments and RNG fingerprints. Saved probe fingerprints
and `validation/system_checks.json` record this check separately from method
outcomes. The main comparison had not begun when this validation was recorded.

The allocator scales measured costs to the full fifty-action horizons, includes
snapshot cost, both process starts per branch, all planned evaluations, and the
small two-task final-evaluation tail. It applies a 25% timing margin and 5%
completion reserve. A common even budget from eight to sixty-four rounds is
frozen before main-arm training. Methods or seeds are never silently dropped to
fit time. Longer future responses can still increase runtime; the cumulative
deadline stops the process tree and leaves incomplete results clearly labeled.

## Resume, reporting and provenance

Full checkpoints after each round contain trainable weights, Adam moments and
Python/NumPy/PyTorch/CUDA/task/update RNG state. The initial and two most recent
commits per branch are retained. Native calibration, source model, datasets,
configuration and runtime have content fingerprints. Reserve at least 15 GiB
of free space. Rerunning the same command resumes without resetting spent time.
Windows Update can still reboot the machine; idle-sleep prevention does not
replace checkpointing.

```powershell
# CPU-only design/provenance check.
python run_warmstarted_curiosity.py --plan-only

# Measure hardware, verify update replay and freeze the common workload.
python run_warmstarted_curiosity.py --prepare-only

# Run or resume the prepared comparison.
python run_warmstarted_curiosity.py

# Regenerate reports from saved evidence.
python run_warmstarted_curiosity.py --report-only
```

Preparation time counts toward the same study cap. `--extra-hours 2` explicitly
allows two more resume hours without changing the frozen training rounds.
Changed code, source adapter or design budget requires a fresh `--root`.

Inspect `system_run.json`, `budget.json`, `preparation/profile.json`,
`baselines/`, `branches/`, `logs/` and `results/report.md`. The profile records
both hardware candidates, memory peaks, native rates and common-rollout bonus
checks. Scientific outcomes can be positive or negative; neither is inferred
from preparation or source warm-start scores.
