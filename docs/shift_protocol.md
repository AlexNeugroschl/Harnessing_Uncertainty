# V5: tool changes with action costs

The primary question is whether boosting curiosity after a rule change improves
adaptation. Final completion alone cannot answer it when every method succeeds.
The new study measures extrinsic return, mistakes, and recovery speed, and
includes an actual zero-curiosity control.

## Task and objective

These custom text tasks use the pinned NovelGridWorldsV2 engine and dependent
crafting recipes. Both tools are available throughout. Harvesting initially
requires the axe and later requires the pickaxe. Only one tool can be selected.
An unchanged old strategy fails under the new rule; an agent can recover by
trying the other tool.

Every action costs 0.01 reward in BOTH regimes, including failed actions and
unnecessary successful actions. Completing the goal pays 1. Thus an episode's
extrinsic return is exactly:

    return = 1[goal achieved] - 0.01 * number_of_actions

This is a declared benchmark objective, not a published NovelGym score. Native
macro actions count as one turn for every method. A canonical depth-eight
solution takes 33 actions and returns 0.67. Two additional recovery actions
reduce that to 0.65, even when both episodes succeed. The agent is told the
action cost. The rule identity is hidden, and observations/action sets at reset
are identical across regimes.

Training uses the existing environment-reward path with scale 10 and unchanged
GRPO normalization. Curiosity stays separate from logged extrinsic return.
The existing local formatting penalty remains identical across methods. Training
normalizes repeated episode outcomes over response rows; its legacy reward
diagnostic is a response-row mean. Episode return is reported separately and is
the metric used for qualification and comparisons.
There are no forced exploratory RL actions, new-rule demonstrations, or
sampling/scoring temperature mismatches.

## Controls and workload

| Method | Intrinsic coefficient |
|---|---|
| none | 0 throughout |
| constant | 0.05 throughout |
| oracle_x3 | 0.15 during the known post-switch window, otherwise 0.05 |
| detected_x3 | 0.15 after an observed failure increase, otherwise 0.05 |

All methods share initialization, optimizer, entropy regularization, sampling
distribution, task panels, action caps, and probe schedules. Zero curiosity
removes the intrinsic novelty bonus; stochastic sampling and the common entropy
regularizer remain.

The fixed primary study uses two training seeds, switch and stationary-new-rule
schedules, two baseline updates before switching, and at least eight updates total.
Its 16 condition rows require 14 distinct policies: a stationary oracle without
a change is exactly constant curiosity and reuses that artifact. Calibration
chooses the largest common integer update budget fitting the 12-hour ceiling.
The two baseline rounds match the passing development pilot; the shared
initializer is already competent, and each arm must still pass its own boundary
check. Keeping fewer baseline rounds leaves more time for adaptation while
retaining every method, training seed, and stationary control. It fails
explicitly if the minimum study cannot fit.

If actual runs finish faster than forecast, predeclared switched-only reserve
blocks add all four methods on a new training seed. Admission uses time, never
scores, with 25% headroom based on completed-run costs. Up to 32 seeds starting
at 2 are predeclared. Reserve results stay in a separate cohort and do not enter
primary intervals. Use --no-reserve to disable reserves. Preparation is separate
from the ceiling when using --prepare-only; a single direct execution includes
preparation in its deadline.

High constant and coefficient-matched controls remain available in the matrix
runner. This four-method study alone does not isolate timing from total dose.

## Curiosity and detection

The primary key uses visible inventory quantities and selected tool. Episodic
first visits include the reset state as visited. The step bonus is
b_t = eta * multiplier * 1[first visit to next state], and the advantage is
A_GRPO + b_t - mean(b), with the existing response-row centering convention.
Hidden rules, phase labels, RNG, and coordinates do not enter this key.

The observed detector uses the fraction of completed training episodes with at
least one failed operation. It compares this with its PRIOR EMA (alpha 0.2),
requires an increase of at least 0.15 after two warmup batches, and boosts only
subsequent updates. Stable rearming is retained. Both boost windows last
max(2, updates // 4) updates. The oracle starts at the actual change; the
detected method cannot retrospectively boost the triggering batch.

## Qualification and recovery

Shared initialization uses only baseline demonstrations and baseline failure
recovery. Command-affordance detours can be taught under the initial rules;
they do not demonstrate a changed-rule solution. Every arm receives the same
checkpoint, verified by its content hash.

Before a long study, a two-seed development pilot must demonstrate:

- At least 75% old-rule competence before switching and retention afterward.
- A pre-switch counterfactual return drop of at least 0.015 under changed rules.
- At least 0.01 improvement in changed-rule return after learning, with final
  changed-rule success at least 50% and actual changed-rule training wins.

Counterfactual panels use the same policy, tasks, and evaluation sampling
protocol under both rules, before changed-rule training. Every switched long-run
arm repeats the suitability check at its actual boundary. Failure saves
shift_gate.json and stops before any changed-rule gradient update. Evidence for
another suite, action cost, or recovery metric cannot unlock the long run.

For the cost study, recovery means first observed return within 0.005 of the
pre-switch old-rule return. A policy can have 100% success and still need
efficiency recovery. Already efficient policies receive recovery zero and are
excluded from adaptation interpretation. Goal-only studies retain their
success-based recovery definition.

Probes include initialization, the immediate pre-switch point, each of the
first four changed-rule updates, the eighth changed-rule update when available, periodic points,
and the final update. Stationary controls use the same checkpoints.

Reports include final success AND return, paired seed/task return intervals,
episode-weighted return/success and failures per episode in the first four
post-boundary updates, action counts, first-harvest latency with censoring
information, and first-observed recovery intervals. Shortfall is a trapezoidal
area over update intervals, not an unweighted probe sum or oracle regret.
Few seeds give uncertain intervals; degenerate intervals do not prove
equivalence. Raw probes and bounded behavior traces remain available.

## Optional compound stress test

The novelgym_shift presets retain a harder tool/material swap: the plank recipe
also changes from ordinary logs to birch logs. Its progress_focus key adds the
visible resource type ahead, crediting resource approaches without rewarding
new coordinates. Baseline-only resource detours, surplus inventory states, and
failed-ingredient recovery provide command coverage without crafting planks
from birch. A 20% optional target is sampled at eligible stages; repeated
collection of already-held birch is excluded. Resource-decision diagnostics
require at least 2% conditional catalog probability for a birch approach.
These are command-coverage diagnostics, not unrestricted action probabilities.
Compound goal-based screens require a 25-point success drop and 12.5-point
success gain. Early development screens exposed a learning floor here, so this
variant is not the default primary study.

## Isolation and local execution

Suite v5 reserves train layouts from 200,000, development layouts from 1,600,000,
and final confirmation layouts from 5,000,000. Final tasks are excluded from
warmup, pilot selection, tuning, calibration, and switch qualification. Completed
v3/v4 studies and their wrappers remain available.

The established 8 GiB path remains: bf16 LoRA, 16-way batched vLLM generation,
engine sleep during updates, full transformer checkpointing, exact response
deduplication with multiplicity-preserving gradients, analytic response-only
scoring, and bounded token microbatches. Cost-study tuning uses complete episodes
to compare exact-advantage deduplication with aggregation by advantage sign.
Within a sign, the clipped/dual-clipped PPO surrogate is linear in advantage;
using its mean and preserving multiplicity leaves the mathematical loss and
gradient unchanged. Opposite signs and optimizer minibatches remain separate,
and KL/entropy keep their original token weights. Loss/gradient tests include
zero advantages, both clipping branches, and multiple optimizer steps.
Tuning adopts a candidate only with at least 10% measured median speedup,
numerical agreement against reference variability, and context/token memory
stress. Complete cached snapshots are
loaded directly by HF, PEFT, and vLLM; missing/partial caches retain the normal
download path. Calibration records the resolved snapshot.

    python run_novelgym_shift.py --prepare-only
    python run_novelgym_shift.py --estimate-only
    python run_novelgym_shift.py

The development evidence and calibration must pass before a long plan is frozen.
Implementation tests do not establish that curiosity boosts help.

On the local RTX 5060 Laptop GPU, the prepared plan fits nine updates per run:
two baseline and seven changed-rule updates, fourteen distinct primary runs,
and two training seeds. Its conservative forecast is 10h 43m. Predeclared
reserve blocks can use remaining time within the twelve-hour deadline. See
[validation details](shift_validation.md) for the measured GPU checks and pilot.
