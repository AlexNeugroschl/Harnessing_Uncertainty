# Novelty allocation study, version 2

The research question is: **does disagreement about the next executable command
help decide where to allocate an episodic novelty bonus?** This is an empirical
mechanism study. Uncertainty-driven curiosity, parsed-action entropy, and
reward-mass-conserving allocation all have precedents. No exact match for the
whole combination was found in the checked literature; this does not establish
algorithmic novelty or guarantee a publishable result.

## Run and resume

For continuous execution of the fixed full study, use:

```powershell
python run_continuous_study.py --study long
```

This controller runs until completion or a stop request, without a session or
cumulative time cap. Rerun the same command to resume after a stop or crash.
Ctrl+C requests a graceful stop; a background process can be stopped with:

```powershell
python run_continuous_study.py --study long --stop
python run_continuous_study.py --study long --status
```

Stops occur after the current round, calibration task or evaluation batch has
committed. Forced termination can require repeating the unfinished unit. The
same model, optimizer and RNG checkpoints are reused. Runtime control lives
outside the frozen scientific package; controller hashes and cumulative
accounting are recorded separately. This changes time limits and interruption
handling, not the method, workload, panels, seed cohort or inference.

The controller checks disk space before each new saved work unit and stops
cleanly below 4 GiB free. Startup still requires the existing 30 GiB reserve.
Report requests are serialized with progress reports so they can safely share
an output directory. A cancelled queued worker exits before loading the model.

The session and allowance settings below describe the original **bounded**
runner. Continuous execution ignores those legacy limits.

The original `run_action_study.py` pilot was still running when this revision
was made. Its files and scientific code are preserved. Finish that run before
starting GPU preparation for this separate design:

```powershell
# New pilot; defaults to a twelve-active-hour session.
python run_allocation_study.py

# After the new pilot completes, begin the larger confirmation.
python run_allocation_study.py --study long

# Repeat either command on later nights to resume committed work.
python run_allocation_study.py --study long --session-hours 12
python run_allocation_study.py --study long --status
python run_allocation_study.py --study long --report-only
```

Outputs go to `runs/novelty_allocation_v2/overnight/` and `.../long/`.
The new study requires its own version-2 pilot; the original pilot cannot be
silently substituted. Workloads and outputs from the two protocols are never
pooled as replications. The original study's source fingerprint remains valid.
The separate versioned package deliberately isolates scientific changes while
the original run is active; both use the existing shared policy and trainer.

The same transaction, crash recovery, paired RNG, exclusive lock, full-state
checkpoint and evaluation-barrier machinery described in
[the original protocol](action_uncertainty_study.md) is retained. Scientific
code, literature assessment, tasks and hyperparameters are frozen in the study
definition. Changes after GPU preparation require a fresh root. A CPU-only plan
can be refreshed before any GPU preparation:

```powershell
python run_allocation_study.py --plan-only
python run_allocation_study.py --study long --plan-only
```

## Workloads

| | Pilot | Confirmation |
|---|---:|---:|
| Conditions | Uniform, token, action, shuffled | GRPO, EMPG, CovGPO, uniform, token, action, shuffled, inverse |
| Paired training seeds | 50–52: three | 60–67: eight |
| Rounds per condition/seed | 16 | 40 |
| Executed episodes per round | 4 | 4 |
| AdamW steps per round | 2 | 2 |
| Total executed training episodes | 768 | 10,240 |
| Development checkpoints | 0/4/8/12/16 | 0/10/20/30/40 |
| Development games | 24 | 24 fresh games |
| Confirmation games | None | 96 |
| Default session limit | 12 hours | 12 hours |
| Total active-time allowance | 24 hours | 192 hours |

These are fixed scientific workloads, not promises of a twelve-hour or
forty-eight-hour completion. Preparation forecasts actual local costs. The
larger design has 64 trained policies and can take substantially more than
48 hours. Continue it across nights, and extend the saved total allowance if
needed. No method, seed or training depth is dropped to meet a clock target.

The transferred hardware-timing preview is about **13.6 active hours for the
pilot and 153.2 for confirmation**, before new preparation. Its pessimistic
full-horizon envelopes are 25.6 and 306.2 hours. These reuse version-1 timings
and are not confidence intervals or version-2 GPU qualification. Native
preparation recalibrates them. A twelve-hour pilot session can need a short
resumed session; seven twelve-hour nights may not finish confirmation.

```powershell
python run_allocation_study.py --study long --total-hours 240
```

Training and development exclude the supervised data and saved historical
panels. Pilot and confirmation development/training panels are disjoint; only
the six-game timing panel is reused. Confirmation remains behind a complete
training barrier and uses no novelty reward or diagnostic probes. These public
ALFWorld games have historical exposure from earlier project experiments;
they are not a pristine new dataset. The ongoing original pilot is exploratory
context, not additional independent confirmation. Its public task pools can
overlap this study's development data. This version's treatment, task schedules
and primary comparison are fixed before its confirmation results.

## Allocation and controls

As before, execute one temperature-one policy sample and collect four separate
diagnostic completions of exactly the same prompt. Parse their commands, merge
documented placement aliases and compute categorical plug-in entropy divided
by `log(4)`. Probes do not select the action, interact with the environment or
enter the policy-gradient loss. Every condition pays for the same instrumentation.
Four samples provide a coarse behavioral-diversity estimate; they do not
separate epistemic from aleatoric uncertainty or calibrate error probabilities.

For post-action first-visit indicator `n_it`, episode first-visit count `N_i`,
uncertainty signal `u_it` and `eta=.005`:

```text
b_it = eta * N_i * n_it * (1 + u_it) / sum_s[n_is * (1 + u_is)]
```

Use zero when no step is novel. Every allocation gives `eta*N_i` total raw bonus
on an identical trajectory. This is **not** equal reward across different learned
paths, equal token-weighted loss contribution, equal gradients, or a proof of
policy-invariant reward shaping. The added term is a heuristic advantage
modification, not an unbiased estimator of information gain.

| Condition | Purpose |
|---|---|
| GRPO | Local group-relative outcome baseline |
| EMPG | Existing entropy scaling and future clarity, without state curiosity |
| CovGPO | Published conditional coverage reference on the local GRPO optimizer |
| Uniform | EMPG plus `.005` at each first visit |
| Token | Allocate that trajectory's mass using normalized mean token entropy |
| Action | Allocate it using parsed-command disagreement |
| Shuffled | Permute action bonuses among the same episode's novel steps |
| Inverse | Allocate using `1 - action_disagreement`, favoring agreement |

Action versus uniform tests whether the allocation helps beyond novelty alone.
Action versus shuffled tests alignment rather than bonus variation alone.
Action versus inverse tests the proposed direction. Token is the cheaper
uncertainty-signal alternative. The reference methods contextualize any gain.

### CovGPO conformance boundary

The reference follows the **deployed Algorithm 2** and Table 5 of
[CovGPO v2](https://arxiv.org/html/2607.22724v2), rather than labeling generic
failure-gated novelty as CovGPO. It inserts the raw reset observation into a
visited set, counts exact first-visit observation strings including the final
transition, and divides by executed episode length. Every response row inherits
its parent trajectory's coverage rate.

On the local GRPO response-row groups, eligibility is
`max(abs(base_scores)) < .001`. The effective scale is `.3` times the fraction of
eligible comparison groups, measured before testing coverage dispersion.
Eligible groups use population-standardized coverage with cutoff `.0001` and
epsilon `.000001`; low-dispersion eligible groups get zero, and ineligible
groups keep their base advantage. Format penalties can make a failed group
ineligible. It is not simply a gate on `won == False`.

The shared trainer receives a signed correction to the base advantages. Both
vectors have zero response-row mean within each group, so the trainer's
centering preserves the replacement. Tests cover the paper's worked example,
unequal episode lengths, mixed groups, format penalties and the real optimizer.
CovGPO's signed correction is not reported as a conserved positive novelty
budget. Local group size, optimizer, supervised adapter, loss weighting and
training budget remain controlled. This is an adaptation of its advantage
wrapper, **not a reproduction of its published training results**.

## Analysis and contribution criteria

Pilot primary: action minus uniform in development success AUC; exploratory.
The pilot's learning screen checks for positive average change on development
or training probes, not a winning method or statistical significance. An
inconclusive pilot requires an explicit recorded override before confirmation:

```powershell
python run_allocation_study.py --study long --allow-inconclusive-pilot
```

Confirmation primary: action minus uniform in final unseen success at
temperature 1.0. Six secondary contrasts receive one Holm correction: action
minus EMPG, token, shuffled, inverse and CovGPO, plus EMPG minus GRPO. The full
six-test correction waits for all comparisons; missing cells cannot reduce
the multiplicity penalty. Temperature 0.4 is descriptive robustness for the
action/uniform primary pair and frozen SFT only. All eight methods receive
temperature-one confirmation. Limiting the descriptive panel removes 4,608
evaluation episodes without reducing any primary-temperature ablation cohort.

Eight paired training seeds permit two-sided sign-flip p-values down to
`2/256=.0078125`, below the first six-test Holm threshold `.05/6`. This supplies
test resolution, not guaranteed power. Paired seed intervals and family-stratified
crossed seed/task bootstrap intervals remain conditional on one SFT
initialization, one model and one benchmark. Five percentage points is the
prespecified practical-interest threshold.

The report calls allocation supported in this setting only if the primary is
positive with `p<.05` and the token, shuffle and inverse comparisons are positive
with Holm-adjusted `p<.05`. A win over EMPG alone cannot establish the allocation
mechanism. A positive primary with inconclusive controls is reported as such;
wide null intervals are not evidence of equivalence. Practical magnitude is
reported separately from statistical evidence. None of these outcomes proves
novelty or publication readiness.

Fixed uncertainty bins `[0,.25), [.25,.5), [.5,.75), [.75,1]` summarize observed
failure feedback, invalid formatting, repeated parsed states, first visits,
probe formatting problems and eventual episode success. Missing failure
feedback is excluded from that event's denominator. Results remain separate by
training seed, with no step-level significance tests. Coverage and valid
formatting are not labels of useful task progress or correct actions. The
report also measures how much the action allocation actually differs from
uniform; constant episode uncertainty gives no allocation intervention.

Actual probe seconds, executed tokens and probe tokens are reported per seed.
Preparation times paired, identical fixed-policy rollouts with and without
probes and verifies trajectory equality. Subtracting measured probe time from
training is explicitly a cost estimate; it does not establish that action
weighting beats an uninstrumented baseline trained for equal wall time.

## Literature and feasible contribution

The source-by-source assessment and search terms are frozen in
[allocation_prior_art.json](allocation_prior_art.json). Particularly close work:

- [EAST](https://arxiv.org/html/2406.00244v1) already estimates uncertainty over
  parsed actions and distinguishes it from token randomness.
- [CovGPO](https://arxiv.org/html/2607.22724v2) already applies first-visit
  observation coverage to long-horizon agent training.
- [MCC-PGPSE](https://arxiv.org/html/2608.27507v1), Section 3.5, already uses the
  same general reward-conservation operator, across parallel policies rather
  than episode steps, with a different weighting signal. Conservation itself
  cannot be claimed as our algorithmic invention.
- [MERCI](https://arxiv.org/html/2510.16614v2) already controls where uncertainty
  bonuses act in LLM reinforcement learning.
- [SELAUR](https://arxiv.org/html/2602.21158v1) already reshapes ALFWorld/WebShop
  rewards using uncertainty and failures.

A feasible contribution is a controlled finding about **which uncertainty
signal, allocation alignment and direction matter for long-horizon agent
learning**, together with reproducible costs, failure diagnostics and clear
limitations. A convincing negative result would need sufficiently narrow
intervals and a functioning learning baseline. One small-model benchmark and
one bonus coefficient remain limited evidence; further independent tasks,
strength sensitivity or model initializations may be needed for publication.
Non-stationary efficacy is reserved for a later explicitly shifted-environment
study after this mechanism is established.

The local execution settings are retained: RTX 5060 Laptop GPU with 8 GiB VRAM,
BF16 rank-16 LoRA, bounded analytic scoring, maximum two-sequence/2,560-token
microbatches, batched probes, sixteen serving sequences and four environment
workers. Preparation must newly qualify this scientific version, including the
new CovGPO/inverse native updates and exact fresh-process replay. Prior-version
GPU checks do not qualify version 2.
