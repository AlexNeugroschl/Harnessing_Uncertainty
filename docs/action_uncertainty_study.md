# Action uncertainty: overnight pilot and multi-night confirmation

From the project directory, on AC power:

```powershell
# Run tonight's pilot, or resume it after an interruption.
python run_action_study.py

# After the pilot completes, run the larger study in 12-hour sessions.
python run_action_study.py --study long
```

Repeat the same command on subsequent nights. Completed rounds and evaluation
batches are reused. The default per-invocation limit is twelve active hours.
The program prevents Windows idle sleep while running and releases that request
when it exits; it does not change Windows Update or power-plan settings.

## Fixed scientific workloads

| | Overnight pilot | Longer confirmation |
|---|---:|---:|
| Methods | EMPG, token, action, shuffled | GRPO, EMPG, uniform, token, action, shuffled |
| Paired RL seeds | 20–22 (3) | 30–37 (8) |
| Rounds per method/seed | 20 | 40 |
| Executed training episodes per condition | 80 | 160 |
| AdamW steps per condition | 40 | 80 |
| Total training episodes | 960 | 7,680 |
| Development panel | 24 games | 24 fresh games |
| Confirmation panel | None | 96 held-out games, disjoint from the recent 18-task panel |
| Evaluation checkpoints | 0/5/10/15/20 | 0/10/20/30/40 |
| Session limit | 12 hours | 12 hours |
| Default total active-time allowance | 24 hours | 144 hours |

All conditions load the exact verified adapter from
`runs/alfworld_warmstart/baseline/adapter/`, start fresh Adam state, and use the
same paired task schedules and initial full states. The fixed KL reference is
that supervised policy. These are RL replications conditional on one SFT
initialization, not independent supervised training replications.

The pilot is intended for an overnight session, but its fixed scientific work
can need a second session. The larger test deliberately prioritizes replication,
training depth and ablations over a strict 48-hour deadline. Its native forecast
includes diagnostic sampling, evaluation and process startup. Expect that it
may require more than 48 hours. There is no idle padding to reach an advertised
duration, no automatic shortening of training, and no silent removal of seeds
or methods. The total allowance is a ceiling, not work that must be consumed.

The eight-seed cohort also gives the paired sign-flip tests useful resolution
for the four predeclared secondary comparisons. Six seeds would have a minimum
two-sided sign-flip p-value of 0.03125, preventing rejection after a four-test
Holm correction even when all observed differences favor the method. Eight
seeds reduce that minimum to 0.0078125. This improves the design's resolution;
it does not guarantee sufficient power or a positive result.

## The method and ablations

Every training step executes one sample from the unchanged temperature-one,
top-p-one policy. Four **independent diagnostic responses** to the same prompt
are generated in a separate deterministic request namespace. They never select
or replace the executed response, execute environment actions, or enter the
policy-gradient token loss. Every training condition pays for these probes,
including GRPO and EMPG. Evaluation disables probes for all models.
This is a comparison with matched instrumentation. A deployed plain EMPG agent
would not ordinarily pay for unused diagnostic samples; the reported probe
costs must remain visible in any efficiency claim.

Commands are parsed using the same `verl` action parser as execution. Whitespace
and placement aliases are canonicalized; object, location and instance identities
are retained. Malformed responses share one invalid category. No LLM judge,
oracle world state or hidden success labels produce the categories.

For four commands, action disagreement is the plug-in categorical entropy
divided by log(4). It lies in [0,1], is zero for complete agreement, and is one
for four distinct commands. It is a finite-sample behavioral disagreement
estimate. It is not calibrated error probability, epistemic uncertainty, or
an estimate of environmental stochasticity. Raw probes and split-half
disagreement diagnostics support an audit of its noise and invalid outputs.

Let n_it be first-visit novelty of the parsed **post-action** state, u_it the
chosen uncertainty signal, N_i the number of novel steps in episode i, and
eta=0.005. The added advantage term is

    b_it = eta * N_i * n_it * (1 + u_it) / sum_s[n_is * (1 + u_is)].

An episode with no novel steps gets zero. On a fixed observed trajectory the
total raw bonus is eta*N_i for every allocation. Novel-step coefficients lie
between eta/2 and 2*eta. This avoids both vanishing bonus mass and arbitrarily
large concentration on one uncertain step.

| Condition | Definition |
|---|---|
| GRPO | Group-relative extrinsic advantages; EMPG scaling and clarity disabled |
| EMPG | Existing gradient scaling and positive future-clarity term; no state curiosity |
| Uniform | EMPG plus eta for each first-visit step |
| Token | EMPG plus the formula using the existing batch-normalized mean token entropy |
| Action | EMPG plus the formula using parsed-action disagreement |
| Shuffled | Action's counterfactual bonuses randomly permuted among each episode's novel steps |

The shuffle uses a separate RNG derived from seed and round. It preserves the
entire bonus multiset and cannot change task selection, action sampling or
optimizer shuffling. Raw mass is matched **on identical trajectories**. Methods
that learn different policies can visit different states and realize different
budgets. EMPG centers the complete modified advantage afterward; reports retain
the effective centered curiosity contribution as well as raw bonuses.

GRPO/EMPG share the same model, sampling, optimizer and regularization settings.
The curiosity modifications are research extensions, not claims that the
published EMPG algorithm contains these terms. All runs use 50-action episodes,
four sibling trajectories per task, two AdamW steps per round, learning rate
3e-6, and the existing frozen-reference KL and entropy coefficients.

## Data and confirmation discipline

The pilot and long training pools contain 240 and 720 games, respectively.
They exclude supervised demonstrations, historical task panels and each
other's training games. Task schedules cycle through all six families in seeded
random order and are identical across methods within each training seed.
Twelve scheduled training games per seed form the before/after training probe.

Both development panels balance all six families and are disjoint. Because
valid-seen Look games are limited after exclusions, the long study reuses only
the pilot's separate six-game **timing** panel. That panel is excluded from
development and training and never selects a method by success.

The 96 confirmation tasks exclude the prior 18-task confirmation panel. The
remaining pool has only fifteen Look and fifteen Pick2 games, so the new panel
uses capacity-aware near-balancing, with 15–17 tasks per family. Exact counts,
paths, game/trajectory file hashes and seed schedules are frozen in
`definition.json`. Primary success is the average over this fixed task panel;
bootstrap task resampling preserves its family counts.

The pilot never evaluates valid-unseen tasks. For the long study, every method
and seed must finish all training and development checkpoints before the
`training_complete.json` barrier opens confirmation. The frozen SFT model and
all trained models are then evaluated at temperatures 1.0 and 0.4. The SFT
reference is one actual policy, not eight invented SFT replications.

Historical exposure limitation: older `runs/paper_overnight/` experiments already
evaluated the public 134-task valid-unseen set. These 96 games are held out from
current training/development and the recent 18-task study, but they are not a
historically unexamined dataset. The new protocol, policies and evaluation
sampling stream are fixed before their new confirmation outcomes are observed.
`long/validation/historical_exposure.json` records this audit. Conclusions should
be described as controlled evaluation on an established public benchmark, not
as validation on a pristine new dataset.

The long study requires a completed pilot with a positive average gain on at
least one development or training probe. This is an operational learning
screen, not significance testing or selection of a winning technique. An
inconclusive pilot remains a completed negative/inconclusive research outcome.
After reviewing that limitation, an explicit override is recorded:

```powershell
python run_action_study.py --study long --allow-inconclusive-pilot
```

## Predeclared analysis

Pilot primary: action minus token curiosity in development success AUC, using
the complete five-checkpoint trapezoidal grid. This is exploratory.

Long primary: action minus EMPG in final unseen success at temperature 1.0.
The four temperature-one secondary contrasts are action minus token, action
minus uniform, action minus shuffled, and EMPG minus GRPO. Their exact paired
sign-flip p-values receive Holm correction. Temperature 0.4 is a descriptive
robustness panel; the better temperature is never selected as the primary result.

Reports show individual seed effects, paired Student-t intervals over RL seeds,
and a crossed seed/task percentile bootstrap stratified by task family. Episodes
are not independent training replications. Full paired cohorts are required
before computing an effect; partial results remain marked incomplete.

A five-percentage-point gain is the prespecified practical-interest threshold.
Wide or degenerate intervals do not justify a claim that a technique has no
effect. Performance improvement without superiority to the uniform/shuffled
controls does not establish that uncertainty-directed allocation caused it.
Scope remains one model, one supervised initialization and native stationary
ALFWorld. Neither efficacy nor publication is guaranteed.

## Multiple nights and crash recovery

```powershell
# Twelve hours per invocation, continuing the same fixed long study.
python run_action_study.py --study long --session-hours 12

# Allow one uninterrupted 48-hour session, keeping the same scientific workload.
python run_action_study.py --study long --session-hours 48

# Increase the saved TOTAL allowance if it is exhausted. This is not an increment.
python run_action_study.py --study long --total-hours 192

# Query progress without starting a GPU worker.
python run_action_study.py --study long --status

# Verify saved evidence and regenerate the report.
python run_action_study.py --study long --report-only
```

Seven twelve-hour nights provide up to 84 active hours. If the fixed workload
needs more, continue on subsequent nights. Inactive daytime time is not charged.
The allowance persists across restarts; omitting `--total-hours` does not reset
it or add more time. Once the experiment completes, rerunning reports completion
instead of starting another study.

Ctrl+C stops the process tree. Abrupt termination can lose the current
uncommitted round or evaluation batch; the last committed work survives. Full
checkpoints contain LoRA weights, Adam moments and Python/NumPy/PyTorch/CUDA/
task/update RNG states. Atomic snapshot markers bind raw compressed rollout
and probe audits. The two latest full branch states and shared per-seed initial
states are retained, along with checkpoint adapters. Reserve about 50 GiB for
the longer study's states, adapters and audits. The local disk check found over
460 GiB free during implementation; the runner enforces a 30-GiB minimum floor.

Evaluation commits each batch of up to sixteen tasks. Restarting reuses valid
completed chunks and repeats the missing chunk. Native calibration also commits
each independent task-type probe, so a calibration interruption does not require
repeating all six games. Exclusive directory locks prevent duplicate runners.
If closing a terminal leaves its worker alive, `--status` shows its heartbeat;
the directory lock prevents starting a competing copy.

Per-session JSON records and a five-second cumulative heartbeat survive crashes.
At most the time since the last heartbeat can be uncharged after abrupt loss.
The final evidence hashes, source/model/library fingerprints, scientific code,
task panels, seed cohort and rounds must remain unchanged on resume. Tests and
documentation can be edited independently; changing scientific code requires a
fresh experiment root. Time allowances can be extended without such a reset.

To predeclare a different depth, set it on a **fresh** root before any GPU work:

```powershell
python run_action_study.py --study long --root runs/action_uncertainty/long_64 --rounds 64
```

The existing study infers its saved depth on later resumes. Extending the time
allowance never adds rounds or turns a completed result into a longer run after
observing its confirmation scores.

## Hardware and artifacts

The local reference path uses Qwen2.5-1.5B-Instruct, rank-16 LoRA, BF16, bounded
analytic entropy/scoring, length-aware microbatches of at most two sequences and
2,560 padded tokens, gradient checkpointing and exact duplicate-response
accumulation. vLLM uses at most sixteen concurrent sequences with a 2,560-token
context, sleeps during updates, and batches all diagnostic requests. Four
environment workers and one serving/OMP/MKL thread avoid CPU spin contention.
The larger microbatch previously tested was slower and failed agreement, so it
is not silently re-enabled.

Preparation verifies loaded source tensors, fresh optimizer state, pinned model
and libraries, 2,048+512-token memory stress, six real task-family updates,
all allocation controls, and an independent fresh-process replay after observer
evaluation. It also checks that disabling diagnostic requests leaves the entire
executed rollout unchanged. Raw audits retain executed and probe token IDs,
probe texts/commands, observable transitions, token entropy, novelty keys and
both token counts. These support failure, loop, uncertainty-noise and cost analyses.

Outputs are under `runs/action_uncertainty/overnight/` and `.../long/`:
`definition.json`, `experiment.json`, `allowance.json`, `budget.json`,
`system_run.json`, `sessions/`, `preparation/`, `frozen/`, `initials/`,
`branches/`, `logs/` and `results/report.md`. Preparing without starting main
training is supported by `--prepare-only`; `--plan-only` uses no GPU training.

Local validation on December 11, 2026 passed 870 CPU tests, the separate CUDA
BF16 entropy/gradient test, maximum-context memory stress (4.77 GiB reserved),
all six native task-family checks, and exact fresh-process replay of executed
trajectories, probes, weights, Adam and all captured RNGs. The complete executed
rollout also matched when diagnostic requests were disabled. The main learning
comparisons had not started when `overnight/validation/system_checks.json` was
recorded.

The measured pilot forecast is 15.5 hours remaining, with a much more pessimistic
30.1-hour full-horizon envelope. Its twelve-hour session limit therefore can
leave work for a resumed session. A transfer of the same native costs to the
larger fixed design gives a **timing preview of 125.6 hours**, with a 243-hour
pessimistic envelope. Both evaluation forecasts charge every task the full
fifty-action horizon and price larger batches using the measured six-task rate;
early success and better-filled inference batches can reduce real duration.
These are workload estimates, not statistical runtime intervals or promises.
The long study recalibrates before training. Its preview is saved separately in
`long/validation/timing_preview.json`. A single 48-hour block or seven twelve-hour
nights may not finish this stronger design; the remaining work survives and the
total allowance can be extended.

## Related work and claim boundaries

[EMPG](https://arxiv.org/abs/2509.09265) supplies the existing backbone's
gradient scaling and future-clarity term.
[CovGPO](https://arxiv.org/abs/2607.22724) already uses first-visit coverage in
all-failed groups; failure-gated novelty alone would not be a new contribution.
[ROSE](https://arxiv.org/abs/2601.05053) already uses semantic entropy for
reasoning-tree exploration. The candidate here is specifically bounded,
budget-controlled parsed-action disagreement for allocating state curiosity in
interactive agents. This experiment does not establish novelty against all
literature, and its ablations must support that narrower mechanism claim.
