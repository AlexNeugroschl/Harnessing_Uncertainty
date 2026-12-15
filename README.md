# Harnessing Uncertainty

An experimental study of **where to place curiosity bonuses when training
language-model agents on long-horizon tasks**.

> When an agent reaches a new state, should its training bonus be larger if
> repeated samples disagree about which action to take?

The project tests whether disagreement over executable commands is a useful
signal for allocating exploration incentives. It compares that signal with
uniform novelty rewards, token-level entropy and shuffled allocations.

**Research status, December 13, 2026:** both exploratory pilots have completed.
They have not established a benefit from action-disagreement weighting. The
larger confirmation study has started but has not completed. The method is
an incremental combination of established ideas; its substantive novelty and
publication value are unestablished.

## Why study this?

In a long-horizon task, an agent may need many actions before receiving a
success reward. A novelty bonus supplies intermediate feedback for reaching
states it has not visited within the episode.

Giving every first visit the same bonus can reward useful investigation and
aimless exploration. This project asks whether disagreement about the next
command helps identify decisions where that bonus is useful.

There are two different kinds of variation:

- **Token uncertainty:** uncertainty over the words generated in one response.
- **Action disagreement:** variation in executable commands across several
  independently generated responses to the same prompt.

Two responses can use different reasoning or wording but select the same
command. The hypothesis is that action disagreement may better identify where
to place an exploration incentive. This distinction already appears in prior
work; whether it helps this particular bonus allocation is the empirical question.

## The method

The current environment is **native stationary ALFWorld**, a text-based
household-task benchmark. The policy is **Qwen2.5-1.5B-Instruct with rank-16
LoRA**, initialized from one verified supervised adapter.

At each decision:

1. Generate one ordinary response from the current policy for execution.
2. Collect **four additional independent diagnostic responses to the identical
   pre-action prompt**, at temperature 1.0 and top-p 1.0.
3. Parse and canonicalize their commands. Whitespace and documented placement
   aliases are merged; object, receptacle and instance identifiers are retained.
   Malformed responses share an invalid-format category.
4. Compute categorical entropy over the four sampled command categories.
5. Execute the reserved action and determine whether its transition reached a
   previously unvisited **parsed observable state** within the episode. Include
   the reset state in the visited set.
6. Redistribute the episode's novelty-bonus budget toward first-visit steps
   with greater command disagreement.
7. Add the resulting per-step term to the training advantages and update the policy.

The diagnostic responses never choose or replace the executed action, interact
with the environment, or enter the policy-gradient token loss. Training uses
one executed sample, without best-of-N selection. Evaluation disables probes
and curiosity bonuses.

The implementation collects probes during generation, before the transition.
Deferring them until after the first-visit check, while retaining the original
prompt and frozen rollout policy, is a proposed optimization.

### Disagreement estimate

Let `K = 4`, and let `p_hat_it(a)` be the fraction of diagnostic samples whose
canonical command is `a` at step `t` of episode `i`:

```text
u_it = -sum_a[p_hat_it(a) * log(p_hat_it(a))] / log(K)
```

This plug-in estimate lies in `[0, 1]`: zero for complete agreement and one for
four distinct commands. It measures **behavioral diversity from one policy**.
It is not calibrated error probability, Bayesian epistemic uncertainty,
environmental stochasticity or information gained from an action.

### Bonus allocation

Let `n_it` equal one when the post-action parsed state is a first visit, and
zero otherwise. Let `N_i = sum_t n_it` and `eta = 0.005`:

```text
b_it = eta * N_i * n_it * (1 + u_it) / sum_s[n_is * (1 + u_is)]
```

An episode with no first visits receives zero. On an identical observed
trajectory, every allocation has the same total raw bonus:

```text
sum_t b_it = eta * N_i
```

For example, suppose three steps reach new states and their disagreement
scores are `0, 1, 0`:

| Step | Uniform novelty | Action-weighted novelty |
|---|---:|---:|
| First | 0.00500 | 0.00375 |
| Second | 0.00500 | 0.00750 |
| Third | 0.00500 | 0.00375 |
| **Total** | **0.01500** | **0.01500** |

The experiment changes where the incentive is placed. Fully agreeing decisions
still receive a positive bonus if they reach a new state: this is a soft
weighting, not an uncertainty threshold.

**Conservation is counterfactual on the same trajectory.** Different learned
policies can discover different numbers of states and receive different totals.
The equality does not imply equal token-weighted losses, equal gradient norms,
policy-invariant reward shaping or an unbiased information-gain objective.

### Relationship to EMPG

Most conditions use Entropy-Modulated Policy Gradients (EMPG). EMPG rescales
outcome advantages using mean token entropy and adds a future-clarity term based
on the next sampled response's entropy. The novelty allocation is a separate
research extension, added before final batch centering.

The project therefore tests an interaction with EMPG, rather than establishing
that the allocation works with every policy-gradient algorithm.

## Potential contribution and prior work

The narrow candidate contribution is:

> Using same-prompt sampled executable-command entropy to redistribute a
> conserved episodic first-visit novelty-bonus budget across decisions during
> LLM-agent reinforcement learning.

No exact full-combination match was found in the checked literature. That is
**not proof of novelty**, and combining existing components does not by itself
establish a meaningful methodological advance.

The potential scientific contribution is evidence about whether the uncertainty
signal, allocation alignment and weighting direction improve learning, together
with explanations of failures and costs. Present results do not establish an improvement.

| Work | Established overlap | Difference from this experiment |
|---|---|---|
| [EMPG](https://arxiv.org/abs/2509.09265) | Entropy-modulated advantages and future clarity | Supplies the backbone, without this command-disagreement novelty allocation |
| [EAST](https://arxiv.org/html/2406.00244v1) | Parsed-action uncertainty versus token randomness | Controls exploration through activation steering |
| [CovGPO](https://arxiv.org/html/2607.22724v2) | First-visit observation coverage in agent RL | Uses conditional coverage-based advantages in eligible failed groups |
| [MCC-PGPSE](https://arxiv.org/html/2608.27507v1) | Intrinsic-reward redistribution conserving total mass | Weights parallel policies by marginal coverage contribution |
| [GTPO / GRPO-S](https://arxiv.org/html/2508.04349v6) | Entropy-weighted LLM rewards, including positive-mass conservation under specified coefficient constraints | Uses token/sequence entropy and outcome-based allocation |
| [EGRR in VidForensics-M1](https://arxiv.org/html/2608.11201v1) | Redistribution preserving label-correct reward mass | Allocates across responses using evidence quality in video forensics |

The [frozen literature assessment](docs/allocation_prior_art.json) records the
sources considered when version 2 was defined. GTPO and EGRR were checked
later and are documented here separately; the frozen assessment remains
unchanged to preserve experiment identities. Uncertainty-driven exploration,
action entropy, first-visit rewards and reward-mass conservation are established ideas.

## Experiments and controls

| Condition | Training change | Revised pilot | Longer design |
|---|---|:---:|:---:|
| GRPO | Local group-relative outcome baseline | | Yes |
| EMPG | Existing entropy scaling and future clarity; no state curiosity | | Yes |
| CovGPO | Coverage wrapper adapted to the local GRPO training path | | Yes |
| Uniform | EMPG plus `eta` at every first visit | Yes | Yes |
| Token | Allocate novelty mass using batch-normalized mean token entropy | Yes | Yes |
| Action | Allocate novelty mass using sampled-command disagreement | Yes | Yes |
| Shuffled | Permute action bonuses among the episode's novel steps | Yes | Yes |
| Inverse | Allocate using `1 - action_disagreement` | | Yes |

Uniform tests whether disagreement helps beyond novelty alone. Token compares
uncertainty signals. Shuffled preserves the bonus multiset while breaking its
alignment with decisions. Inverse tests the proposed weighting direction,
while preserving raw mass rather than the exact bonus multiset.

All training arms pay for the same diagnostic instrumentation. This supports
a controlled mechanism comparison, **not a compute-efficiency claim against
uninstrumented GRPO or EMPG trained for equal wall time**.

| Setting | Revised pilot | Longer confirmation design |
|---|---:|---:|
| Methods | 4 | 8 |
| Paired RL seeds | 3: 50-52 | 8: 60-67 |
| Rounds per method/seed | 16 | 40 |
| Executed episodes per round | 4 | 4 |
| AdamW steps per round | 2 | 2 |
| Total training episodes | 768 | 10,240 |
| Development games | 24 | 24 separate games |
| Confirmation games | None | 96 |
| Continuous controller time limit | None | None |

The pilot's primary comparison is **action minus uniform in development
success AUC**, the normalized area under the five-checkpoint learning curve.
The longer design's primary comparison is **action minus uniform in final
unseen success at temperature 1.0**, with six Holm-corrected secondary contrasts.
Temperature 0.4 is descriptive robustness, not a temperature selected as primary
after observing outcomes. The long design evaluates this extra temperature
only for action, uniform and the frozen policy.

Reports use paired training-seed effects and family-stratified crossed
seed/task bootstrap intervals. Evaluation episodes are not independent training
replications. All replications share one supervised initialization. Public
ALFWorld evaluation data have historical exposure within this project;
they are not a pristine new test set.

The [full protocol](docs/novelty_allocation_study.md) describes panel exclusions,
qualification gates, CovGPO conformance boundaries, inference and recovery.

## Results so far

These are **exploratory development results**, not held-out confirmation scores
or reproductions of published EMPG/CovGPO benchmark results.

### Revised allocation pilot: complete

All four conditions completed across three seeds, with 16 rounds per condition.
The saved report marks artifact integrity verified. Active runtime, including
preparation, was approximately **11.5 hours**.

Mean final success on the same 24 development games:

| Policy | Temperature 1.0 | Temperature 0.4 |
|---|---:|---:|
| Frozen supervised starting policy | 50.0% | 62.5% |
| Uniform novelty | 51.4% | 59.7% |
| Token-weighted novelty | 55.6% | 61.1% |
| Action-weighted novelty | 48.6% | 63.9% |
| Shuffled action bonuses | 47.2% | 65.3% |

The primary learning-curve effect, action minus uniform, was **-1.74 percentage
points**, with a paired-seed 95% interval of **[-21.20, +17.73]** points and an
exact two-sided sign-flip `p = 0.75`. Action minus token was -2.95 points;
action minus shuffled was -0.17 points. Neither secondary comparison established
an advantage. Wide intervals do not establish equivalence or prove that the
method can never help.

The operational learning screen passed because at least one condition showed
a positive average development or training-probe gain. That gate does not
require a positive primary effect and is not evidence that the proposed method
works. The exploratory results do not establish a benefit from uncertainty-directed allocation.

Local artifacts: [report](runs/novelty_allocation_v2/overnight/results/report.md),
[summary and per-seed diagnostics](runs/novelty_allocation_v2/overnight/results/summary.json).
These files may be absent in a fresh clone.

### Original action pilot: complete

The earlier pilot used EMPG, token, action and shuffled conditions, three seeds
and 20 rounds per condition. It completed 960 training episodes in approximately
13.2 active hours. Action and token weighting tied on its primary development
AUC comparison; action minus shuffled was -0.35 percentage points.

This pilot lacked the uniform-novelty control. Its panels, seeds and workload
differ from the revised pilot, so their results are not pooled.
See its [protocol](docs/action_uncertainty_study.md) and local
[report](runs/action_uncertainty/overnight/results/report.md).

## Running and reproducing the studies

### Environment and prerequisites

ALFWorld's TextWorld backend runs in Linux. The local Windows launcher forwards
commands to the existing Ubuntu-24.04 WSL environment. GPU execution requires
CUDA and AC power on the laptop.

For environment setup inside WSL:

```bash
EMPG_VLLM=1 EMPG_VENV=~/venvs/empg-vllm bash scripts/setup_wsl.sh
source ~/venvs/empg-vllm/bin/activate
```

The setup script installs dependencies and downloads ALFWorld data. It does not
recreate the completed supervised adapter or historical study artifacts.
The default allocation runner also expects:

- A verified supervised source at `runs/alfworld_warmstart/baseline/`.
- The historical task-panel definition under
  `runs/confidence_curiosity/warmstarted_12h/`.
- For confirmation, a completed **version-2 allocation pilot** using the same
  supervised source. The original action pilot is not interchangeable.

See the [supervised warm-start protocol](docs/alfworld_warmstart.md),
[paired warm-started study](docs/warmstarted_curiosity.md), and
[original replication guide](docs/replication_guide.md) for their preparation.
This is an artifact-dependent local research pipeline, not a one-command
reproduction from an empty clone. Setup requirements contain version ranges;
saved experiments fingerprint their actual runtime, model, data and source.

### Inspect or resume the pilot

From the repository root in PowerShell:

```powershell
python run_allocation_study.py --status
python run_allocation_study.py --report-only
```

The command below creates or resumes the fixed pilot. With the current
completed local artifacts it reports completion rather than retraining:

```powershell
python run_allocation_study.py
```

`--plan-only` resolves the scientific workload without GPU training;
`--prepare-only` performs native qualification without starting main learning.

### Continuous execution and resumption

The full study can run continuously until its fixed workload finishes or a
stop is requested:

```powershell
python run_continuous_study.py --study long
```

Run the same command after a stop or crash to resume saved work. This mode has
**no 12-hour session limit and no cumulative time cap**. It stops when the
predeclared methods, seeds, training rounds and evaluations have finished.
The pilot results above remain inconclusive; starting confirmation does not
establish effectiveness or novelty.

Press Ctrl+C in its terminal to request a graceful stop. For a background run,
request the same stop from another terminal:

```powershell
python run_continuous_study.py --study long --stop
python run_continuous_study.py --study long --status
```

A graceful stop waits for the current training round, calibration task or
evaluation batch to finish and commit. It can take several minutes. A forced
termination can lose the unfinished unit; a restart reuses committed units.
Unexpected errors stop with a diagnostic rather than retrying indefinitely.

Disk space is checked between work units; below 4 GiB free the controller stops
at the saved boundary. Startup requires 30 GiB free. Report writers share a
separate lock, so requesting a report cannot collide with a progress report.

The controller preserves cumulative elapsed-time accounting with a null time
limit, records its own source hashes and protects against duplicate workers
after coordinator crashes. It lives outside the frozen scientific code and
reuses the existing workers, checkpoints, task schedules and analysis.

The original `run_allocation_study.py` remains available for bounded execution.
Its `--session-hours` and `--total-hours` settings apply only to that runner.
Legacy allowances do not constrain the continuous controller. Earlier
transferred previews estimated about 153 hours for confirmation; native
preparation recalibrates costs, and this is not a statistical runtime interval.

Checkpoints retain model weights, Adam state and RNG state. Rounds and evaluation
batches are committed atomically. Abrupt termination can lose the current
uncommitted unit; completed units are reused. Exclusive locks prevent duplicate
runners, and the final evaluation barrier requires all training branches to finish.

Scientific changes require a fresh experiment root and a new frozen definition.
A fresh directory with identical seeds and data is not an independent replication.
Keep original results and report all planned contrasts, including negative ones.

## Limitations and follow-up questions

- **Compute:** four extra samples generate roughly five times the response tokens.
  Batched execution means this is not five times training wall time. An equal
  wall-time learning comparison against an uninstrumented baseline remains missing.
- **Signal strength:** `eta = 0.005` and bounded `1 + u` weighting are fixed.
  Sweeps over strength and sharpness are proposed, not implemented study arms.
- **Backbone interaction:** allocation is currently tested on EMPG. Plain GRPO
  is a reference, but GRPO plus uniform/action novelty is not included in this design.
- **Estimator:** four samples give a coarse, noisy histogram. A `K = 2, 4, 8`
  study must account for the changing `log(K)` normalization, rather than
  attributing every difference to estimator noise.
- **Meaning:** several equally good commands can produce disagreement, while
  confidently repeated wrong commands can produce none. Novelty is not a label
  of useful task progress; valid formatting is not correct action selection.
- **Generality:** one model, one supervised initialization, one stationary
  environment and small pilot panels limit inference. A second environment,
  multiple initializations and explicit non-stationary shifts are future work.
- **Publication:** established principles and components are not claimed as new.
  Reproducible improvements or informative, sufficiently precise negative
  findings would be needed to establish an empirical contribution.

## Code and research records

```text
run_allocation_study.py       current version-2 runner
run_continuous_study.py       continuous coordinator; graceful stop and resume
benchmarks/continuous_study.py runtime control outside the frozen method code
benchmarks/allocation_study/  allocation, diagnostics, protocol, calibration,
                             training, recovery and reporting
run_action_study.py           preserved version-1 study
benchmarks/action_study/      original action-uncertainty protocol
empg/                        shared policy, rollout, scoring, advantages and trainer
empg/envs/alfworld_env.py     native ALFWorld environment and observable state keys
tests/test_allocation_study_* formula, optimizer, protocol and recovery checks
docs/                        methods, prior art, setup and historical protocols
runs/                        local definitions, checkpoints, audits and reports
```

The local execution profile uses an RTX 5060 Laptop GPU with 8 GiB VRAM, BF16,
bounded analytic scoring, length-aware microbatches, batched vLLM probes and
sleeping inference workers during updates. Qualification includes memory stress,
native control updates and fresh-process replay. These engineering checks
establish execution properties, not scientific effectiveness.

CPU regression tests can be run inside the prepared WSL environment without
competing for the GPU:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

Earlier experiments studied curiosity boosts after rule changes in custom
crafting environments backed by NovelGridWorldsV2. Their protocols and commands
remain in the [archived workflow guide](docs/legacy_workflows.md) and
[non-stationary research protocol](docs/nonstationary_research.md).
They are separate experiments and do not establish non-stationary efficacy for
the current ALFWorld allocation method.
