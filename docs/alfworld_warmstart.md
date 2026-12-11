# ALFWorld demonstration warm-start diagnostic

```powershell
python run_alfworld_warmstart.py
```

Run from the project directory on AC power. Windows forwards to the existing
Ubuntu GPU environment. The default output directory is
`runs/alfworld_warmstart/baseline/`; previous research results are preserved.

This answers a narrower question than the curiosity experiments: does a small,
training-only supervised warm-start improve this model's ability to solve
ALFWorld development tasks? It does not test EMPG learning or curiosity efficacy.

## Fixed protocol

- Seed 101; 48 training games and 24 `valid_seen` development games, selected by
  task type before any model outcomes are observed. No `valid_unseen` games are
  read, trained on or evaluated.
- Each selected game's supplied action walkthrough is replayed in the native
  TextWorld/ALFWorld engine. Every action must be admissible and successful, the
  complete trajectory must win within 50 actions, and the original task panel
  cannot be replaced after a failure.
- Model inputs are the same public task/observation/action/history prompts used
  in normal rollouts. Expert actions are labels from training tasks only. Hidden
  planner facts are never added to the learner's prompts.
- ALFWorld supplies action labels, not reasoning annotations. Responses use
  `<think></think>` followed by the expert `<action>...</action>` and EOS. No
  reasoning traces are invented. This may change generated reasoning length;
  it is part of this explicitly supervised initialization, not an EMPG claim.
- Two fixed supervised epochs, optimizer batches of 16 examples, AdamW at
  learning rate 0.00005 and weight decay 0.01, gradient norm clipped at 1.
  Qwen2.5-1.5B-Instruct with rank-16 LoRA uses the existing bfloat16, checkpointed,
  analytic-head implementation and token-bounded microbatches. Curiosity and
  non-stationary interventions are disabled. There are no policy-gradient, KL
  or entropy-regularization terms in the supervised loss.
- The objective is the mean negative log likelihood over response tokens,
  including EOS. Prompt tokens and padding are excluded. Gradient accumulation
  divides by the total response tokens in the complete optimizer batch, so
  short responses do not receive extra weight merely from microbatch boundaries.
- Before and after training, evaluate the exact same 24 development tasks at
  temperature 1.0 with sampling seeds 17 and 29. This is 48 development episodes
  per stage. A fixed six-game training probe uses sampling seed 17. The model
  can take up to 50 actions and generate up to 512 response tokens per action.
- Evaluation restores full training/RNG state. Teacher-forced training NLL is
  also recorded before and after, separately from environment task success.

## Results and negative outcomes

The output includes development successes, paired per-task changes, training
probe success, training NLL, optimizer steps, tokens and observed timings.
One training seed and repeated rollouts provide a readiness diagnostic, not
independent method replications or strong statistical evidence.

Operational labels are predeclared: `improved_and_usable` needs development
success at least 12.5% after training and improvement at least 10 percentage
points. A usable score without that improvement is
`usable_without_clear_improvement`; otherwise the result is `not_yet_usable`.
These thresholds are not statistical significance tests. All three labels are
completed research results; zero success does not raise a qualification error.

If training NLL falls but only training-probe success improves, task
generalization remains unresolved. If development success improves, the adapter
is a candidate shared initialization for a later paired EMPG/curiosity study;
that later study still needs its own learnability and runtime calibration.
Do not pick epochs or seeds from final-test outcomes.

## Runtime, checkpoints and commands

CPU data preparation is separate from a cumulative four-hour GPU-phase safety
cap. Four hours is a cap, not a runtime forecast. Evaluation is expected to
dominate this small supervised training job; measured times are saved. The
runner checks GPU availability and prevents Windows idle sleep. It never
terminates competing compute jobs.

Full snapshots after each optimizer step contain trainable weights, Adam state
and Python/NumPy/PyTorch/CUDA/task/update RNGs. The initial and two newest
commits are retained; evaluation files publish only after their complete stage
finishes. Rerun the same command to resume without resetting the GPU budget.
Source code, configuration, task files, model weights and dataset fingerprints
are checked. Changed designs require a fresh `--root`.

```powershell
# Verify and tokenize all training demonstrations on CPU.
python run_alfworld_warmstart.py --prepare-only

# Run or resume the full before/after diagnostic.
python run_alfworld_warmstart.py

# Read saved results, including an incomplete run.
python run_alfworld_warmstart.py --report-only

# Optional two-update GPU implementation check, without environment evaluation.
python run_alfworld_warmstart.py --gpu-smoke
```

The optional GPU check has a separate 15-minute validation budget and separate
checkpoints under `validation/`. It never counts as a baseline-learning result
or modifies the main diagnostic's model or budget.

Main artifacts are `experiment.json`, `data/demonstrations.json`,
`data/complete.json`, `evaluations/before.json`, `evaluations/after.json`,
`training/metrics.json`, `adapter/`, `results/summary.json` and `results/report.md`.
Worker output is in `logs/warmstart.log`. Hardware or software failures retain
their actual error in `system_run.json` and a companion worker failure file.
