# V5 implementation validation

All 611 tests passed in the WSL GPU environment (61.17 seconds). The tests cover native tool and
material preconditions, solvability through depth 16, failure of the complete
old plan after a switch, hidden-rule isolation, zero-curiosity configuration
matching, first-visit resource-focus bonuses, causal detection, dense probe
schedules, recovery/shortfall arithmetic, and process cleanup. Legacy config
fingerprints remain compatible. Cache tests cover complete single-file/sharded
snapshots without requiring cached repository documentation, and download
fallback for incomplete/missing model files. Windows sleep inhibition restores
the original thread state on normal exit and errors. Signed-advantage aggregation
tests compare loss, gradients, statistics, and multi-epoch optimizer updates
against the original execution path.
Cost tests also verify the exact goal-minus-action-cost reward ledger, recovery
with unchanged 100% success, continuous-return bootstrap comparisons, and paired
switch-minus-stationary return effects. Goal-only evidence cannot qualify a
study with a different action cost or recovery metric.

The shared baseline-only initialization in
`runs/audit/shift_v5_warmup_04/adapter` has fingerprint
`6bba4a10d251177b6a482c0e34e2438a89d8951e826a5324cc5b8e5da25b6788`.
It uses ordinary-log plank recipes only, sampled tool/resource detours, and
baseline failure recovery. It contains no changed-rule demonstrations.

| Baseline validation | Result |
|---|---:|
| Depth 2, eight development tasks | 100% |
| Depth 4, eight development tasks | 87.5% |
| Depth 8, eight development tasks | 100% |
| Birch approach, conditional on canonical action catalog | 3.99% |
| Peak PyTorch reserved memory during initialization | 3.81 GiB |
| First supervised epoch | 98.7 seconds |
| Supervision plus validation/diagnostics, excluding initial policy loading | 169.9 seconds |

GPU engineering screens caught two distinct failures. A tool-only swap retained
87.5% changed-rule success immediately before switching and was rejected before
changed-rule training. The stronger tool/material swap produced the required
success drop, but a first six-update screen from an earlier initializer had no
changed-rule training wins and failed the learning gate. That evidence is saved
under `runs/audit/shift_v5_focus_pilot/`; it is not passing evidence for a long run.

The optional compound stress-test curriculum adds alternative-resource command
coverage, inventory augmentation, and baseline ingredient-failure recovery.
Its resource-focus key credits approaching a different visible resource without
rewarding new map coordinates. The primary study uses a tool swap with a 0.01
action cost, retaining a direct learning signal when goals are already solved.
Complete model-cache loading removes remote metadata checks from model loading.
An earlier engineering screen stalled for roughly 19 minutes before generation;
the revised loader now resolves this machine's actual local snapshot directly.

The primary development screen is recorded under
`runs/audit/cost_v5_pilot/`. The selected shared settings are learning rate
1e-5, entropy coefficient 0.01, and the observable progress key. Every candidate
starts from the original baseline-only adapter. Each seed runs two baseline
updates and four changed-rule updates at depth two, with eight paired
development tasks and unchanged on-policy training temperature/top-p of one.

| Selected development seed | Changed-rule success before/after learning | Mean return before/after | Old-rule retention |
|---|---|---|---|
| 101 | 25% / 62.5% | 0.0175 / 0.4325 | 100% |
| 102 | 50% / 100% | 0.29875 / 0.85 | 100% |

Both seeds pass the declared learnability gates; neither has recovered the
0.905 old-rule return target. The lower learning-rate candidate failed on one
seed and remains in the audit. These constant-curiosity engineering screens
establish learnability, not a benefit from boosting curiosity.

The objective audit checks all four candidate/seed runs: 24 updates, 384 training
episodes, and 448 probe episodes. Each episode satisfies
return = goal_success - 0.01 * actions, with maximum absolute ledger error
1.78e-15. Episode-mean returns match within 1.12e-16. The legacy `reward` training
diagnostic averages response rows; it is not an episode-mean return and is not
used as that quantity in the revised reports.

The compound screens are separate engineering experiments. A long run must independently verify its
complete passing two-seed profile, calibrate the current code/checkpoint on the
GPU, and pass its own pre-switch suitability checks. Implementation tests and
baseline competence alone do not establish that curiosity boosts help.

The full-episode GPU kernel comparison uses the same real depth-eight rollout,
restored starting weights, fresh optimizers, and three repeats per candidate.

| Update implementation | Median seconds | Peak PyTorch reserved GiB |
|---|---:|---:|
| Exact-advantage reference, microbatch two | 235.45 | 3.94 |
| Signed-advantage aggregation, microbatch two | 203.62 | 3.94 |
| Signed-advantage aggregation, microbatch four | 205.60 | 4.11 |

The smaller signed batch reduces median update time by 13.5%. Reference repeat
variability is 5.72e-5 maximum absolute adapter difference. Candidate differences
(at most 5.99e-5) are within the predeclared 1.5-times-repeat-noise bound. These
measure kernel performance and numerical agreement, not learning outcomes.

Maximum-context and full padded-token-budget GPU stress checks passed. Native
calibration selected signed aggregation with microbatch two, retaining bf16,
full transformer checkpointing, and the 2048-token microbatch cap. Baseline
updates took 167.58 and 170.84 seconds; changed-rule updates took 148.88 and
133.48 seconds. On the twelve-task calibration panel, the unchanged initializer
had 100% old-rule success and 0% changed-rule success. These probes use development
layouts, not final confirmation tasks.

The original minimum of twelve rounds with four baseline rounds did not fit the
measured twelve-hour budget. The prepared study instead keeps all methods and
controls, uses two baseline rounds (matching the development pilot), and fits
the remaining rounds one at a time. No competence, shock, learning, or recovery
threshold was relaxed. The frozen plan is `runs/nonstationary/shift_12h/plan.json`:
fourteen distinct runs, two training seeds, nine updates per run, and seven
changed-rule updates per switched run. Oracle/detected boost windows last two
updates. The conservative primary forecast is 38,563 seconds (10h 43m), with a
twelve-hour global deadline and time-admitted reserve replications. The long
experiment has not been started.
