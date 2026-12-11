"""Predeclared design and conservative workload selection; no GPU dependencies."""
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import math
from pathlib import Path

ARMS = ('empg', 'empg_cur_constant', 'empg_cur_uncertain', 'empg_cur_matched')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Protocol:
    seeds: tuple = (10, 11, 12)
    hours: float = 12.
    pilot_seed: int = 101
    pilot_updates: int = 8
    min_updates: int = 8
    max_updates: int = 64
    train_tasks: int = 96
    development_tasks: int = 12
    confirmation_tasks: int = 18
    calibration_tasks: int = 6
    selection_seed: int = 20261203
    sampling_seed: int = 7301
    timing_margin: float = 1.2
    completion_reserve: float = .05

    def validate(self):
        if (not math.isfinite(self.hours) or self.hours <= 0
                or len(self.seeds) != 3 or len(set(self.seeds)) != 3
                or any(type(s) is not int or s < 0 for s in self.seeds)
                or self.pilot_seed in self.seeds
                or any(type(s) is not int or s < 0 for s in
                       (self.pilot_seed, self.selection_seed, self.sampling_seed))):
            raise ValueError('Use three distinct paired seeds and a separate pilot seed, with a positive budget')
        if (any(type(n) is not int or n < 1 for n in (self.pilot_updates, self.min_updates,
                self.max_updates, self.train_tasks, self.development_tasks,
                self.confirmation_tasks, self.calibration_tasks))
                or self.min_updates < 8 or self.max_updates < self.min_updates
                or self.min_updates % 2 or self.max_updates % 2
                or self.calibration_tasks < 6 or self.development_tasks < 6
                or self.confirmation_tasks < 6 or self.train_tasks < 6
                or not math.isfinite(self.timing_margin) or self.timing_margin < 1
                or not math.isfinite(self.completion_reserve) or not 0 < self.completion_reserve < .25):
            raise ValueError('Invalid fixed workload or timing controls')

    def to_dict(self):
        return {**asdict(self), 'seeds': list(self.seeds)}

    @classmethod
    def from_dict(cls, value):
        p = cls(**{**value, 'seeds': tuple(value['seeds'])})
        p.validate()
        return p


def arm_config(arm, root, seed, updates):
    # Keep the already-tested numerical path; only the study workload differs.
    from benchmarks.confidence_smoke import arm_config as smoke_config
    if arm not in ARMS:
        raise ValueError('Unknown learning-study arm')
    cfg = smoke_config(arm, root, seed)
    return replace(cfg, env={**cfg.env, 'workers': 4},
                   train=replace(cfg.train, iterations=updates),
                   eval=replace(cfg.eval, max_steps=50, batch_envs=16, greedy=False,
                                temperature=1., selection='stratified', sampling_seed=7301))


def checkpoints(updates):
    if updates < 8 or updates % 2:
        raise ValueError('Learning budget must be even and at least eight rounds')
    return [0, updates//2, updates]


def specs(protocol, updates):
    # Two passes prevent a deadline from concentrating all compute in one arm.
    for target in checkpoints(updates)[1:]:
        for i, seed in enumerate(protocol.seeds):
            order = ARMS[i:]+ARMS[:i]
            for arm in order:
                yield {'seed': seed, 'arm': arm, 'target': target}


def workload_forecast(protocol, profile, spent_seconds):
    """Expose the minimum cost even when preparation did not qualify."""
    protocol.validate()
    rounds = profile['round_seconds']
    rates = profile['evaluation_seconds_per_task']
    values = [*rounds, *rates, profile['startup_seconds'], spent_seconds]
    if not rounds or not rates or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Incomplete or nonfinite native timing evidence')
    if min(rounds) <= 0 or min(rates) <= 0:
        raise ValueError('Timing rates must be positive')
    # Maximum observed round and evaluation rates allow for unsuccessful tails.
    round_seconds = max(rounds)*protocol.timing_margin
    task_seconds = max(rates)*protocol.timing_margin
    jobs = len(ARMS)*len(protocol.seeds)
    startup = max(profile['startup_seconds'], 30.)*protocol.timing_margin
    # Common initial dev panel per seed; two dev panels + two final temperatures
    # per arm. No repeated peeking at valid_unseen before the final checkpoint.
    eval_tasks = (len(protocol.seeds)*protocol.development_tasks
                  + jobs*(2*protocol.development_tasks+2*protocol.confirmation_tasks))
    fixed = jobs*2*startup + eval_tasks*task_seconds
    usable = protocol.hours*3600*(1-protocol.completion_reserve)-spent_seconds
    minimum = spent_seconds+fixed+jobs*protocol.min_updates*round_seconds
    return {'round_seconds': round_seconds, 'task_seconds': task_seconds, 'startup_seconds': startup,
            'jobs': jobs, 'evaluation_episodes': eval_tasks, 'fixed_seconds': fixed,
            'usable_seconds': usable, 'minimum_total_seconds': minimum,
            'minimum_cap_hours_with_reserve': minimum/(1-protocol.completion_reserve)/3600,
            'minimum_fits': minimum <= protocol.hours*3600*(1-protocol.completion_reserve)}


def select_workload(protocol, profile, spent_seconds):
    """Freeze all arms' rounds from timing only, never relative method scores."""
    costs = workload_forecast(protocol, profile, spent_seconds)
    round_seconds, task_seconds = costs['round_seconds'], costs['task_seconds']
    jobs, startup = costs['jobs'], costs['startup_seconds']
    fixed, usable = costs['fixed_seconds'], costs['usable_seconds']
    feasible = [u for u in range(protocol.min_updates, protocol.max_updates+1, 2)
                if fixed+jobs*u*round_seconds <= usable]
    if not feasible:
        raise RuntimeError('The measured hardware cost cannot fit the minimum balanced study in this budget; '
                           f"no arm or seed was dropped. Minimum forecast: {costs['minimum_total_seconds']/3600:.1f} hours, "
                           f"requiring a {costs['minimum_cap_hours_with_reserve']:.1f}-hour cap with reserve. "
                           'Redesign explicitly in a fresh root; a longer budget does not resolve failed learnability.')
    updates = max(feasible)
    return {'updates': updates, 'checkpoints': checkpoints(updates),
            'round_seconds_with_margin': round_seconds, 'task_seconds_with_margin': task_seconds,
            'startup_seconds_with_margin': startup, 'evaluation_episodes': costs['evaluation_episodes'],
            'optimizer_steps_per_arm_seed': 2*updates,
            'training_episodes_per_arm_seed': 8*updates,
            'predicted_remaining_seconds': fixed+jobs*updates*round_seconds,
            'predicted_total_seconds': spent_seconds+fixed+jobs*updates*round_seconds,
            'hard_limit_seconds': protocol.hours*3600,
            'interpretation': 'A workload forecast, not a guarantee of runtime or convergence.'}


def code_manifest():
    from benchmarks.nonstationary.calibration import execution_fingerprint
    from benchmarks.nonstationary.forked.state import file_digest
    root = Path(__file__).resolve().parents[2]
    paths = [*sorted((root/'benchmarks/confidence').glob('*.py')),
             root/'run_confidence_study.py', root/'benchmarks/confidence_smoke.py',
             root/'benchmarks/nonstationary/forked/state.py', root/'benchmarks/evaluate.py',
             root/'benchmarks/nonstationary/forked/engine.py', root/'benchmarks/process.py',
             root/'benchmarks/nonstationary/adaptation_diagnostic.py', root/'benchmarks/artifacts.py',
             root/'benchmarks/nonstationary/calibration.py',
             root/'benchmarks/common.py', root/'empg/envs/batch.py', root/'empg/envs/worker.py',
             root/'run_benchmarks.py']
    paths += [root/'benchmarks/configs'/name for name in (
        'base.yaml', 'arms/empg.yaml', 'tiers/paper_lora.yaml', 'tiers/paper_lora_fast.yaml',
        'tiers/paper_overnight.yaml', 'tiers/paper_optimized.yaml')]
    return {'core_sha256': execution_fingerprint(),
            'files': {p.relative_to(root).as_posix(): file_digest(p) for p in paths}}


def verify_artifacts(directory, artifacts):
    from benchmarks.nonstationary.forked.state import file_digest
    directory = Path(directory).resolve()
    if not artifacts:
        raise ValueError('Missing evidence manifest')
    for name, expected in artifacts.items():
        path = directory/name
        if (not path.resolve().is_relative_to(directory) or not path.is_file()
                or file_digest(path) != expected):
            raise ValueError(f'Experiment evidence is missing or changed: {name}')
