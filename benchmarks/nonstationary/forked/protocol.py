"""Predeclared comparisons and workload; no model initialization or outcome selection."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math


@dataclass(frozen=True)
class Protocol:
    seeds: tuple[int, ...] = (10, 11, 12)
    prefix_updates: int = 2
    maximum_prefix_updates: int = 8  # qualify baseline skill; never train on changed rules here
    minimum_updates: int = 8  # all updates here are AFTER the common prefix
    maximum_updates: int = 20
    optimizer_steps: int = 2  # post-fork only; common baseline warmup uses its original four
    group_size: int = 4  # two task groups: eight post-fork episodes, sixteen during baseline warmup
    hours: float = 12.
    eta: float = .02
    boost_factor: float = 2.
    boost_updates: int = 2
    probe_tasks: int = 8
    probe_seeds: tuple[int, ...] = (17, 29)
    final_tasks: int = 32
    final_seeds: tuple[int, ...] = (1009, 1013)
    recovery_target: float = .665  # 1 - .01 * 33 minus .005, identical in both rules
    sustained_probes: int = 2
    competence_return: float = .63
    competence_success: float = .9
    minimum_return_drop: float = .015

    def validate(self):
        counts = (self.prefix_updates, self.maximum_prefix_updates, self.minimum_updates, self.maximum_updates, self.optimizer_steps, self.group_size, self.boost_updates,
                  self.probe_tasks, self.final_tasks, self.sustained_probes)
        if (any(type(v) is not int or v < 1 for v in counts) or self.prefix_updates < 2
                or self.maximum_prefix_updates < self.prefix_updates
                or self.minimum_updates < 4 or self.maximum_updates < self.minimum_updates
                or self.boost_updates >= self.minimum_updates or self.group_size < 2):
            raise ValueError("invalid fork study counts")
        if (len(self.seeds) < 3 or len(set(self.seeds)) != len(self.seeds)
                or any(type(s) is not int or s < 0 for s in self.seeds)):
            raise ValueError("at least three distinct fixed primary seeds are required")
        for seeds in (self.probe_seeds, self.final_seeds):
            if len(seeds) < 2 or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
                raise ValueError("independent repeated evaluation streams are required")
        if (not all(math.isfinite(v) for v in (self.hours, self.eta, self.boost_factor,
                    self.recovery_target, self.competence_return, self.competence_success, self.minimum_return_drop))
                or self.hours <= 0 or self.eta <= 0 or self.boost_factor <= 1
                or not 0 <= self.competence_return <= self.recovery_target <= .67
                or not 0 < self.competence_success <= 1 or not 0 < self.minimum_return_drop < 1):
            raise ValueError("invalid fork study thresholds or coefficients")

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: tuple(v) if k.endswith('seeds') else v for k, v in data.items()})

    def probe_updates(self, updates):
        return sorted({i for i in (1, 2, 3, 4, 6, 8, updates) if i <= updates})


def branch_specs(protocol):
    # Detected precedes its yoked control; no evaluation result selects exposure.
    for seed in protocol.seeds:
        for schedule, treatments in (("switch", ("none", "constant", "detected", "dose_matched")),
                                     ("stationary", ("none", "constant", "detected"))):
            for treatment in treatments:
                yield {"seed": seed, "schedule": schedule, "treatment": treatment}


def branch_name(spec):
    return f"{spec['schedule']}_{spec['treatment']}_s{spec['seed']}"


def coefficient(treatment, protocol, matched_exposure=None, updates=None):
    if treatment == 'none':
        return 0.
    if treatment == 'dose_matched':
        if matched_exposure is None or updates is None or updates < 1 or not math.isfinite(matched_exposure):
            raise ValueError("dose matching requires the completed detector's coefficient trace")
        if not protocol.eta * updates - 1e-12 <= matched_exposure <= protocol.eta * protocol.boost_factor * updates + 1e-12:
            raise ValueError("donor coefficient exposure is outside the declared bounds")
        if math.isclose(matched_exposure,protocol.eta*updates,rel_tol=0,abs_tol=1e-12):
            return protocol.eta
        return matched_exposure / updates
    return protocol.eta


def config(protocol, adapter, seed=10):
    from benchmarks.common import load
    return load('grpo', 'novelgym_fork', [f'train.initial_adapter={adapter}',
        f'nonstationary.switch_iteration={protocol.prefix_updates + 1}',
        f'nonstationary.probe_tasks={protocol.probe_tasks}'], seed=seed)


def post_config(cfg, protocol):
    return replace(cfg,train=replace(cfg.train,group_size=protocol.group_size,mini_batches=protocol.optimizer_steps))


def code_digest():
    from pathlib import Path
    from benchmarks.nonstationary.calibration import execution_fingerprint
    root = Path(__file__).parent
    digest = hashlib.sha256(execution_fingerprint().encode())
    for path in sorted(root.glob('*.py')):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    tier = root.parents[1] / 'configs/tiers/novelgym_fork.yaml'
    digest.update(tier.read_bytes())
    return digest.hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def fork_identity(study_identity,seed):
    return fingerprint({'study':study_identity,'prefix_seed':seed})


def fit(protocol, calibration):
    """Freeze a fixed whole-study budget; no score-dependent reserves or stopping."""
    from benchmarks.nonstationary.budget import validate_measurements
    protocol.validate()
    validate_measurements(calibration)
    if not calibration.get('complete'):
        raise ValueError("complete current-code GPU calibration is required")
    training = calibration['training']
    if {r['regime'] for r in training} != {'baseline', 'novelty'}:
        raise ValueError("both physical regimes must be measured")
    batches = {}
    for regime in ('baseline', 'novelty'):
        rates = [r for r in training if r['regime'] == regime]
        if any(not math.isfinite(r[k]) or r[k] <= 0 for r in rates for k in ('rollout_seconds','update_seconds','steps')):
            raise ValueError("invalid GPU batch measurements")
        full = 2 * protocol.group_size * 74
        batches[regime] = max((r['rollout_seconds']+r['update_seconds']) *
                             (.8 + .2*full/r['steps']) for r in rates)
        if calibration.get('diversity'):
            stress = calibration['diversity']
            fraction = max(.35,max(r['gradient_rows']/r['steps'] for r in rates))
            batches[regime] = max(batches[regime], max(r['rollout_seconds'] +
                stress['update_seconds']/stress['gradient_rows']*max(r['steps'],.8*r['steps']+.2*full)*fraction
                for r in rates))
    shapes = calibration.get('evaluation_shapes',[])
    def panel_seconds(tasks,streams):
        rows = [r for r in shapes if r['tasks_per_stream']==tasks and r['streams']==streams]
        if not rows:
            raise ValueError('actual development evaluation batch shapes must be measured')
        cap = tasks*streams*74
        if any(r.get('split')!='valid_seen' or r.get('horizon')!=74
               or not math.isfinite(r['seconds']) or r['seconds']<=0
               or not math.isfinite(r['steps']) or not 0<r['steps']<=cap for r in rows):
            raise ValueError('invalid development batch-shape timing')
        # Measurements include wake/sleep and both repeated streams. Pad any
        # early termination toward the full horizon instead of extrapolating
        # per-episode rates across different GPU batch sizes.
        return max(r['seconds']*(.8+.2*cap/r['steps']) for r in rows)
    probe_seconds = panel_seconds(protocol.probe_tasks,len(protocol.probe_seeds))
    final_seconds = panel_seconds(protocol.final_tasks,len(protocol.final_seeds))
    best = None
    for updates in range(protocol.minimum_updates, protocol.maximum_updates+1):
        seconds = 90.
        costs = {}
        for spec in branch_specs(protocol):
            before = seconds
            regime = 'novelty' if spec['schedule']=='switch' else 'baseline'
            seconds += updates*batches[regime]
            seconds += len(protocol.probe_updates(updates))*probe_seconds
            seconds += final_seconds
            # Final old-rule retention in changed branches is development only.
            if regime=='novelty':
                seconds += probe_seconds
            seconds += calibration.get('startup_seconds',60.)+calibration.get('shutdown_seconds',10.)
            # Each worker first verifies its baseline panel against the fork.
            seconds += probe_seconds
            costs[branch_name(spec)] = 1.1*(seconds-before)
        seconds *= 1.1
        if seconds <= protocol.hours*3600*.92:
            best = dict(updates=updates, estimated_seconds=seconds, hours=protocol.hours,
                        distinct_branches=len(list(branch_specs(protocol))), seeds=list(protocol.seeds),
                        optimizer_steps_per_branch=updates*protocol.optimizer_steps, safety_multiplier=1.1, safety_fraction=.92,
                        branch_estimates=costs)
    if best is None:
        raise ValueError("minimum fixed primary study does not fit the measured budget; no seeds or controls were removed")
    return best
