"""Fixed scientific workloads; session length and compute allowance are separate."""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from benchmarks.confidence.protocol import digest, verify_artifacts
from benchmarks.confidence.runner import read_canonical
from benchmarks.warmstarted.protocol import source_evidence
from .method import ARMS, PILOT_ARMS, LONG_CONTRASTS


@dataclass(frozen=True)
class Design:
    stage: str
    seeds: tuple
    rounds: int
    train_tasks: int
    selection_seed: int
    development_tasks: int = 24
    confirmation_tasks: int = 0
    curiosity_weight: float = .005
    sampling_seed: int = 81371
    pilot_seed: int = 901
    probes: int = 4
    protocol_version: int = 2

    def validate(self):
        if self.protocol_version != 2 or self.stage not in ('overnight', 'long'):
            raise ValueError('Study must be overnight or long')
        expected = 3 if self.stage == 'overnight' else 8
        if (len(self.seeds) != expected or len(set(self.seeds)) != expected
                or any(type(s) is not int or s < 0 for s in self.seeds)
                or self.pilot_seed in self.seeds):
            raise ValueError('Use the complete fixed paired seed cohort')
        if (type(self.rounds) is not int or self.rounds < 16 or self.rounds % 4
                or self.train_tasks < 6 or self.train_tasks % 6
                or self.development_tasks != 24 or self.probes != 4
                or self.confirmation_tasks != (96 if self.stage == 'long' else 0)
                or self.curiosity_weight != .005):
            raise ValueError('Invalid fixed workload, panels or bonus coefficient')

    @property
    def arms(self):
        return PILOT_ARMS if self.stage == 'overnight' else ARMS

    @property
    def checkpoints(self):
        return sorted({0, self.rounds//4, self.rounds//2, 3*self.rounds//4, self.rounds})

    @property
    def blocks(self):
        size = max(4, self.rounds//4)
        return sorted({*range(size, self.rounds+1, size), self.rounds})

    def to_dict(self):
        return {**asdict(self), 'seeds': list(self.seeds)}

    @classmethod
    def from_dict(cls, value):
        if value.get('protocol_version') != 2:
            raise ValueError('Original action-study definitions cannot be resumed as allocation v2; use a separate root')
        result = cls(**{**value, 'seeds': tuple(value['seeds'])})
        result.validate()
        return result


def preset(stage, rounds=None):
    if stage == 'overnight':
        result = Design(stage, (50, 51, 52), 16 if rounds is None else rounds, 240, 20261213)
    else:
        result = Design(stage, tuple(range(60, 68)), 40 if rounds is None else rounds, 720, 20261214,
                        confirmation_tasks=96)
    result.validate()
    return result


def final_temperatures(arm, design):
    """Price robustness on the primary pair; retain all primary-temperature arms."""
    if arm not in design.arms:
        raise ValueError('Unknown final evaluation condition')
    return (1., .4) if design.stage == 'overnight' or arm in ('action', 'uniform') else (1.,)


def config(root, source, arm, seed, design):
    from benchmarks.warmstarted.protocol import config as base_config
    if arm not in ARMS:
        raise ValueError('Unknown method')
    cfg = base_config(root, source, 'empg', seed, design.rounds, 'reference')
    cur = replace(cfg.advantage.curiosity, weight=(0. if arm in ('empg', 'grpo') else
                  .3 if arm == 'covgpo' else design.curiosity_weight),
                  modulate='none', scope='episodic', bonus='first_visit', key='parsed', mode='step')
    advantage = replace(cfg.advantage, curiosity=cur)
    if arm in ('grpo', 'covgpo'):
        advantage = replace(advantage, method='grpo', use_g=False, use_f=False, zeta=0.)
    return replace(cfg, name=f'allocation_{arm}', advantage=advantage)


def code_manifest():
    from benchmarks.warmstarted.protocol import code_manifest as shared
    from benchmarks.nonstationary.forked.state import file_digest
    root = Path(__file__).resolve().parents[2]
    result = shared()
    paths = [*sorted((root/'benchmarks/allocation_study').glob('*.py')), root/'run_allocation_study.py',
             root/'docs/allocation_prior_art.json']
    result['files'].update({p.relative_to(root).as_posix(): file_digest(p) for p in paths})
    return result


def balanced(tasks, benchmark, count, seed, *, capacity_aware=False):
    import numpy as np
    rng = np.random.default_rng(seed)
    kinds = sorted({benchmark.task_type(t) for t in tasks})
    if len(kinds) != 6 or count % 6:
        raise ValueError('ALFWorld panels must balance all six task families')
    capacities = {k: sum(benchmark.task_type(t) == k for t in tasks) for k in kinds}
    allocation = {k: count//6 for k in kinds}
    if capacity_aware:
        if sum(capacities.values()) < count:
            raise ValueError('Not enough unused games for the confirmation panel')
        allocation = dict.fromkeys(kinds, 0)
        order = rng.permutation(kinds)
        while sum(allocation.values()) < count:
            for kind in order:
                if allocation[kind] < capacities[kind]:
                    allocation[kind] += 1
                if sum(allocation.values()) == count:
                    break
    result = []
    for kind in kinds:
        candidates = sorted(t for t in tasks if benchmark.task_type(t) == kind)
        if len(candidates) < allocation[kind]:
            raise ValueError(f'Not enough unused {kind} games for the declared panel')
        result.extend(rng.choice(candidates, allocation[kind], replace=False).tolist())
    return result


def schedule(tasks, benchmark, design, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    kinds = sorted({benchmark.task_type(t) for t in tasks})
    pools = {k: list(rng.permutation([t for t in tasks if benchmark.task_type(t) == k])) for k in kinds}
    selected = []
    while len(selected) < design.rounds:
        for kind in rng.permutation(kinds):
            if not pools[kind]:
                pools[kind] = list(rng.permutation([t for t in tasks if benchmark.task_type(t) == kind]))
            selected.append(str(pools[kind].pop()))
    return selected[:design.rounds]


def definition(root, source, design, history, pilot=None):
    from empg.config import config_dict
    from empg.envs.base import make_benchmark
    from benchmarks.nonstationary.forked.state import file_digest
    design.validate()
    cfg = config(root, source, 'empg', design.seeds[0], design)
    bench = make_benchmark(cfg.benchmark, **cfg.env)
    excluded = set(source['supervised_tasks']+source['previous_development_tasks'])
    excluded.update(t for panel in history['tasks'].values() for t in panel)
    if pilot:
        excluded.update(t for key, panel in pilot['tasks'].items()
                        if isinstance(panel, list) for t in panel)
    tasks = {}
    try:
        train = [t for t in bench.tasks('train') if t not in excluded]
        tasks['calibration_train'] = balanced(train, bench, 6, design.selection_seed+1)
        tasks['train'] = balanced([t for t in train if t not in tasks['calibration_train']],
                                 bench, design.train_tasks, design.selection_seed+2)
        dev = [t for t in bench.tasks('valid_seen') if t not in excluded]
        # The valid-seen pool has few Look games after historical exclusions.
        # Reuse only the pilot's timing panel, leaving a fresh balanced main dev
        # panel. No confirmation task or method outcome selects these games.
        tasks['calibration'] = (list(pilot['tasks']['calibration']) if pilot else
                                balanced(dev, bench, 6, design.selection_seed+3))
        tasks['development'] = balanced([t for t in dev if t not in tasks['calibration']],
                                       bench, design.development_tasks, design.selection_seed+4)
        tasks['confirmation'] = (balanced([t for t in bench.tasks('valid_unseen') if t not in excluded],
            bench, design.confirmation_tasks, design.selection_seed+5, capacity_aware=True)
            if design.confirmation_tasks else [])
        schedules = {str(s): schedule(tasks['train'], bench, design, s) for s in design.seeds}
        tasks['train_probe_by_seed'] = {str(s): balanced(sorted(set(schedules[str(s)])), bench, 12,
            design.selection_seed+s) for s in design.seeds}
        type_counts = {name: {kind: sum(bench.task_type(t) == kind for t in panel)
            for kind in sorted({bench.task_type(t) for t in panel})}
            for name, panel in tasks.items() if isinstance(panel, list)}
    finally:
        bench.close()
    unique = [t for panel in tasks.values() if isinstance(panel, list) for t in panel]
    if len(unique) != len(set(unique)):
        raise ValueError('Training, calibration and evaluation panels overlap')
    files = {p for t in unique for p in (Path(t), Path(t).parent/'traj_data.json')}
    prior = json.loads((Path(__file__).resolve().parents[2]/'docs/allocation_prior_art.json').read_text())
    result = {'schema': 2, 'design': design.to_dict(), 'arms': list(design.arms), 'source': source,
        'prior_art': prior,
        'history_identity': history['identity'], 'pilot_definition_identity': pilot['identity'] if pilot else None,
        'tasks': tasks, 'task_type_counts': type_counts, 'schedules': schedules, 'checkpoints': design.checkpoints, 'blocks': design.blocks,
        'task_files': {str(p): file_digest(p) for p in sorted(files)}, 'code': code_manifest(),
        'configs': {a: config_dict(config(root, source, a, design.seeds[0], design)) for a in design.arms},
        'reference_policy': 'initial_adapter', 'initial_weights_sha256': source['weights_sha256'],
        'allocation': {'weight': design.curiosity_weight, 'formula': 'eta*N_i*n_it*(1+u_it)/sum_s n_is*(1+u_is)',
            'probes': design.probes, 'probe_temperature': 1., 'execution': 'Independent original-policy response; no best-of-K.',
            'budget': 'Equal raw mass on identical trajectories; learned paths can realize different totals.',
            'scope': 'Novelty and uncertainty enter advantages, not extrinsic evaluation rewards.'},
        'primary': ('action minus uniform: final unseen success at temperature 1.0' if design.stage == 'long'
                    else 'action minus uniform: development success AUC; exploratory'),
        'scope': 'Native stationary ALFWorld, one verified supervised initialization; no cross-model or non-stationary efficacy claim.',
        'analysis': {'primary_temperature': 1., 'secondary_temperature': .4,
            'robustness_arms': ['action', 'uniform'],
            'testing': 'Primary action-versus-uniform at T=1; Holm-corrected six T=1 secondary contrasts. T=.4 is descriptive robustness.',
            'meaningful_gain': .05, 'seed_unit': 'Independent RL seed conditional on the one SFT adapter',
            'secondary_contrasts': [f'{a}-{b}' for a, b, priority in LONG_CONTRASTS if priority == 'secondary'],
            'diagnostics': 'Fixed [0,.25,.5,.75,1] bins, per-seed descriptive event rates; no step-level significance tests. Coverage is not task progress.',
            'covgpo': 'Deployed Algorithm 2, population coverage std, lambda_aux=.3, tau_R=.001, tau_P=.0001, epsilon=.000001. Local GRPO response-row groups and optimizer retained.',
            'confidence': 'Paired seed Student-t intervals and family-stratified, crossed seed/task bootstrap; no episode pseudoreplication.'}}
    result['identity'] = digest(result)
    return result


def verify_sources(study):
    from benchmarks.nonstationary.forked.state import file_digest
    from empg.config import adapter_fingerprint
    if study['code'] != code_manifest():
        raise ValueError('Frozen scientific code changed; preserve this study and use a fresh root')
    if any(not Path(p).is_file() or file_digest(p) != sha for p, sha in study.get('dependencies', {}).items()):
        raise ValueError('Frozen historical or pilot task-panel definition changed')
    if any(not Path(p).is_file() or file_digest(p) != sha for p, sha in study['task_files'].items()):
        raise ValueError('Frozen task data changed')
    source = study['source']
    verify_artifacts(source['root'], source['files'])
    if adapter_fingerprint(source['adapter']) != source['adapter_sha256']:
        raise ValueError('Source adapter changed')


def jobs(study):
    """Complete a common block before advancing any condition to the next one."""
    seeds, arms = study['design']['seeds'], study['arms']
    for target in study['blocks']:
        for index, seed in enumerate(seeds):
            order = arms[index % len(arms):]+arms[:index % len(arms)]
            for arm in order:
                yield {'arm': arm, 'seed': seed, 'target': target}
