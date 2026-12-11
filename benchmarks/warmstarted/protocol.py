"""Warm-start provenance, predeclared task panels and native timing allocation."""
from dataclasses import replace
import json
import math
from pathlib import Path

from benchmarks.confidence.protocol import ARMS, Protocol, digest, verify_artifacts

HARDWARE = {'reference': {'micro_batch_size': 2, 'score_batch_size': 2, 'micro_batch_tokens': 2560},
            'expanded': {'micro_batch_size': 8, 'score_batch_size': 8, 'micro_batch_tokens': 4096}}
TRAINING_EPISODES = 4


def source_evidence(source):
    from benchmarks.confidence.runner import read_canonical
    from benchmarks.nonstationary.forked.state import file_digest
    from empg.config import adapter_fingerprint
    source = Path(source).resolve()
    original = read_canonical(source/'experiment.json')
    marker = json.loads((source/'complete.json').read_text())
    if marker['identity'] != original['identity']:
        raise ValueError('Warm-start completion belongs to another experiment')
    verify_artifacts(source, marker['artifacts'])
    # Recompute readiness from the saved public evaluation data, not a stale flag.
    from benchmarks.warmstart.reporting import report
    result = report(source, original)
    if not result['complete'] or result['readiness'] == 'not_yet_usable':
        raise ValueError('A completed, usable training-only warm-start is required')
    runtime = json.loads((source/'execution.json').read_text())['runtime']
    checkpoint = source/'training/snapshots'/f"u{marker['optimizer_steps']:04d}"/'state.json'
    weights = json.loads(checkpoint.read_text())['weights_sha256']
    files = {p.relative_to(source).as_posix(): file_digest(p) for p in
        (source/'complete.json', source/'experiment.json', source/'execution.json', checkpoint)}
    return {'root': str(source), 'identity': original['identity'], 'files': files,
        'adapter': str(source/'adapter'), 'adapter_sha256': adapter_fingerprint(source/'adapter'),
        'weights_sha256': weights, 'model_runtime': runtime,
        'supervised_tasks': original['tasks']['train'],
        'previous_development_tasks': original['tasks']['development'],
        'development_success': result['after']['development_success']}


def config(root, source, arm, seed, updates, hardware='reference'):
    from benchmarks.confidence.protocol import arm_config
    if hardware not in HARDWARE:
        raise ValueError('Unknown frozen hardware configuration')
    cfg = arm_config(arm, root, seed, updates)
    return replace(cfg, policy=replace(cfg.policy, **HARDWARE[hardware]),
        train=replace(cfg.train, games_per_iter=1, initial_adapter=source['adapter'],
                      initial_adapter_sha256=source['adapter_sha256']))


def code_manifest():
    from benchmarks.confidence.protocol import code_manifest as shared
    from benchmarks.nonstationary.forked.state import file_digest
    root = Path(__file__).resolve().parents[2]
    result = shared()
    paths = [*sorted((root/'benchmarks/warmstarted').glob('*.py')),
             root/'run_warmstarted_curiosity.py', root/'benchmarks/warmstart/reporting.py',
             root/'benchmarks/warmstart/data.py']
    result['files'].update({p.relative_to(root).as_posix(): file_digest(p) for p in paths})
    return result


def definition(root, source, protocol):
    from benchmarks.evaluate import select_tasks
    from empg.config import config_dict
    from empg.envs.base import make_benchmark
    from benchmarks.nonstationary.forked.state import file_digest
    protocol.validate()
    cfg = config(root, source, ARMS[0], protocol.seeds[0], protocol.min_updates)
    benchmark = make_benchmark(cfg.benchmark, **cfg.env)
    tasks = {}
    try:
        available = [t for t in benchmark.tasks('train') if t not in set(source['supervised_tasks'])]
        # One calibration game per task type, fixed before policy outcomes.
        tasks['calibration_train'] = select_tasks(available, benchmark,
            replace(cfg.eval, max_tasks=6, selection_seed=protocol.selection_seed+10))
        available = [t for t in available if t not in set(tasks['calibration_train'])]
        tasks['train'] = select_tasks(available, benchmark,
            replace(cfg.eval, max_tasks=protocol.train_tasks, selection_seed=protocol.selection_seed))
        development = [t for t in benchmark.tasks('valid_seen')
                       if t not in set(source['previous_development_tasks'])]
        tasks['development'] = select_tasks(development, benchmark,
            replace(cfg.eval, max_tasks=protocol.development_tasks, selection_seed=protocol.selection_seed+1))
        development = [t for t in development if t not in set(tasks['development'])]
        tasks['calibration'] = select_tasks(development, benchmark,
            replace(cfg.eval, max_tasks=12, selection_seed=protocol.selection_seed+2))
        tasks['confirmation'] = select_tasks(benchmark.tasks('valid_unseen'), benchmark,
            replace(cfg.eval, max_tasks=protocol.confirmation_tasks, selection_seed=protocol.selection_seed+3))
        expected = {'train': protocol.train_tasks, 'calibration_train': 6,
                    'development': protocol.development_tasks, 'calibration': 12,
                    'confirmation': protocol.confirmation_tasks}
        if any(len(tasks[name]) != count for name, count in expected.items()):
            raise ValueError('Insufficient tasks for the fixed warm-started panels')
        if len({benchmark.task_type(t) for t in tasks['calibration_train']}) != 6:
            raise ValueError('Native calibration must cover every task type')
    finally:
        benchmark.close()
    all_tasks = [t for panel in tasks.values() for t in panel]
    if len(set(all_tasks)) != len(all_tasks):
        raise ValueError('Predeclared task panels overlap')
    files = [p for t in all_tasks for p in (Path(t), Path(t).parent/'traj_data.json')]
    result = {'schema': 1, 'source': source, 'protocol': protocol.to_dict(), 'arms': list(ARMS),
        'tasks': tasks, 'task_files': {str(p): file_digest(p) for p in files}, 'code': code_manifest(),
        'prototype_configs': {a: config_dict(config(root, source, a, protocol.seeds[0], protocol.min_updates)) for a in ARMS},
        'hardware_candidates': HARDWARE,
        'primary': 'Paired seed difference in development success AUC: uncertainty-gated minus matched-budget curiosity.',
        'secondary': ['Uncertainty-gated minus EMPG', 'Constant curiosity minus EMPG',
                      'Uncertainty-gated minus constant curiosity', 'Final unseen success at temperatures 1.0 and 0.4'],
        'additional_contrasts': [['empg_cur_uncertain', 'empg_cur_constant', 'secondary']],
        'calibration': 'Six fixed training games cover all six task types, with four sibling episodes per game as in main training. Microbatch candidates use identical rollouts and restored full states. Select by native throughput subject to memory and numerical checks, never relative method success.',
        'initialization': 'Same verified supervised adapter for every condition; fresh Adam and independently seeded training streams. Supervised optimizer moments are not reused.',
        'reference_policy': 'initial_adapter',
        'scope': 'Stationary ALFWorld exploratory three-seed study; no non-stationary efficacy claim.'}
    result['identity'] = digest(result)
    return result


def allocate(protocol, profile, spent):
    """Charge full action horizons; separately price the small final eval tail."""
    protocol.validate()
    rates = profile['rates']
    if any(not math.isfinite(v) or v <= 0 for v in rates.values()) or not math.isfinite(spent) or spent < 0:
        raise ValueError('Invalid native timing evidence')
    jobs, margin = len(ARMS)*len(protocol.seeds), protocol.timing_margin
    startup = max(profile['startup_seconds'], 30.)*margin
    round_cost = (TRAINING_EPISODES*50*(rates['rollout_per_action']+rates['update_per_action'])+profile['checkpoint_seconds'])*margin
    bulk, tail = rates['eval_bulk_per_action']*margin, rates['eval_tail_per_action']*margin
    def evaluation(count):
        full, leftover = divmod(count, 16)
        # The 12-task probe conservatively prices full 16-task chunks too.
        return full*16*50*bulk + leftover*50*(tail if leftover <= 2 else bulk)
    fixed = (jobs*2*startup + len(protocol.seeds)*evaluation(protocol.development_tasks)
             + jobs*(2*evaluation(protocol.development_tasks)+2*evaluation(protocol.confirmation_tasks)))
    usable = protocol.hours*3600*(1-protocol.completion_reserve)-spent
    feasible = [u for u in range(protocol.min_updates, protocol.max_updates+1, 2) if fixed+jobs*u*round_cost <= usable]
    minimum = spent+fixed+jobs*protocol.min_updates*round_cost
    if not feasible:
        raise RuntimeError(f'Minimum balanced workload forecasts {minimum/3600:.2f} hours including preparation; '
                           'it cannot fit this cap. Preserve the evidence and explicitly redesign in a fresh root.')
    updates = max(feasible)
    return {'updates': updates, 'checkpoints': [0, updates//2, updates],
        'round_seconds_with_margin': round_cost, 'fixed_seconds_with_margin': fixed,
        'predicted_remaining_seconds': fixed+jobs*updates*round_cost,
        'predicted_total_seconds': spent+fixed+jobs*updates*round_cost,
        'hard_limit_seconds': protocol.hours*3600, 'optimizer_steps_per_arm_seed': 2*updates,
        'training_episodes_per_round': TRAINING_EPISODES,
        'training_episodes_per_arm_seed': TRAINING_EPISODES*updates,
        'forecast': 'Full 50-action training/evaluation horizons, measured native rates, timing margin and completion reserve. Response-length growth can still increase cost; this is not a duration guarantee.'}
