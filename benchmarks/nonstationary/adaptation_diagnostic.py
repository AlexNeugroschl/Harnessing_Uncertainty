"""A fixed-cohort learnability diagnostic; never selects on final-test results.

Restore each original baseline-only full state, replay the eight-round control,
then continue to 32 rounds. Evaluate identical weights on train/development
layouts at both sampling temperatures. This does not test a curiosity benefit.
"""
from dataclasses import replace
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time

from benchmarks.artifacts import write_json
from benchmarks.process import run_process
from run_benchmarks import ROOT, launch_in_wsl
from .forked.protocol import Protocol, code_digest, config, fingerprint, fork_identity, post_config


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='runs/nonstationary/fork_12h')
    p.add_argument('--root', default='runs/nonstationary/adaptation_diagnostic')
    p.add_argument('--updates', type=int, default=32)
    p.add_argument('--hours', type=float, default=6.)
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--report-only', action='store_true')
    p.add_argument('--worker-seed', type=int, help=argparse.SUPPRESS)
    p.add_argument('--tier', default='novelgym_fork', help=argparse.SUPPRESS)
    return p


def ac_connected():
    """Windows power status; no elevated privileges or settings changes."""
    status = ctypes.create_string_buffer(12)
    if not ctypes.windll.kernel32.GetSystemPowerStatus(status):
        raise RuntimeError('Unable to read AC power status')
    return status.raw[0] == 1


def checkpoints(updates):
    return sorted({0, 8, 16, 24, updates} & set(range(updates + 1)))


def definition(args):
    from .forked.state import file_digest, verify_complete
    from .forked.runner import load_definition, parser as source_parser, verify_plan
    if type(args.updates) is not int or args.updates < 16 or not math.isfinite(args.hours) or args.hours <= 0:
        raise ValueError('The extended diagnostic requires at least sixteen rounds and a positive time limit')
    source = Path(args.source).resolve()
    _, original = load_definition(source, source_parser().parse_args(['--root', str(source)]))
    plan = verify_plan(source, original)
    protocol = Protocol.from_dict(plan['protocol'])
    if plan['workload']['updates'] != 8:
        raise ValueError('This diagnostic requires the completed eight-round study as its control')
    evidence = {str(p.relative_to(source)): file_digest(p) for p in
                [source/'plan.json', *[source/'prefixes'/f's{s}'/'state.json' for s in protocol.seeds]]}
    for seed in protocol.seeds:
        branch = source/'branches'/f'switch_none_s{seed}'
        verify_complete(branch, plan['identity'], 8)
        evidence[f'branches/switch_none_s{seed}/metrics.jsonl'] = file_digest(branch/'metrics.jsonl')
        evidence[f'branches/switch_none_s{seed}/complete.json'] = file_digest(branch/'complete.json')
    own_code = {str(p.relative_to(ROOT)): file_digest(p) for p in
                [Path(__file__).resolve(), ROOT/'run_adaptation_diagnostic.py']}
    result = {'schema': 1, 'source': str(source), 'source_identity': plan['identity'],
              'source_evidence': evidence, 'source_execution_sha256': code_digest(),
              'code': own_code, 'protocol': protocol.to_dict(), 'updates': args.updates,
              'hours': args.hours, 'checkpoints': checkpoints(args.updates),
              'temperatures': [.4, 1.], 'splits': ['train', 'valid_seen'],
              'runtime_memory_tolerance_mib': 64,
              'treatment': 'none', 'evaluation_tasks': protocol.probe_tasks,
              'sampling_seeds': list(protocol.probe_seeds),
              'interpretation': 'Fixed three-seed diagnostic of duration, sampling temperature and layout generalization; no held-out final tasks and no curiosity selection.'}
    result['identity'] = fingerprint(result)
    return result, plan


def load_definition(root, args):
    result, plan = definition(args)
    path = root/'experiment.json'
    if path.exists() and json.loads(path.read_text()) != result:
        raise ValueError('Diagnostic source, code or parameters changed; use a fresh root')
    return result, plan


def snapshot_identity(experiment, seed):
    return fingerprint({'diagnostic': experiment['identity'], 'seed': seed})


def check_runtime(expected, current, memory_tolerance_mib=64):
    """WSL's reported capacity varies slightly with Windows GPU reservations.

    Preserve exact device/model/library/numerical settings; allow only a bounded
    allocation-budget difference, recorded separately from the replay checks.
    """
    old, new = dict(expected), dict(current)
    previous_memory, current_memory = old.pop('vram_bytes'), new.pop('vram_bytes')
    delta = current_memory-previous_memory
    if old != new or abs(delta) > memory_tolerance_mib*2**20:
        raise ValueError('GPU, model, libraries or numerical configuration differ from the original study')
    return {'original': expected, 'current': current, 'vram_delta_bytes': delta,
            'memory_tolerance_mib': memory_tolerance_mib}


def latest_snapshot(directory, identity):
    from .forked.state import load_state
    committed = sorted((directory/'snapshots').glob('u*/state.json'))
    if not committed:
        return None
    path = committed[-1].with_suffix('.pt')
    state, marker = load_state(path, identity)
    if marker['post_update'] != int(path.parent.name[1:]):
        raise ValueError('Snapshot update and directory disagree')
    return state, marker


def prune_snapshots(directory, keep, identity):
    """Keep evaluation checkpoints and the latest commit; bound disk use."""
    base = (directory/'snapshots').resolve()
    for marker_path in base.glob('u*/state.json'):
        marker = json.loads(marker_path.read_text())
        if marker['identity'] != identity:
            raise ValueError('Unexpected checkpoint ownership while pruning')
        if marker['post_update'] in keep:
            continue
        candidate = marker_path.parent
        if candidate.is_symlink() or not candidate.resolve().is_relative_to(base):
            raise ValueError('Checkpoint pruning escaped the diagnostic directory')
        shutil.rmtree(candidate)


def assert_control_replay(row, original):
    for key in ('trajectory_sha256', 'tasks', 'rollout_seed', 'pg_loss', 'kl', 'adv_std', 'grad_norm'):
        if row[key] != original[key]:
            raise RuntimeError(f'Eight-round control replay differs in {key}; diagnostic cannot be interpreted')


def assert_checkpoint_replay(state, original):
    from .forked.state import object_digest
    for field, key in [('weights', 'final_weights_sha256'), ('optimizer', 'final_optimizer_sha256')]:
        if object_digest(state[field]) != original[key]:
            raise RuntimeError(f'Eight-round checkpoint replay differs in {field}')


def temperature_panel(policy, cfg, protocol, split, temperature):
    """Same task selection and independent sampling streams in every cell."""
    from benchmarks.evaluate import evaluate
    import numpy as np
    repeats = []
    with policy.generation():
        for seed in protocol.probe_seeds:
            ec = replace(cfg.eval, split=split, max_tasks=protocol.probe_tasks,
                         temperature=temperature, sampling_seed=seed, selection_seed=17)
            score, _ = evaluate(policy, replace(cfg, eval=ec), regime='novelty')
            repeats.append(score)
    tasks = [r['task'] for r in repeats[0]['per_task']]
    if any([r['task'] for r in repeat['per_task']] != tasks for repeat in repeats):
        raise RuntimeError('Temperature panel sampling streams use different tasks')
    return {'split': split, 'temperature': temperature, 'tasks': tasks,
            'success': float(np.mean([r['all'] for r in repeats])),
            'env_return': float(np.mean([r['env_return'] for r in repeats])),
            'repeats': repeats}


def evaluate_snapshot(engine, state, cfg, protocol, experiment, directory, post):
    from .forked.state import capture, restore, object_digest
    destination = directory/'evaluations'/f'u{post:04d}.json'
    if destination.exists():
        existing = json.loads(destination.read_text())
        if (existing['identity'] != experiment['identity'] or existing['post_update'] != post
                or existing['state_sha256'] != object_digest(state)):
            raise ValueError('Evaluation belongs to a different diagnostic checkpoint')
        return existing
    restore(state, engine.policy, engine.optimizer, engine.task_rng, engine.update_rng)
    before = capture(engine.policy, engine.optimizer, engine.task_rng, engine.update_rng, state['history'])
    signature = object_digest(before)
    try:
        cells = []
        for split in experiment['splits']:
            for temperature in experiment['temperatures']:
                restore(before, engine.policy, engine.optimizer, engine.task_rng, engine.update_rng)
                cells.append(temperature_panel(engine.policy, cfg, protocol, split, temperature))
    finally:
        # Observer evaluation cannot alter subsequent learning or random streams.
        restore(before, engine.policy, engine.optimizer, engine.task_rng, engine.update_rng)
    after = capture(engine.policy, engine.optimizer, engine.task_rng, engine.update_rng, state['history'])
    if object_digest(after) != signature:
        raise RuntimeError('Diagnostic evaluation changed full training state')
    for split in experiment['splits']:
        panels = [c for c in cells if c['split'] == split]
        if any(c['tasks'] != panels[0]['tasks'] for c in panels):
            raise RuntimeError('Temperature comparison used different task panels')
    record = {'identity': experiment['identity'], 'seed': cfg.seed, 'post_update': post,
              'optimizer_steps': post*protocol.optimizer_steps, 'state_sha256': signature, 'cells': cells}
    engine.policy.save(str(directory/'adapters'/f'u{post:04d}'))
    write_json(destination, record)  # Publish only after the adapter export completes.
    return record


def verify_completed(directory, experiment):
    from .forked.state import file_digest
    marker = json.loads((directory/'complete.json').read_text())
    if marker['identity'] != experiment['identity'] or marker['updates'] != experiment['updates']:
        raise ValueError('Completed pilot has different parameters')
    if any(not (directory/name).is_file() or file_digest(directory/name) != value
           for name, value in marker['artifacts'].items()):
        raise ValueError('Completed diagnostic evidence changed')
    return marker


def run_seed(root, experiment, plan, seed):
    from .forked.engine import Engine, setup_execution
    from .calibration import runtime_identity
    from .forked.state import artifact_manifest, capture, load_state, restore, save_state
    protocol = Protocol.from_dict(experiment['protocol'])
    directory = root/f's{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'complete.json').exists():
        return verify_completed(directory, experiment)
    setup_execution()
    cfg = post_config(config(protocol, plan['initial_adapter'], seed), protocol)
    execution = check_runtime(plan['post_runtime'], runtime_identity(cfg),
                              experiment['runtime_memory_tolerance_mib'])
    write_json(directory/'execution.json', execution)
    source = Path(experiment['source'])
    source_state, source_marker = load_state(source/'prefixes'/f's{seed}'/'state.pt',
                                            fork_identity(plan['identity'], seed))
    prefix_count = len(source_state['history'])
    cfg = replace(cfg, train=replace(cfg.train, iterations=prefix_count+experiment['updates']),
                  nonstationary=replace(cfg.nonstationary, schedule='switch', switch_iteration=prefix_count+1))
    cur = replace(cfg.advantage.curiosity, weight=0., boost='none')
    previous = latest_snapshot(directory, snapshot_identity(experiment, seed))
    state = previous[0] if previous else source_state
    post = previous[1]['post_update'] if previous else 0
    history = list(state['history'])
    if len(history) != prefix_count+post:
        raise ValueError('Checkpoint history and completed update count disagree')
    original = [json.loads(line) for line in
                (source/'branches'/f'switch_none_s{seed}'/'metrics.jsonl').read_text().splitlines()]
    original_marker = json.loads((source/'branches'/f'switch_none_s{seed}'/'complete.json').read_text())
    engine = Engine(cfg)
    try:
        restore(state, engine.policy, engine.optimizer, engine.task_rng, engine.update_rng)
        write_json(directory/'metrics.json', history[prefix_count:])
        if post in experiment['checkpoints']:
            evaluate_snapshot(engine, state, cfg, protocol, experiment, directory, post)
        for update in range(post+1, experiment['updates']+1):
            row = engine.step(prefix_count+update, 'novelty', cur)
            row['post_update'] = update
            if update <= 8:
                assert_control_replay(row, original[update-1])
            history.append(row)
            if update % 2 == 0 or update == experiment['updates']:
                state = capture(engine.policy, engine.optimizer, engine.task_rng, engine.update_rng, history)
                if update == 8:
                    assert_checkpoint_replay(state, original_marker)
                save_state(directory/'snapshots'/f'u{update:04d}'/'state.pt', state,
                           {'identity': snapshot_identity(experiment, seed), 'seed': seed, 'post_update': update,
                            'source_fork_sha256': source_marker['state_sha256']})
                prune_snapshots(directory, {*experiment['checkpoints'], update}, snapshot_identity(experiment, seed))
            write_json(directory/'metrics.json', history[prefix_count:])
            write_json(directory/'status.json', {'status': 'running', 'seed': seed, 'post_update': update,
                                                'train_success': row['success']})
            if update in experiment['checkpoints']:
                evaluate_snapshot(engine, state, cfg, protocol, experiment, directory, update)
        write_json(directory/'status.json', {'status': 'complete', 'seed': seed, 'post_update': experiment['updates']})
        marker = {'identity': experiment['identity'], 'seed': seed, 'updates': experiment['updates'],
                  'source_fork_sha256': source_marker['state_sha256'], 'first_eight_updates_reproduced': True,
                  'optimizer_steps': experiment['updates']*protocol.optimizer_steps,
                  'artifacts': artifact_manifest(directory)}
        write_json(directory/'complete.json', marker)
        return marker
    finally:
        engine.close()


def report(root, experiment):
    protocol = Protocol.from_dict(experiment['protocol'])
    records, completed = [], []
    for seed in protocol.seeds:
        directory = root/f's{seed}'
        if (directory/'complete.json').exists():
            verify_completed(directory, experiment)
            completed.append(seed)
        for path in sorted((directory/'evaluations').glob('u*.json')):
            evaluation = json.loads(path.read_text())
            for cell in evaluation['cells']:
                records.append({'seed': seed, 'post_update': evaluation['post_update'],
                                **{k: cell[k] for k in ('split', 'temperature', 'success', 'env_return')}})
    payload = {'identity': experiment['identity'], 'completed_seeds': completed,
               'expected_seeds': list(protocol.seeds), 'records': records,
               'interpretation': experiment['interpretation']}
    write_json(root/'results/summary.json', payload)
    return payload


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == 'nt':
        if '--report-only' not in argv and '--plan-only' not in argv and not ac_connected():
            raise RuntimeError('Connect AC power before starting the multi-hour diagnostic; --plan-only is available on battery')
        return launch_in_wsl(['--tier', 'novelgym_fork', *argv], entrypoint='run_adaptation_diagnostic.py')
    args = parser().parse_args(argv)
    os.chdir(ROOT)
    root = Path(args.root).resolve()
    experiment, plan = load_definition(root, args)
    if args.report_only:
        report(root, experiment)
        return 0
    write_json(root/'experiment.json', experiment)
    if args.plan_only:
        print(json.dumps(experiment, indent=2))
        return 0
    protocol = Protocol.from_dict(experiment['protocol'])
    if args.worker_seed is not None:
        if args.worker_seed not in protocol.seeds:
            raise ValueError('Worker seed is not in the fixed diagnostic cohort')
        run_seed(root, experiment, plan, args.worker_seed)
        return 0
    started = time.monotonic()
    status = {'status': 'running', 'identity': experiment['identity'], 'complete': False}
    try:
        for seed in protocol.seeds:
            status['seed'] = seed
            write_json(root/'system_run.json', status)
            command = [sys.executable, '-u', 'run_adaptation_diagnostic.py', '--source', experiment['source'],
                       '--root', str(root), '--updates', str(experiment['updates']), '--hours', str(args.hours),
                       '--worker-seed', str(seed)]
            run_process(command, timeout=max(0., args.hours*3600-(time.monotonic()-started)))
            report(root, experiment)
        status.update(status='complete', complete=True)
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        status['status'] = 'interrupted_or_deadline'
        return 124
    except BaseException as error:
        status.update(status='failed', error=str(error))
        raise
    finally:
        status['seconds'] = time.monotonic()-started
        write_json(root/'system_run.json', status)
        report(root, experiment)
    return 0
