"""Run fixed scientific workloads in resumable, bounded overnight sessions."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from benchmarks.artifacts import write_json
from benchmarks.confidence.runner import Budget, exclusive, read_canonical, require_idle_gpu
from run_benchmarks import ROOT, launch_in_wsl


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=('overnight', 'long'))
    p.add_argument('--root', help='Defaults to runs/novelty_allocation_v2/<study>')
    p.add_argument('--source', help='Verified supervised source; inferred from an existing study on resume')
    p.add_argument('--pilot-root', help='Defaults to the saved dependency or runs/novelty_allocation_v2/overnight')
    p.add_argument('--history', help='Defaults to the saved dependency or the completed warmstarted_12h study')
    p.add_argument('--rounds', type=int, help='Set only when creating a fresh study; defaults: 16 / 40')
    p.add_argument('--session-hours', type=float, default=12., help='Maximum active wall time for this invocation')
    p.add_argument('--total-hours', type=float, help='Persisted total allowance; defaults: 24 / 192. Increasing it adds time, not rounds.')
    p.add_argument('--allow-inconclusive-pilot', action='store_true',
        help='Explicitly record proceeding when the completed pilot shows no positive average learning-probe gain')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--report-only', action='store_true')
    mode.add_argument('--status', action='store_true')
    p.add_argument('--tier', default='paper_optimized', help=argparse.SUPPRESS)
    p.add_argument('--worker', choices=('prepare', 'replay', 'frozen', 'train', 'confirm'), help=argparse.SUPPRESS)
    p.add_argument('--arm', help=argparse.SUPPRESS)
    p.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    p.add_argument('--target', type=int, help=argparse.SUPPRESS)
    p.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    p.add_argument('--confirmation', action='store_true', help=argparse.SUPPRESS)
    return p


def qualification(root, draft):
    from benchmarks.confidence.protocol import verify_artifacts
    from benchmarks.nonstationary.forked.state import file_digest
    directory = root/'preparation'
    profile = json.loads((directory/'profile.json').read_text())
    replay = json.loads((directory/'replay.json').read_text())
    if (profile['identity'] != draft['identity'] or replay['identity'] != draft['identity']
            or not profile['passed'] or not replay['passed'] or not profile['fresh_optimizer']
            or not replay['execution_independent_of_probes']
            or profile['initial_weights_sha256'] != draft['initial_weights_sha256']
            or replay['profile_sha256'] != file_digest(directory/'profile.json')):
        raise ValueError('Native qualification does not match the frozen experiment')
    verify_artifacts(directory, profile['artifacts'])
    verify_artifacts(directory, replay['artifacts'])
    return profile


def definition_for(args, root):
    from .protocol import Design, preset, source_evidence, definition
    from benchmarks.confidence.protocol import digest
    from benchmarks.nonstationary.forked.state import file_digest
    saved_path = root/'definition.json'
    saved = read_canonical(saved_path) if saved_path.exists() else None
    stage = args.study or (saved['design']['stage'] if saved else 'overnight')
    if saved:
        design = Design.from_dict(saved['design'])
        if stage != design.stage or args.rounds is not None and args.rounds != design.rounds:
            raise ValueError('Scientific workload changed; resume without changing rounds or use a fresh root')
    else:
        design = preset(stage, args.rounds)
    source_path = Path(args.source or (saved['source']['root'] if saved else 'runs/alfworld_warmstart/baseline')).resolve()
    source = source_evidence(source_path)
    history_root = Path(args.history or (saved['history_root'] if saved else
                        'runs/confidence_curiosity/warmstarted_12h')).resolve()
    history_path = history_root/'experiment.json'
    history = read_canonical(history_path)
    pilot = None
    pilot_root = None
    dependencies = {str(history_path): file_digest(history_path)}
    if stage == 'long':
        pilot_root = Path(args.pilot_root or (saved['pilot_root'] if saved else
                          'runs/novelty_allocation_v2/overnight')).resolve()
        pilot_path = pilot_root/'definition.json'
        if not pilot_path.exists():
            raise ValueError('Create the overnight pilot first; its task panels must be excluded from confirmation design')
        pilot = read_canonical(pilot_path)
        if pilot.get('schema') != 2 or pilot['design'].get('protocol_version') != 2:
            raise ValueError('The allocation study needs its own v2 pilot; original action-study results cannot be substituted')
        if pilot['design']['stage'] != 'overnight' or pilot['source']['identity'] != source['identity']:
            raise ValueError('Pilot uses a different supervised initialization')
        dependencies[str(pilot_path)] = file_digest(pilot_path)
    result = definition(root, source, design, history, pilot)
    result.pop('identity')
    result['history_root'] = str(history_root)
    result['pilot_root'] = str(pilot_root) if pilot_root else None
    result['dependencies'] = dependencies
    result['identity'] = digest(result)
    if saved is not None and saved != result:
        committed = any((root/p).exists() for p in ('budget.json', 'preparation', 'branches', 'experiment.json'))
        if committed:
            raise ValueError('Frozen code, source, dependencies or task data changed; preserve this study and use a fresh root')
    write_json(saved_path, result)
    return result


def pilot_evidence(args, root, study):
    from benchmarks.confidence.protocol import verify_artifacts
    from benchmarks.nonstationary.forked.state import file_digest
    from .reporting import report
    pilot_root = Path(study['pilot_root']).resolve()
    complete = pilot_root/'complete.json'
    if not complete.exists():
        raise ValueError('The overnight pilot has not completed. Resume it first; the long study will not wait indefinitely.')
    pilot = read_canonical(pilot_root/'experiment.json')
    if pilot['definition_identity'] != study['pilot_definition_identity']:
        raise ValueError('Completed pilot differs from the one used to exclude task panels')
    marker = json.loads(complete.read_text())
    if marker['identity'] != pilot['identity']:
        raise ValueError('Pilot completion belongs to another experiment')
    verify_artifacts(pilot_root, marker['artifacts'])
    evidence_path = root/'pilot_qualification.json'
    if evidence_path.exists():
        evidence = json.loads(evidence_path.read_text())
        if evidence['identity'] != study['identity'] or evidence['pilot_complete_sha256'] != file_digest(complete):
            raise ValueError('Qualified pilot evidence changed')
        return evidence
    result = report(pilot_root, pilot, verify=True)
    learning = result['readiness']['learning_signal_observed']
    if not learning and not args.allow_inconclusive_pilot:
        raise ValueError('Pilot completed but its learning screen was inconclusive. Review its report; '
                         '--allow-inconclusive-pilot explicitly records proceeding with this limitation.')
    evidence = {'identity': study['identity'], 'pilot_identity': pilot['identity'],
        'pilot_complete_sha256': file_digest(complete), 'readiness': result['readiness'],
        'inconclusive_override': not learning and args.allow_inconclusive_pilot}
    write_json(evidence_path, evidence)
    return evidence


def worker(args, root):
    from .protocol import verify_sources
    from .storage import SessionFinished
    study = read_canonical(root/('definition.json' if args.worker in ('prepare', 'replay') else 'experiment.json'))
    verify_sources(study)
    log = worker_log(root, args.worker, args.arm, args.seed, args.confirmation)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', buffering=1) as output:
        os.dup2(output.fileno(), 1)
        os.dup2(output.fileno(), 2)
        try:
            if args.worker == 'prepare':
                from .calibration import calibrate
                calibrate(root, study, args.deadline)
            elif args.worker == 'replay':
                from .calibration import replay
                replay(root, study, args.deadline)
            elif args.worker == 'frozen':
                from .engine import frozen_baseline
                frozen_baseline(root, study, confirmation=args.confirmation, deadline=args.deadline)
            elif args.worker == 'train':
                from .engine import train_branch
                train_branch(root, study, args.arm, args.seed, args.target, args.deadline)
            else:
                from .engine import confirm_branch
                confirm_branch(root, study, args.arm, args.seed, args.deadline)
        except SessionFinished as stopped:
            print(f'Session stopped at a committed work boundary: {stopped}', flush=True)
            return 75
        except Exception as error:
            write_json(log.with_suffix('.failure.json'), {'identity': study['identity'],
                'kind': type(error).__name__, 'message': str(error), 'log': str(log)})
            raise
    return 0


def worker_log(root, kind, arm=None, seed=None, confirmation=False):
    name = f'{kind}_{arm}_s{seed}' if arm else kind+('_confirmation' if confirmation else '')
    return root/'logs'/f'{name}.log'


def run_worker(root, kind, deadline, *, arm=None, seed=None, target=None, confirmation=False):
    from benchmarks.process import run_process
    from .storage import SessionFinished, require_time
    require_time(deadline, 240.)
    log = worker_log(root, kind, arm, seed, confirmation)
    command = [sys.executable, '-u', 'run_allocation_study.py', '--root', str(root), '--worker', kind,
               '--deadline', str(deadline)]
    for key, value in (('arm', arm), ('seed', seed), ('target', target)):
        if value is not None:
            command.extend(['--'+key, str(value)])
    if confirmation:
        command.append('--confirmation')
    print(f'Running {kind} {arm or ""} {seed if seed is not None else ""}; log: {log}', flush=True)
    started = time.time()
    try:
        run_process(command, timeout=max(0., deadline-time.monotonic()))
    except subprocess.CalledProcessError as error:
        if error.returncode == 75:
            raise SessionFinished('Worker saved its latest complete work unit') from error
        failure = log.with_suffix('.failure.json')
        if failure.exists() and failure.stat().st_mtime >= started:
            detail = json.loads(failure.read_text())
            raise RuntimeError(f'{detail["kind"]}: {detail["message"]}. Log: {log}') from error
        raise RuntimeError(f'Worker exited with status {error.returncode}. Log: {log}') from error


def allowance(root, draft, requested):
    path = root/'allowance.json'
    old = json.loads(path.read_text()) if path.exists() else None
    if old and old['definition_identity'] != draft['identity']:
        raise ValueError('Compute allowance belongs to a different study')
    hours = requested if requested is not None else old['total_hours'] if old else (
        24. if draft['design']['stage'] == 'overnight' else 192.)
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError('Total active-time allowance must be finite and positive')
    data = {'definition_identity': draft['identity'], 'total_hours': hours,
            'note': 'This can change on resume; methods, seeds, rounds and task panels cannot.'}
    write_json(path, data)
    return hours


def training_job_done(root, study, job):
    from .engine import directory_for
    directory = directory_for(root, job['arm'], job['seed'])
    if (directory/'trained.json').exists():
        return True
    markers = sorted((directory/'snapshots').glob('u*/state.json'))
    if not markers:
        return False
    iteration = json.loads(markers[-1].read_text())['post_update']
    if iteration < job['target']:
        return False
    if iteration in study['checkpoints'][1:]:
        base = directory/'evaluations'/f'u{iteration:04d}'
        if not (base/'development_t1/cell.json').exists():
            return False
        if iteration == study['design']['rounds']:
            if not (base/'train_probe_t1/cell.json').exists():
                return False
            return False  # Worker must publish the training completion transaction.
    return True


def baseline_done(root, study, *, confirmation=False):
    if confirmation:
        return all((root/'frozen'/f'confirmation_t{t}'/'cell.json').exists() for t in (1., .4))
    return (all((root/'frozen'/f'development_t{t}'/'cell.json').exists() for t in (1., .4))
            and all((root/'frozen'/f'train_probe_s{s}'/'cell.json').exists() for s in study['design']['seeds']))


def finish(root, study):
    from benchmarks.nonstationary.forked.state import artifact_manifest, file_digest
    from .reporting import report
    result = report(root, study, verify=True)
    if not result['complete']:
        raise RuntimeError('Fixed cohort is incomplete')
    paths = [root/'definition.json', root/'experiment.json', root/'preparation/profile.json', root/'preparation/replay.json']
    if (root/'pilot_qualification.json').exists():
        paths.append(root/'pilot_qualification.json')
    if (root/'training_complete.json').exists():
        paths.append(root/'training_complete.json')
    paths.extend(root/'branches'/f'{a}_s{s}'/'complete.json' for s in study['design']['seeds'] for a in study['arms'])
    artifacts = {p.relative_to(root).as_posix(): file_digest(p) for p in paths}
    artifacts.update({f'frozen/{k}': v for k, v in artifact_manifest(root/'frozen').items()})
    write_json(root/'complete.json', {'identity': study['identity'], 'artifacts': artifacts})
    return result


def run(args, root):
    from benchmarks.confidence.protocol import digest, verify_artifacts
    from benchmarks.nonstationary.forked.state import file_digest
    from .protocol import jobs, verify_sources
    from .storage import SessionFinished, require_time
    from .reporting import report
    draft = definition_for(args, root)
    if args.plan_only:
        print(json.dumps({'status': 'design_only', 'identity': draft['identity'], 'design': draft['design'],
            'arms': draft['arms'], 'checkpoints': draft['checkpoints'],
            'note': 'The scientific workload is fixed; native preparation will forecast its cost without shortening it.'}, indent=2))
        return 0
    total_hours = allowance(root, draft, args.total_hours)
    if (root/'complete.json').exists():
        marker = json.loads((root/'complete.json').read_text())
        study = read_canonical(root/'experiment.json')
        if marker['identity'] != study['identity']:
            raise ValueError('Completion belongs to a different study')
        verify_artifacts(root, marker['artifacts'])
        report(root, study, verify=True)
        print(f'Already complete. Results: {root/"results/report.md"}', flush=True)
        return 0
    status = {'status': 'preflight', 'definition_identity': draft['identity']}
    started = time.monotonic()
    session_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    try:
        write_json(root/'system_run.json', status)
        verify_sources(draft)
        if draft['design']['stage'] == 'long':
            pilot_evidence(args, root, draft)
        require_idle_gpu()
        if shutil.disk_usage(root).free < 30*2**30:
            raise RuntimeError('Reserve 30 GiB for bounded full-state checkpoints, scientific adapters and raw audits')
        with Budget(root/'budget.json', draft['identity'], total_hours) as budget:
            deadline = started+min(args.session_hours*3600, budget.remaining)
            status['session_deadline_monotonic'] = deadline
            print(f'Compute used: {budget.spent/3600:.2f}/{total_hours:.2f} hours; '
                  f'this session: up to {args.session_hours:.2f} hours. '
                  f'Fixed workload: {draft["design"]["rounds"]} rounds per condition.', flush=True)
            require_time(deadline, 300.)
            if not (root/'preparation/profile.json').exists():
                status['status'] = 'preparing';write_json(root/'system_run.json', status)
                run_worker(root, 'prepare', deadline)
            if not (root/'preparation/replay.json').exists():
                status['status'] = 'replay_check';write_json(root/'system_run.json', status)
                run_worker(root, 'replay', deadline)
            profile = qualification(root, draft)
            if (root/'experiment.json').exists():
                study = read_canonical(root/'experiment.json')
                if (study['definition_identity'] != draft['identity']
                        or study['profile_sha256'] != file_digest(root/'preparation/profile.json')
                        or study['replay_sha256'] != file_digest(root/'preparation/replay.json')):
                    raise ValueError('Frozen qualification evidence changed')
            else:
                from .calibration import forecast
                verify_sources(draft)
                study = {**{k: v for k, v in draft.items() if k != 'identity'},
                    'definition_identity': draft['identity'], 'runtime': profile['runtime'],
                    'profile_sha256': file_digest(root/'preparation/profile.json'),
                    'replay_sha256': file_digest(root/'preparation/replay.json'), 'forecast': forecast(draft, profile)}
                study['identity'] = digest(study)
                write_json(root/'experiment.json', study)
            print(json.dumps(study['forecast'], indent=2), flush=True)
            if args.prepare_only:
                status['status'] = 'prepared'
                return 0
            if not baseline_done(root, study):
                status['status'] = 'frozen_baseline';write_json(root/'system_run.json', status)
                run_worker(root, 'frozen', deadline)
            for job in jobs(study):
                if training_job_done(root, study, job):
                    continue
                require_time(deadline, study['forecast']['round_reserve_seconds']+profile['startup_seconds']+30.)
                status.update(status='training', current=job)
                write_json(root/'system_run.json', status)
                run_worker(root, 'train', deadline, **job)
                report(root, study, verify=False, plot=False)
            if draft['design']['stage'] == 'long':
                if not baseline_done(root, study, confirmation=True):
                    status['status'] = 'frozen_confirmation';write_json(root/'system_run.json', status)
                    run_worker(root, 'frozen', deadline, confirmation=True)
                for seed in study['design']['seeds']:
                    for arm in study['arms']:
                        directory = root/'branches'/f'{arm}_s{seed}'
                        if (directory/'complete.json').exists():
                            continue
                        status.update(status='confirmation', current={'seed': seed, 'arm': arm})
                        write_json(root/'system_run.json', status)
                        run_worker(root, 'confirm', deadline, seed=seed, arm=arm)
                        report(root, study, verify=False, plot=False)
            finish(root, study)
            status['status'] = 'complete'
            print(f'Completed all fixed conditions. Results: {root/"results/report.md"}', flush=True)
            return 0
    except (SessionFinished, KeyboardInterrupt, subprocess.TimeoutExpired) as stopped:
        status.update(status='session_finished', reason=type(stopped).__name__)
        print('Session stopped. Committed rounds and evaluation chunks are saved. '
              'Run the same command next night; increase --total-hours only if the total allowance is exhausted.', flush=True)
        return 0
    except Exception as error:
        status.update(status='failed', error=str(error))
        raise
    finally:
        if (root/'budget.json').exists():
            status['spent_seconds'] = json.loads((root/'budget.json').read_text())['spent_seconds']
        status['session_seconds'] = time.monotonic()-started
        write_json(root/'system_run.json', status)
        write_json(root/'sessions'/f'{session_id}.json', status)
        if (root/'experiment.json').exists() and status['status'] != 'complete':
            report(root, read_canonical(root/'experiment.json'), verify=False, plot=False)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == 'nt':
        from benchmarks.nonstationary.adaptation_diagnostic import ac_connected
        from run_adaptation_diagnostic import linux_path
        readonly = any(v in argv for v in ('--plan-only', '--report-only', '--status', '--help', '-h'))
        if not readonly and not ac_connected():
            raise RuntimeError('Connect AC power before running the GPU study')
        paths = ('--root', '--source', '--pilot-root', '--history')
        for i, value in enumerate(argv):
            if i and argv[i-1] in paths and len(value) > 1 and value[1] == ':':
                argv[i] = linux_path(Path(value).resolve())
            elif any(value.startswith(p+'=') for p in paths):
                name, argument = value.split('=', 1)
                if len(argument) > 1 and argument[1] == ':':
                    argv[i] = name+'='+linux_path(Path(argument).resolve())
        return launch_in_wsl(['--tier', 'paper_optimized', *argv], entrypoint='run_allocation_study.py')
    os.chdir(ROOT)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('PYTHONHASHSEED', '0')
    args = parser().parse_args(argv)
    if not math.isfinite(args.session_hours) or args.session_hours <= 0:
        raise ValueError('Session hours must be finite and positive')
    root = Path(args.root or f'runs/novelty_allocation_v2/{args.study or "overnight"}').resolve()
    if args.worker:
        return worker(args, root)
    if args.status:
        print(json.dumps({p.stem: json.loads(p.read_text()) for p in
            (root/'system_run.json', root/'budget.json', root/'allowance.json') if p.exists()}, indent=2))
        return 0
    if args.report_only:
        if not (root/'experiment.json').exists():
            print('Native preparation is not complete; no method results exist yet.')
            return 0
        from .reporting import report
        report(root, read_canonical(root/'experiment.json'), verify=True)
        print(f'Results: {root/"results/report.md"}')
        return 0
    with exclusive(root):
        def interrupted(*_):
            raise KeyboardInterrupt()
        previous = signal.signal(signal.SIGTERM, interrupted)
        try:
            return run(args, root)
        finally:
            signal.signal(signal.SIGTERM, previous)
