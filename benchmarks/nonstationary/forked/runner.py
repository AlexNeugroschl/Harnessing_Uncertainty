"""Prepare, qualify and freeze a fresh twelve-hour study; never reuse final outcomes."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.artifacts import write_json
from run_benchmarks import ROOT, launch_in_wsl
from .protocol import Protocol, config, post_config, code_digest, fingerprint, branch_specs, branch_name, fit, fork_identity


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='runs/nonstationary/fork_12h')
    p.add_argument('--initial-adapter')
    p.add_argument('--prefix-source',help='reuse qualified baseline-only full states, with current-engine replay and producer provenance')
    p.add_argument('--reuse-profile',help='reuse a measured evaluation_shapes.json after checking current hardware, versions and configuration')
    p.add_argument('--hours',type=float)
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--minimum-updates',type=int)
    p.add_argument('--maximum-updates',type=int)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--estimate-only',action='store_true')
    p.add_argument('--report-only',action='store_true')
    p.add_argument('--worker',choices=['base_replay_a','base_replay_b','prefix','fork_replay','evaluation_shapes','branch'],help=argparse.SUPPRESS)
    p.add_argument('--worker-seed',type=int,help=argparse.SUPPRESS)
    p.add_argument('--worker-schedule',choices=['switch','stationary'],help=argparse.SUPPRESS)
    p.add_argument('--worker-treatment',choices=['none','constant','detected','dose_matched'],help=argparse.SUPPRESS)
    p.add_argument('--tier',default='novelgym_fork',help=argparse.SUPPRESS)
    return p


def definition(protocol,adapter,prefix_source=None,evaluation_profile=None):
    from empg.config import config_dict
    adapter = str(Path(adapter).resolve())
    cfg = config(protocol,adapter,protocol.seeds[0])
    result = {'protocol':protocol.to_dict(),'initial_adapter':str(Path(adapter).resolve()),
              'base_config':config_dict(cfg),'code_sha256':code_digest()}
    if prefix_source:
        from .state import file_digest
        source = Path(prefix_source).resolve()
        producer = json.loads((source/'experiment.json').read_text())
        if producer['identity']!=fingerprint({k:v for k,v in producer.items() if k!='identity'}):
            raise ValueError('source experiment definition no longer matches its recorded identity')
        if producer['base_config']!=result['base_config']:
            raise ValueError('source prefixes require the identical baseline configuration and initializer')
        for key in ('prefix_updates','maximum_prefix_updates','probe_tasks','probe_seeds',
                    'recovery_target','competence_return','competence_success','minimum_return_drop'):
            if producer['protocol'][key]!=result['protocol'][key]:
                raise ValueError(f'source prefix qualification differs: {key}')
        evidence = [source/'experiment.json',*[source/'prefixes'/f's{s}'/'state.json' for s in protocol.seeds]]
        if (source/'preparation/source_certificate.json').exists():
            evidence.append(source/'preparation/source_certificate.json')
        result['prefix_source'] = {'root':str(source),
            'evidence':{p.relative_to(source).as_posix():file_digest(p) for p in evidence}}
    if evaluation_profile:
        from .state import file_digest
        path = Path(evaluation_profile).resolve()
        result['evaluation_profile'] = {'path':str(path),'sha256':file_digest(path)}
    return result


def load_definition(root,args):
    path = root/'experiment.json'
    existing = json.loads(path.read_text()) if path.exists() else None
    protocol = Protocol.from_dict(existing['protocol']) if existing else Protocol()
    changes = {name:getattr(args,name) for name in ('hours','seeds','minimum_updates','maximum_updates')
               if getattr(args,name) is not None}
    if 'seeds' in changes:
        changes['seeds'] = tuple(changes['seeds'])
    protocol = replace(protocol,**changes)
    protocol.validate()
    adapter = args.initial_adapter or (existing['initial_adapter'] if existing else 'runs/audit/shift_v5_warmup_04/adapter')
    source = args.prefix_source or (existing.get('prefix_source',{}).get('root') if existing else None)
    profile = args.reuse_profile or (existing.get('evaluation_profile',{}).get('path') if existing else None)
    current = definition(protocol,adapter,source,profile)
    current['identity'] = fingerprint(current)
    if existing and existing!=current:
        raise ValueError('study code, configuration, checkpoint or protocol changed; use a fresh --root')
    return protocol,current


def phase(root,worker,*,seed=None,schedule=None,treatment=None,timeout=None):
    from benchmarks.process import run_process
    command = [sys.executable,'-u','run_novelgym_fork.py','--root',str(root),'--worker',worker]
    if seed is not None:
        command += ['--worker-seed',str(seed)]
    if schedule:
        command += ['--worker-schedule',schedule]
    if treatment:
        command += ['--worker-treatment',treatment]
    print('$',' '.join(command),flush=True)
    run_process(command,timeout=timeout)


def worker(root,args,protocol,experiment):
    from .engine import setup_execution, prefix, replay_worker, branch
    from benchmarks.nonstationary.calibration import runtime_identity
    setup_execution()
    seed = args.worker_seed if args.worker_seed is not None else protocol.seeds[0]
    if seed not in protocol.seeds:
        raise ValueError('worker seed is outside the fixed primary cohort')
    cfg = config(protocol,experiment['initial_adapter'],seed)
    runtime = runtime_identity(cfg)
    plan_path = root/'plan.json'
    if plan_path.exists():
        plan = verify_plan(root,experiment)
        if runtime!=plan['runtime']:
            raise ValueError('GPU hardware, model, library versions or numerical settings changed')
        if args.worker=='branch' and runtime_identity(post_config(cfg,protocol))!=plan['post_runtime']:
            raise ValueError('post-fork execution settings differ from the frozen study')
    if args.worker.startswith('base_replay'):
        destination = root/'preparation'/f'{args.worker}.json'
        result = replay_worker(cfg,protocol,destination)
        write_json(destination,{**result,'identity':experiment['identity'],'runtime':runtime})
    elif args.worker=='prefix':
        prefix(cfg,protocol,root,experiment['identity'],source=experiment.get('prefix_source',{}).get('root'))
    elif args.worker=='fork_replay':
        destination = root/'preparation/fork_replay.json'
        result = replay_worker(cfg,protocol,destination,
            root/'prefixes'/f's{seed}'/'state.pt',fork_identity(experiment['identity'],seed))
        write_json(destination,{**result,'identity':experiment['identity'],'runtime':runtime,
            'post_runtime':runtime_identity(post_config(cfg,protocol))})
    elif args.worker=='evaluation_shapes':
        from .profiling import evaluation_shapes
        result = evaluation_shapes(cfg,protocol,root,experiment['identity'])
        write_json(root/'preparation/evaluation_shapes.json',{**result,'passed':True,
            'identity':experiment['identity'],'runtime':runtime,
            'post_runtime':runtime_identity(post_config(cfg,protocol))})
    else:
        if not plan_path.exists():
            raise ValueError('branches require a frozen prepared plan')
        spec = {'seed':seed,'schedule':args.worker_schedule,'treatment':args.worker_treatment}
        if spec not in list(branch_specs(protocol)):
            raise ValueError('worker condition is not part of the frozen study')
        branch(cfg,protocol,root,experiment['identity'],spec,plan['workload']['updates'])
    return 0


def qualified(path,identity,*,memory=False):
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    return (data.get('passed') and data.get('identity')==identity and
            (not memory or len(data.get('memory_checks',[]))==2 and all(r['passed'] for r in data['memory_checks'])))


def prepare(root,protocol,experiment):
    from .state import load_state,file_digest
    identity = experiment['identity']
    prep = root/'preparation'
    # Reuse only baseline inference evidence with identical configuration/core
    # code. Current-engine panel replays and post-fork measurements still run.
    source_info = experiment.get('prefix_source')
    if source_info:
        from benchmarks.nonstationary.calibration import execution_fingerprint
        source = Path(source_info['root'])
        producer = json.loads((source/'experiment.json').read_text())
        for mode in ('base_replay_a','base_replay_b'):
            path = source/'preparation'/f'{mode}.json'
            destination = prep/f'{mode}.json'
            if not destination.exists() and qualified(path,producer['identity']):
                cached = json.loads(path.read_text())
                if cached['runtime']['execution_sha256']==execution_fingerprint():
                    write_json(destination,{**cached,'identity':identity,
                        'producer':{'identity':producer['identity'],'artifact_sha256':file_digest(path)},
                        'note':'Reused baseline-only inference evidence with identical base configuration and core execution hash; current-engine prefix panels and full post-fork updates are rechecked.'})
    for mode in ('base_replay_a','base_replay_b'):
        if not qualified(prep/f'{mode}.json',identity):
            phase(root,mode,timeout=1200)
    a,b = [json.loads((prep/f'{mode}.json').read_text()) for mode in ('base_replay_a','base_replay_b')]
    if a['passes']!=b['passes'] or a['initial_weights_sha256']!=b['initial_weights_sha256'] or a['runtime']!=b['runtime']:
        raise RuntimeError('fresh-process replay failed; no training or long study is authorized by this preparation')
    from .evidence import reuse_qualification
    reuse_qualification(root,protocol,experiment)
    for seed in protocol.seeds:
        state_path = root/'prefixes'/f's{seed}'/'state.pt'
        if state_path.with_suffix('.json').exists():
            load_state(state_path,fork_identity(identity,seed))
        else:
            phase(root,'prefix',seed=seed,timeout=2400)
    replay = prep/'fork_replay.json'
    if not qualified(replay,identity,memory=True):
        phase(root,'fork_replay',seed=protocol.seeds[0],timeout=2400)
    result = json.loads(replay.read_text())
    if result['runtime']!=a['runtime']:
        raise ValueError('preparation hardware or numerical settings changed')
    profile_path = prep/'evaluation_shapes.json'
    if not profile_path.exists() and experiment.get('evaluation_profile'):
        from benchmarks.nonstationary.calibration import runtime_identity
        profile_source = experiment['evaluation_profile']
        if file_digest(profile_source['path'])!=profile_source['sha256']:
            raise ValueError('measured evaluation profile changed')
        cached = json.loads(Path(profile_source['path']).read_text())
        current_cfg = config(protocol,experiment['initial_adapter'],protocol.seeds[0])
        if (not cached.get('passed') or cached['runtime']!=runtime_identity(current_cfg)
                or cached['post_runtime']!=runtime_identity(post_config(current_cfg,protocol))):
            raise ValueError('measured evaluation profile does not match current hardware, versions or configuration')
        write_json(profile_path,{**cached,'identity':identity,
            'producer':{'identity':cached['identity'],'artifact_sha256':profile_source['sha256']},
            'note':'Explicitly reused measured development batch-shape timings after checking current runtime and configuration.'})
    if not qualified(profile_path,identity):
        phase(root,'evaluation_shapes',seed=protocol.seeds[0],timeout=1200)
    profiles = json.loads(profile_path.read_text())
    if profiles['runtime']!=a['runtime'] or profiles['post_runtime']!=result['post_runtime']:
        raise ValueError('profiling hardware, versions or post-fork configuration differ from qualification')
    training,evaluation,startup = [],[],[]
    for seed in protocol.seeds:
        directory = root/'prefixes'/f's{seed}'
        manifest = json.loads((directory/'state.json').read_text())
        if not manifest['qualification']['passed']:
            raise RuntimeError('a fixed primary seed failed common-prefix qualification')
        startup.append(manifest['startup_seconds'])
        for regime in ('baseline','novelty'):
            p = json.loads((directory/f'{regime}.json').read_text())
            evaluation.append({'regime':regime,'seconds':p['seconds'],
                'steps':sum(r['steps'] for repeat in p['repeats'] for r in repeat['per_task']),
                'tasks':sum(len(repeat['per_task']) for repeat in p['repeats']),'success':p['all']})
    for row in result['measurements']:
        training.append({'regime':row['regime'],'rollout_seconds':row['t_rollout'],
            'update_seconds':row['t_update'],'steps':row['n_steps'],'gradient_rows':row['gradient_rows']})
    calibration = {'complete':True,'schema':1,'identity':a['runtime'],'training':training,
        'evaluation_shapes':profiles['profiles'],
        'evaluation':evaluation,'diversity':result['diversity'],'startup_seconds':max(startup),
        'shutdown_seconds':10.,'evaluation_session_overhead_seconds':0.,
        'note':'Current post-fork optimizer budget measured in both regimes, including exactly replayed changed-rule updates. Deterministic AdamW foreach=False. Evaluation rates include session overhead.'}
    write_json(prep/'calibration.json',calibration)
    workload = fit(protocol,calibration)
    paths = [prep/f'{name}.json' for name in ('base_replay_a','base_replay_b','fork_replay','calibration','evaluation_shapes')]
    if (prep/'qualification_source.json').exists():
        paths.append(prep/'qualification_source.json')
    for seed in protocol.seeds:
        paths += list((root/'prefixes'/f's{seed}').glob('*'))
    plan = {**experiment,'runtime':a['runtime'],'post_runtime':result['post_runtime'],'workload':workload,
        'prefix_updates_by_seed':{str(s):json.loads((root/'prefixes'/f's{s}'/'state.json').read_text())['prefix_updates'] for s in protocol.seeds},
        'preparation_artifacts':{p.relative_to(root).as_posix():file_digest(p) for p in paths if p.is_file()},
        'note':'Fixed primary seeds and all conditions; yoked coefficient determined only by the donor training trace. No score-dependent reserves.'}
    write_json(root/'plan.json',plan)
    return plan


def verify_plan(root,experiment,*,check_code=True):
    from .state import file_digest
    plan = json.loads((root/'plan.json').read_text())
    if (plan['identity']!=experiment['identity'] or plan['code_sha256']!=experiment['code_sha256']
            or (check_code and plan['code_sha256']!=code_digest())):
        raise ValueError('frozen plan differs from the current experiment')
    if any(not (root/name).is_file() or file_digest(root/name)!=expected
           for name,expected in plan['preparation_artifacts'].items()):
        raise ValueError('preparation evidence or shared fork changed after freezing')
    return plan


def historical_plan(root):
    """Verify saved evidence for analysis without requiring old executable code.

    Training/resume still require an exact current execution fingerprint. Reading
    a completed study instead checks its original definition and all file hashes.
    """
    experiment = json.loads((root/'experiment.json').read_text())
    if experiment['identity']!=fingerprint({k:v for k,v in experiment.items() if k!='identity'}):
        raise ValueError('Saved experiment definition changed')
    plan = verify_plan(root,experiment,check_code=False)
    if plan['protocol']!=experiment['protocol']:
        raise ValueError('Saved protocol differs from its original definition')
    return plan


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name=='nt':
        return launch_in_wsl(['--tier','novelgym_fork',*argv],entrypoint='run_novelgym_fork.py')
    args = parser().parse_args(argv)
    os.chdir(ROOT)
    root = Path(args.root).resolve()
    if args.estimate_only and not (root/'experiment.json').exists():
        print('Prepare with python run_novelgym_fork.py --prepare-only to qualify and measure this study.')
        return 0
    if args.report_only:
        from .reporting import report
        report(root,historical_plan(root));return 0
    protocol,experiment = load_definition(root,args)
    if args.worker:
        if not (root/'experiment.json').exists():
            raise ValueError('workers require a saved experiment definition')
        return worker(root,args,protocol,experiment)
    if args.prepare_only:
        write_json(root/'experiment.json',experiment)
        state = {'status':'preparing','identity':experiment['identity']}
        write_json(root/'system_run.json',state)
        try:
            plan = verify_plan(root,experiment) if (root/'plan.json').exists() else prepare(root,protocol,experiment)
            write_json(root/'system_run.json',{'status':'prepared','identity':experiment['identity'],'workload':plan['workload']})
            print(json.dumps(plan['workload'],indent=2));return 0
        except BaseException as error:
            write_json(root/'system_run.json',{**state,'status':'preparation_failed','error':str(error)})
            raise
    if not (root/'plan.json').exists():
        raise ValueError('run --prepare-only first; preparation must qualify before starting the overnight clock')
    plan = verify_plan(root,experiment)
    if args.estimate_only:
        print(json.dumps(plan['workload'],indent=2));return 0
    from .state import verify_complete
    from .reporting import report
    remaining = []
    for spec in branch_specs(protocol):
        directory = root/'branches'/branch_name(spec)
        if (directory/'complete.json').exists():
            verify_complete(directory,experiment['identity'],plan['workload']['updates'])
        else:
            remaining.append(spec)
    started = time.monotonic()
    deadline = started+protocol.hours*3600
    state = {'status':'running','identity':experiment['identity'],'hours':protocol.hours}
    status = 0
    try:
        for i,spec in enumerate(remaining):
            state['branch'] = spec;write_json(root/'system_run.json',state)
            costs = plan['workload']['branch_estimates']
            fraction = costs[branch_name(spec)]/sum(costs[branch_name(s)] for s in remaining[i:])
            available = max(0.,deadline-time.monotonic()-90)*fraction
            phase(root,'branch',seed=spec['seed'],schedule=spec['schedule'],treatment=spec['treatment'],timeout=available)
            report(root,plan)
        state['status'] = 'complete'
    except (subprocess.TimeoutExpired,KeyboardInterrupt):
        state['status'],status = 'interrupted_or_deadline',124
    except BaseException as error:
        state.update(status='failed',error=str(error));status=1
        raise
    finally:
        state.update(seconds=time.monotonic()-started,exit_code=status)
        write_json(root/'system_run.json',state)
        report(root,plan)
    return status
