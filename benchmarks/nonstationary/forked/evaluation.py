"""Repeated panels with stable task streams; no final-task use during preparation."""
from dataclasses import replace
import time
import numpy as np

from benchmarks.evaluate import evaluate
from benchmarks.statistics import paired_comparison
from .state import object_digest


def panel(policy, cfg, protocol, regime, *, final=False, log=print):
    started = time.perf_counter()
    seeds = protocol.final_seeds if final else protocol.probe_seeds
    repeats = []
    with policy.generation():
        for seed in seeds:
            ec = replace(cfg.eval,split='valid_unseen' if final else 'valid_seen',
                max_tasks=protocol.final_tasks if final else protocol.probe_tasks,
                sampling_seed=seed, selection_seed=1009 if final else 17)
            result,_ = evaluate(policy,replace(cfg,eval=ec),regime=regime,log=log)
            repeats.append(result)
    tasks = [r['task'] for r in repeats[0]['per_task']]
    if any([r['task'] for r in p['per_task']]!=tasks for p in repeats):
        raise RuntimeError('repeated evaluations used different task panels')
    rows = []
    for i,task in enumerate(tasks):
        observations = [p['per_task'][i] for p in repeats]
        rows.append({'task':task, 'success_rate':float(np.mean([r['won'] for r in observations])),
            'env_return':float(np.mean([r['env_return'] for r in observations])),
            'mean_steps':float(np.mean([r['steps'] for r in observations]))})
    return {'seed':cfg.seed,'regime':regime,'all':float(np.mean([p['all'] for p in repeats])),
            'env_return':float(np.mean([p['env_return'] for p in repeats])),
            'protocol':{'sampling_seeds':list(seeds),'per_stream':repeats[0]['protocol'] | {'sampling_seed':None}},
            'per_task':rows,'repeats':repeats,'seconds':time.perf_counter()-started}


def qualification(old, changed, protocol):
    old_key = dict(old['protocol']['per_stream']); new_key = dict(changed['protocol']['per_stream'])
    old_key['intervention'] = dict(old_key['intervention']); new_key['intervention'] = dict(new_key['intervention'])
    old_key['intervention'].pop('regime'); new_key['intervention'].pop('regime')
    if (old_key!=new_key or old['protocol']['sampling_seeds']!=changed['protocol']['sampling_seeds']
            or [r['task'] for r in old['per_task']]!=[r['task'] for r in changed['per_task']]):
        raise ValueError('fork qualification requires matched development tasks and streams')
    passed = (old['all']>=protocol.competence_success and old['env_return']>=protocol.competence_return
              and old['env_return']-changed['env_return']>=protocol.minimum_return_drop-1e-12
              and changed['env_return']<protocol.recovery_target-1e-12)
    return {'passed':passed,'old_success':old['all'],'old_return':old['env_return'],
            'changed_success':changed['all'],'changed_return':changed['env_return'],
            'return_drop':old['env_return']-changed['env_return'],
            'common_recovery_target':protocol.recovery_target,
            'note':'development qualification only; all arms must share this exact state and panel'}


def trajectory_digest(trajectories):
    return object_digest([{'task':t.task,'group':t.group,'won':t.won,'env_return':t.env_return,
        'steps':[(s.prompt_ids,s.response_ids,s.action,s.obs) for s in t.steps]} for t in trajectories])


def recovery(probes, protocol):
    """Two consecutive observed crossings; missing recovery is right-censored."""
    points = sorted(probes,key=lambda p:p['update'])
    if len({p['update'] for p in points})!=len(points):
        raise ValueError('recovery requires distinct observed checkpoints')
    streak = []
    below = 0
    for p in points:
        if p['env_return']>=protocol.recovery_target-1e-12:
            streak.append(p['update'])
            if len(streak)>=protocol.sustained_probes:
                return {'status':'sustained observed recovery','first_crossing':streak[0],
                        'first_crossing_interval':[below+1,streak[0]],
                        'confirmed_at':p['update'],'target':protocol.recovery_target,
                        'later_relapse':any(q['update']>p['update'] and q['env_return']<protocol.recovery_target-1e-12 for q in points)}
        else:
            streak = []
            below = p['update']
    return {'status':'not observed (right-censored)','first_crossing':None,'confirmed_at':None,
            'observed_until':points[-1]['update'] if points else 0,'target':protocol.recovery_target}


def shortfall(initial, probes, target):
    points = [(0,initial),*[(p['update'],p['env_return']) for p in sorted(probes,key=lambda p:p['update'])]]
    return sum((b[0]-a[0])*(max(0.,target-a[1])+max(0.,target-b[1]))/2 for a,b in zip(points,points[1:]))
