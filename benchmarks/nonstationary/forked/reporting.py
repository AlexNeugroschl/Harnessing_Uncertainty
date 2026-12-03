"""Fixed-cohort seed/task comparisons and auditable detector/recovery outcomes."""
import json
from pathlib import Path
import numpy as np
from itertools import product

from benchmarks.artifacts import write_json, read_jsonl
from benchmarks.statistics import paired_comparison
from .protocol import Protocol, branch_specs, branch_name
from .state import verify_complete


def scalar_comparison(left,right,metric):
    seeds = sorted(set(left)&set(right))
    if not seeds or set(left)!=set(right):
        raise ValueError('paired scalar effects require the same nonempty seed cohort')
    delta = np.array([right[s][metric]-left[s][metric] for s in seeds])
    if not np.isfinite(delta).all():
        raise ValueError('paired scalar effects must be finite')
    # Three paired training seeds: enumerate its small bootstrap exactly.
    draws = np.array([delta[list(indices)].mean() for indices in product(range(len(seeds)),repeat=len(seeds))])
    return {'metric':metric,'delta':float(delta.mean()),'ci95':np.quantile(draws,[.025,.975]).tolist(),
            'seeds':seeds,'seed_deltas':delta.tolist(),'scope':'paired training-seed variability; exploratory'}


def interaction(cells,metric):
    """Allow exactly the intentional physical-rule difference between schedules."""
    by_seed = [{r['seed']:r for r in cell} for cell in cells]
    if any(set(cell)!=set(by_seed[0]) for cell in by_seed):
        raise ValueError('interaction requires the same fixed seed cohort')
    controls,effects = [],[]
    for seed in sorted(by_seed[0]):
        rows = [cell[seed] for cell in by_seed]
        keys = []
        for row in rows:
            key = json.loads(json.dumps(row['protocol']))
            key['per_stream']['intervention'].pop('regime')
            keys.append(key)
        if any(k!=keys[0] for k in keys):
            raise ValueError('interaction protocols differ beyond the physical regime')
        values = [{r['task']:r[metric] for r in row['per_task']} for row in rows]
        if any(set(v)!=set(values[0]) for v in values):
            raise ValueError('interaction tasks differ')
        metadata = {'seed':seed,'protocol':keys[0]}
        controls.append({**metadata,'per_task':[{'task':t,metric:0.} for t in values[0]]})
        effects.append({**metadata,'per_task':[{'task':t,
            metric:values[1][t]-values[0][t]-values[3][t]+values[2][t]} for t in values[0]]})
    return paired_comparison(controls,effects,metric=metric)


def report(root, plan):
    root = Path(root)
    protocol = Protocol.from_dict(plan['protocol'])
    records,completed,curves = [],{},{}
    for spec in branch_specs(protocol):
        name = branch_name(spec)
        directory = root/'branches'/name
        row = {**spec,'complete':False}
        if (directory/'complete.json').exists():
            marker = verify_complete(directory,plan['identity'],plan['workload']['updates'])
            row.update(marker,complete=True)
            final = json.loads((directory/'final.json').read_text())
            completed.setdefault((spec['schedule'],spec['treatment']),[]).append(final)
        metrics = read_jsonl(directory/'metrics.jsonl')
        if metrics:
            early = metrics[:4]
            episodes = sum(r['episodes'] for r in early)
            row['early'] = {'updates':len(early),'episodes':episodes,
                'success':sum(r['success']*r['episodes'] for r in early)/episodes,
                'return':sum(r['env_return_sum'] for r in early)/episodes,
                'failures_per_episode':sum(r['failed_actions'] for r in early)/episodes,
                'first_harvest_steps_censored':sum(r['first_harvest_step_sum'] for r in early)/episodes,
                'harvest_observed_fraction':sum(r['first_harvest_observed_episodes'] for r in early)/episodes}
            row['completed_updates'] = len(metrics)
            row['env_steps'] = sum(r['n_steps'] for r in metrics)
            row['optimizer_steps'] = sum(r['optimizer_steps'] for r in metrics)
            row['peak_reserved_gib'] = max(r.get('gpu_peak_gb',0) for r in metrics)
        curves[name] = json.loads((directory/'probes.json').read_text()) if (directory/'probes.json').exists() else []
        records.append(row)
    comparisons,adaptation_comparisons = [],[]
    expected = set(protocol.seeds)
    for (schedule,treatment),right in completed.items():
        controls = {'constant':('none',),'detected':('none','constant','dose_matched'),
                    'dose_matched':('constant',)}.get(treatment,())
        for control in controls:
            left = completed.get((schedule,control),[])
            # A partial study never quietly becomes a smaller primary cohort.
            if {r['seed'] for r in right}!=expected or {r['seed'] for r in left}!=expected:
                continue
            for metric in ('env_return','success_rate'):
                result = paired_comparison(left,right,metric=metric)
                comparisons.append({'schedule':schedule,'candidate':treatment,'control':control,**result})
    for candidate,control in (('constant','none'),('detected','none'),('detected','constant')):
        cells = [completed.get((s,t),[]) for s,t in
                 [('switch',control),('switch',candidate),('stationary',control),('stationary',candidate)]]
        if all({r['seed'] for r in cell}==expected for cell in cells):
            for metric in ('env_return','success_rate'):
                comparisons.append({'schedule':'switch-minus-stationary','candidate':candidate,'control':control,
                                    **interaction(cells,metric)})
    for schedule in ('switch','stationary'):
        for candidate,control in (('constant','none'),('detected','constant'),('detected','none'),('detected','dose_matched')):
            left = {r['seed']:r for r in records if r['complete'] and r['schedule']==schedule and r['treatment']==control}
            right = {r['seed']:r for r in records if r['complete'] and r['schedule']==schedule and r['treatment']==candidate}
            if set(left)!=expected or set(right)!=expected:
                continue
            for metric in ('shortfall_auc_updates','early_return','early_failures'):
                a = {s:{'shortfall_auc_updates':r['shortfall_auc_updates'],
                        'early_return':r['early']['return'],'early_failures':r['early']['failures_per_episode']} for s,r in left.items()}
                b = {s:{'shortfall_auc_updates':r['shortfall_auc_updates'],
                        'early_return':r['early']['return'],'early_failures':r['early']['failures_per_episode']} for s,r in right.items()}
                adaptation_comparisons.append({'schedule':schedule,'candidate':candidate,'control':control,
                    'better':'higher' if metric=='early_return' else 'lower',**scalar_comparison(a,b,metric)})
    checks = []
    for seed in protocol.seeds:
        for schedule in ('switch','stationary'):
            matches = [r for r in records if r['seed']==seed and r['schedule']==schedule and r['complete']]
            starts = []
            for row in matches:
                path = root/'branches'/branch_name(row)/'initial_state.json'
                starts.append(json.loads(path.read_text()))
            checks.append({'seed':seed,'schedule':schedule,'same_fork':not starts or all(s==starts[0] for s in starts)})
            constant = next((r for r in matches if r['treatment']=='constant'),None)
            detected = next((r for r in matches if r['treatment']=='detected'),None)
            if constant and detected and not detected['actual_boost_updates']:
                left = read_jsonl(root/'branches'/branch_name(constant)/'metrics.jsonl')
                right = read_jsonl(root/'branches'/branch_name(detected)/'metrics.jsonl')
                checks.append({'seed':seed,'schedule':schedule,'no_boost_equivalence':
                    [r['trajectory_sha256'] for r in left]==[r['trajectory_sha256'] for r in right]
                    and constant['final_weights_sha256']==detected['final_weights_sha256']
                    and constant['final_optimizer_sha256']==detected['final_optimizer_sha256']})
    payload = {'protocol':plan['protocol'],'workload':plan['workload'],'runs':records,
               'comparisons':comparisons,'adaptation_comparisons':adaptation_comparisons,'integrity_checks':checks,
               'note':'Fixed three-seed primary cohort; repeated samples are averaged within each task, not counted as training seeds. Dose matching controls coefficient exposure, not realized intrinsic rewards.'}
    out = root/'results'
    write_json(out/'summary.json',payload)
    write_json(out/'learning_curves.json',curves)
    text = ('# Shared-checkpoint curiosity study\n\n'
        'Stationary controls retain the old rules. Every branch starts from its seed\'s identical weights, '
        'Adam state, data/RNG streams, and observed failure history. All methods use the same fixed return target '
        f'{protocol.recovery_target:g}, confirmed at {protocol.sustained_probes} consecutive observed probes. '
        'Dose matching means equal summed coefficients, not equal intrinsic reward. '
        'Missing branches are reported and never removed from the primary cohort.\n\n'
        '| Schedule | Seed | Method | Complete | Success | Return | Optimizer steps | Boost updates | Recovery |\n'
        '|---|---:|---|---|---:|---:|---:|---|---|\n')
    for row in records:
        text += (f"| {row['schedule']} | {row['seed']} | {row['treatment']} | {row['complete']} | "
            f"{100*row['final_success']:.1f}% | {row['final_return']:.4f} | {row['optimizer_steps']} | "
            f"{row['actual_boost_updates']} | {row['recovery']['status']} |\n") if row['complete'] else (
            f"| {row['schedule']} | {row['seed']} | {row['treatment']} | False | unavailable | unavailable | "
            f"{row.get('optimizer_steps',0)} | unavailable | unavailable |\n")
    text += '\n| Schedule | Candidate - control | Metric | Difference | 95% seed/task interval |\n|---|---|---|---:|---|\n'
    for result in comparisons:
        text += (f"| {result['schedule']} | {result['candidate']} - {result['control']} | {result['metric']} | "
                 f"{result['delta']:+.4f} | {result['ci95']} |\n")
    text += '\n| Schedule | Candidate - control | Adaptation metric | Difference | Better direction | Paired seed differences |\n|---|---|---|---:|---|---|\n'
    for result in adaptation_comparisons:
        text += (f"| {result['schedule']} | {result['candidate']} - {result['control']} | {result['metric']} | "
                 f"{result['delta']:+.4f} | {result['better']} | {result['seed_deltas']} |\n")
    text += ('\nIntervals remain exploratory with three training seeds. Recovery is right-censored when not observed. '
             'Early behavior and censored first-harvest latency are in summary.json; raw repeated task panels '
             'and observed detector statistics remain in each branch directory.\n')
    (out/'comparison.md').write_text(text,encoding='utf-8')
    plot_curves(curves,protocol,out)
    if any(not check.get('same_fork',True) or not check.get('no_boost_equivalence',True) for check in checks):
        raise RuntimeError('counterfactual fork or no-boost equivalence failed; see integrity_checks in summary.json')
    return payload


def plot_curves(curves,protocol,out):
    if not any(curves.values()):
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(12,4),sharey=True)
    for axis,schedule in zip(axes,('switch','stationary')):
        for name,points in curves.items():
            if name.startswith(schedule+'_') and points:
                axis.plot([p['update'] for p in points],[p['env_return'] for p in points],marker='.',label=name)
        axis.axhline(protocol.recovery_target,linestyle='--',color='black',linewidth=.8,label='common target')
        axis.set(xlabel='Post-fork update',ylabel='Mean extrinsic return',title=schedule)
        axis.grid(alpha=.2);axis.legend(fontsize=6)
    fig.tight_layout();fig.savefig(out/'curves.png',dpi=160);plt.close(fig)
