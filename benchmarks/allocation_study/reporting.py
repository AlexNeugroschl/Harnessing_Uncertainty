"""Predeclared contrasts, seed effects and crossed family-stratified uncertainty."""
import itertools
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.artifacts import write_json
from benchmarks.confidence.protocol import verify_artifacts
from .protocol import Design, final_temperatures
from .method import LONG_CONTRASTS
from .diagnostics import aggregate_seed_diagnostics


def compare(left, right, *, bootstrap=10000, seed=4721):
    """Rows are paired training seeds; columns are paired evaluation tasks."""
    if not left or len(left) != len(right) or bootstrap < 1:
        raise ValueError('Comparison requires a nonempty paired seed cohort')
    tasks = [r['task'] for r in left[0]['per_task']]
    kinds = [r['type'] for r in left[0]['per_task']]
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError('Evaluation tasks must be unique')
    for a, b in zip(left, right):
        if a['seed'] != b['seed']:
            raise ValueError('Training seed pairing changed')
        for cell in (a, b):
            if ([r['task'] for r in cell['per_task']] != tasks
                    or [r['type'] for r in cell['per_task']] != kinds):
                raise ValueError('Methods or seeds used different task panels')
    delta = np.asarray([[float(b['won'])-float(a['won']) for a, b in zip(l['per_task'], r['per_task'])]
                        for l, r in zip(left, right)])
    means = delta.mean(axis=1)
    n = len(means)
    critical = {3: 4.3026527299, 6: 2.5705818356, 8: 2.3646242516}.get(n)
    if critical is None:
        raise ValueError('Only complete prespecified three-, six- or eight-seed cohorts enter inference')
    half = critical*float(means.std(ddof=1))/math.sqrt(n)
    rng = np.random.default_rng(seed)
    families = [np.flatnonzero(np.asarray(kinds) == k) for k in sorted(set(kinds))]
    samples = np.empty(bootstrap)
    for start in range(0, bootstrap, 128):
        count = min(128, bootstrap-start)
        si = rng.integers(n, size=(count, n, 1))
        ti = np.concatenate([rng.choice(f, size=(count, len(f))) for f in families], axis=1)[:, None, :]
        samples[start:start+count] = delta[si, ti].mean(axis=(1, 2))
    sign_means = np.asarray([np.mean(means*np.asarray(signs))
                            for signs in itertools.product((-1, 1), repeat=n)])
    return {'mean_delta': float(means.mean()), 'seed_deltas': means.tolist(),
        'seed_ci95': [float(means.mean()-half), float(means.mean()+half)],
        'crossed_seed_task_ci95': np.quantile(samples, [.025, .975]).tolist(),
        'exact_sign_flip_p': float(np.mean(np.abs(sign_means) >= abs(means.mean())-1e-14)),
        'n_seeds': n, 'n_tasks': len(tasks), 'degenerate_observed_differences': bool(np.ptp(delta) == 0),
        'scope': 'Conditional on one SFT initialization, one model and one fixed evaluation sampling stream. Few-seed intervals and discrete sign-flip tests have limited resolution.'}


def holm(values):
    result, running = [0.]*len(values), 0.
    for rank, index in enumerate(sorted(range(len(values)), key=lambda i: values[i])):
        running = max(running, min(1., (len(values)-rank)*values[index]))
        result[index] = running
    return result


def read_cell(path, study, tasks, temperature, *, verify=False):
    path = Path(path)
    if not path.exists():
        return None
    cell = json.loads(path.read_text())
    rows = cell['per_task']
    if (cell['identity'] != study['identity'] or cell['temperature'] != temperature
            or cell['sampling_seed'] != study['design']['sampling_seed']
            or [r['task'] for r in rows] != tasks
            or cell['success'] != sum(bool(r['won']) for r in rows)/len(rows)):
        raise ValueError('Saved evaluation ledger or protocol changed')
    if verify:
        verify_artifacts(path.parent, cell['artifacts'])
    return cell


def report(root, study, *, verify=True, plot=True):
    from .engine import directory_for, verify_complete, verify_trained
    root = Path(root)
    design = Design.from_dict(study['design'])
    dev = study['tasks']['development']
    baseline = read_cell(root/'frozen/development_t1.0/cell.json', study, dev, 1., verify=verify)
    rows, completed, trained, missing = [], {}, {}, []
    paired_initial, paired_rollout, paired_probes = {}, {}, {}
    for seed in design.seeds:
        for arm in study['arms']:
            directory = directory_for(root, arm, seed)
            metrics = json.loads((directory/'metrics.json').read_text()) if (directory/'metrics.json').exists() else []
            if metrics and ([r['iteration'] for r in metrics] != list(range(1, len(metrics)+1))
                    or any(r['episodes'] != 4 or r['optimizer_steps'] != 2 for r in metrics)):
                raise ValueError('Branch history does not match the frozen optimizer workload')
            if (directory/'trained.json').exists():
                marker = verify_trained(directory, study) if verify else json.loads((directory/'trained.json').read_text())
                if len(metrics) != design.rounds:
                    raise ValueError('Trained branch lacks its complete metrics ledger')
                trained[(seed, arm)] = marker
                for collection, field in ((paired_initial, 'initial_sha256'),
                        (paired_rollout, 'first_rollout_sha256'), (paired_probes, 'first_probe_sha256')):
                    collection.setdefault(seed, set()).add(marker[field])
            if (directory/'complete.json').exists():
                if verify:
                    verify_complete(directory, study)
                completed[(seed, arm)] = True
            else:
                missing.append({'seed': seed, 'arm': arm})
            curve = [[0, baseline['success']]] if baseline else []
            for iteration in study['checkpoints'][1:]:
                cell = read_cell(directory/'evaluations'/f'u{iteration:04d}'/'development_t1/cell.json',
                                 study, dev, 1., verify=verify)
                if cell:
                    curve.append([iteration, cell['success']])
            auc = None
            if [x for x, _ in curve] == study['checkpoints']:
                auc = sum((b[0]-a[0])*(a[1]+b[1])/2 for a, b in zip(curve, curve[1:]))/design.rounds
            rows.append({'seed': seed, 'arm': arm, 'rounds': len(metrics),
                'trained': (seed, arm) in trained, 'complete': (seed, arm) in completed,
                'development_curve': curve, 'development_auc': auc,
                'training_success': float(np.mean([r['success'] for r in metrics])) if metrics else None,
                'training_seconds': sum(r['t_rollout']+r['t_update'] for r in metrics),
                'probe_seconds': sum(r.get('t_probes', 0.) for r in metrics),
                'estimated_training_seconds_without_probes': sum(
                    r['t_rollout']+r['t_update']-r.get('t_probes', 0.) for r in metrics),
                'mechanism': aggregate_seed_diagnostics(metrics),
                'diagnostic_tokens': sum(r['probe_response_tokens'] for r in metrics),
                'executed_tokens': sum(r['executed_response_tokens'] for r in metrics)})
    if any(len(v) > 1 for c in (paired_initial, paired_rollout, paired_probes) for v in c.values()):
        raise ValueError('Paired methods have different initial states, executed first rollouts or diagnostic probes')
    effects = []
    if design.stage == 'overnight':
        for treatment, control, priority in [('action', 'uniform', 'primary'),
                ('action', 'token', 'secondary'), ('action', 'shuffled', 'secondary')]:
            if not all((s, a) in completed for s in design.seeds for a in (treatment, control)):
                continue
            panels = {}
            for arm in (control, treatment):
                panels[arm] = []
                for seed in design.seeds:
                    cells = [baseline]+[read_cell(directory_for(root, arm, seed)/'evaluations'/
                        f'u{i:04d}'/'development_t1/cell.json', study, dev, 1., verify=verify)
                        for i in study['checkpoints'][1:]]
                    if any(c is None for c in cells):
                        raise ValueError('Completed pilot lacks the complete learning-curve grid')
                    per_task = []
                    for index, first in enumerate(cells[0]['per_task']):
                        area = sum((b-a)*(float(cells[j]['per_task'][index]['won'])+
                            float(cells[j+1]['per_task'][index]['won']))/2
                            for j, (a, b) in enumerate(zip(study['checkpoints'], study['checkpoints'][1:])))
                        per_task.append({'task': first['task'], 'type': first['type'], 'won': area/design.rounds})
                    panels[arm].append({'seed': seed, 'per_task': per_task})
            effects.append({'treatment': treatment, 'control': control, 'temperature': 1.,
                'metric': 'development_auc', 'priority': priority, **compare(panels[control], panels[treatment])})
    if design.stage == 'long':
        contrasts = LONG_CONTRASTS
        for treatment, control, priority in contrasts:
            for temperature in ((1., .4) if priority == 'primary' else (1.,)):
                if not all((s, a) in completed for s in design.seeds for a in (treatment, control)):
                    continue
                panels = {}
                for arm in (control, treatment):
                    panels[arm] = []
                    for seed in design.seeds:
                        cell = read_cell(directory_for(root, arm, seed)/'confirmation'/f't{temperature}'/'cell.json',
                            study, study['tasks']['confirmation'], temperature, verify=verify)
                        if cell is None:
                            raise ValueError('Completed condition lacks a confirmation cell')
                        panels[arm].append({'seed': seed, 'per_task': cell['per_task']})
                effects.append({'treatment': treatment, 'control': control, 'temperature': temperature,
                    'metric': 'final_unseen_success',
                    'priority': priority if temperature == 1. else 'descriptive',
                    **compare(panels[control], panels[treatment])})
        secondary = [e for e in effects if e['priority'] == 'secondary' and e['temperature'] == 1.]
        # Keep the full predeclared multiplicity family while cells are pending.
        # Missing comparisons never shrink the correction for those that finish.
        if len(secondary) == 6:
            for effect, corrected in zip(secondary, holm([e['exact_sign_flip_p'] for e in secondary])):
                effect['holm_p'] = corrected
    readiness = None
    if design.stage == 'overnight' and not missing and baseline:
        development_gains = []
        probe_gains = []
        for arm in study['arms']:
            development_gains.append(float(np.mean([r['development_curve'][-1][1]
                for r in rows if r['arm'] == arm]))-baseline['success'])
            differences = []
            for seed in design.seeds:
                tasks = study['tasks']['train_probe_by_seed'][str(seed)]
                before = read_cell(root/'frozen'/f'train_probe_s{seed}'/'cell.json', study, tasks, 1., verify=verify)
                after = read_cell(directory_for(root, arm, seed)/'evaluations'/f'u{design.rounds:04d}'/
                    'train_probe_t1/cell.json', study, tasks, 1., verify=verify)
                if before is None or after is None:
                    raise ValueError('Completed pilot lacks before/after training probes')
                differences.append(after['success']-before['success'])
            probe_gains.append(float(np.mean(differences)))
        readiness = {'learning_signal_observed': max(development_gains+probe_gains) > 1e-12,
                     'development_gains_by_arm': dict(zip(study['arms'], development_gains)),
                     'training_probe_gains_by_arm': dict(zip(study['arms'], probe_gains)),
                     'note': 'Operational learning screen, not statistical significance or selection of a winning method.'}
    summary = {'identity': study['identity'], 'stage': design.stage, 'complete': not missing,
        'integrity_verified': verify, 'missing': missing, 'runs': rows, 'effects': effects,
        'readiness': readiness, 'forecast': study.get('forecast'),
        'prior_art': study.get('prior_art'),
        'compute_scope': 'All training seconds and probe tokens are charged. Removing measured probe time is only an estimate, not an equal-wall-time trained baseline. Initialization, evaluation and process startup are additional costs.',
        'interpretation': 'Fixed methods, seeds and optimizer rounds. One SFT initialization and one model. '
            'All methods pay for four independent diagnostic responses; these never choose the executed action. '
            'Equal raw bonus mass is counterfactual on identical trajectories; realized paths can differ. '
            'Inference requires complete paired seed cohorts. Degenerate bootstrap intervals do not establish equivalence.'}
    frozen = {}
    for name, tasks in [('development', dev), ('confirmation', study['tasks']['confirmation'])]:
        if not tasks:
            continue
        for temperature in (1., .4):
            cell = read_cell(root/'frozen'/f'{name}_t{temperature}'/'cell.json', study, tasks, temperature, verify=verify)
            if cell:
                frozen[f'{name}_t{temperature}'] = cell['success']
    summary['frozen_sft_success'] = frozen
    final_success = []
    for arm in study['arms']:
        if not all((s, arm) in completed for s in design.seeds):
            continue
        for temperature in final_temperatures(arm, design):
            cells = []
            for seed in design.seeds:
                directory = directory_for(root, arm, seed)
                path = (directory/'confirmation'/f't{temperature}'/'cell.json' if design.stage == 'long' else
                    directory/'evaluations'/f'u{design.rounds:04d}'/
                    ('development_t1' if temperature == 1. else 'development_t04')/'cell.json')
                cells.append(read_cell(path, study, study['tasks']['confirmation'] if design.stage == 'long' else dev,
                                       temperature, verify=verify))
            if any(c is None for c in cells):
                raise ValueError('Completed condition lacks a final temperature cell')
            mean = float(np.mean([c['success'] for c in cells]))
            key = ('confirmation' if design.stage == 'long' else 'development')+f'_t{temperature}'
            final_success.append({'arm': arm, 'temperature': temperature, 'mean_success': mean,
                'seed_success': [c['success'] for c in cells],
                'delta_from_frozen_sft': mean-frozen[key] if key in frozen else None})
    summary['final_success'] = final_success
    summary['allocation_evidence'] = allocation_evidence(effects, complete=not missing,
                                                        stage=design.stage)
    timing_path = root/'preparation/replay.json'
    if timing_path.exists():
        timing = json.loads(timing_path.read_text())
        summary['paired_fixed_policy_timing'] = {k: timing[k] for k in (
            'plain_rollout_seconds', 'instrumented_rollout_seconds', 'instrumented_probe_seconds',
            'executed_response_tokens', 'cost_scope') if k in timing}
    write_json(root/'results/summary.json', summary)
    lines = ['# Novelty allocation: controlled action-disagreement study', '',
        f"Completed: {len(completed)}/{len(rows)}; trained: {len(trained)}/{len(rows)}. Fixed rounds: {design.rounds}.",
        '', f"Primary: {study['primary']}.", '',
        '| Condition | Seed | Committed rounds | Development AUC | Training success |',
        '|---|---:|---:|---:|---:|']
    for row in rows:
        auc = f"{100*row['development_auc']:.2f}%" if row['development_auc'] is not None else 'incomplete'
        success = f"{100*row['training_success']:.1f}%" if row['training_success'] is not None else '—'
        lines.append(f"| {row['arm']} | {row['seed']} | {row['rounds']} | {auc} | {success} |")
    if effects:
        lines += ['', '| Contrast | Temperature | Difference (pp) | Seed 95% interval (pp) | Seed/task interval (pp) |',
                  '|---|---:|---:|---|---|']
        for e in effects:
            interval = lambda key: ', '.join(f'{100*x:.2f}' for x in e[key])
            lines.append(f"| {e['treatment']} − {e['control']} | {e['temperature']} | {100*e['mean_delta']:.2f} | "
                         f"[{interval('seed_ci95')}] | [{interval('crossed_seed_task_ci95')}] |")
    if final_success:
        lines += ['', '| Final condition | Temperature | Success | Change from frozen SFT (pp) |',
                  '|---|---:|---:|---:|']
        for cell in final_success:
            delta = f"{100*cell['delta_from_frozen_sft']:+.2f}" if cell['delta_from_frozen_sft'] is not None else 'unavailable'
            lines.append(f"| {cell['arm']} | {cell['temperature']} | {100*cell['mean_success']:.2f}% | {delta} |")
    if readiness:
        lines += ['', 'Pilot learning screen: '+('observed a positive learning signal.' if readiness['learning_signal_observed']
                                                else 'inconclusive; no positive average gain on either probe.')]
    lines += ['', 'Allocation evidence: '+summary['allocation_evidence']['status'],
        summary['allocation_evidence']['interpretation'], '', summary['compute_scope'], '',
        '| Condition | Seed | Training hours | Probe hours | Executed tokens | Probe tokens |',
        '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['arm']} | {row['seed']} | {row['training_seconds']/3600:.3f} | "
                     f"{row['probe_seconds']/3600:.3f} | {row['executed_tokens']} | {row['diagnostic_tokens']} |")
    lines += ['', 'Mechanism counts and rates are in summary.json, separately for every training seed. '
        'They measure associations with observed failures, invalid commands, revisits and episode outcomes; '
        'novel observations are not labels of task progress. No step-level significance tests are performed.']
    lines += ['', summary['interpretation'], '',
        'A null result is inconclusive when intervals remain wide. A practically meaningful positive gain is ruled out only '
        'when the relevant upper bounds lie below the prespecified five-percentage-point threshold. Publication and efficacy are not guaranteed.']
    (root/'results/report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    if plot and baseline:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axis = plt.subplots(figsize=(8, 4))
        for i, arm in enumerate(study['arms']):
            group = [r for r in rows if r['arm'] == arm]
            for row in group:
                if row['development_curve']:
                    axis.plot(*zip(*row['development_curve']), color=f'C{i}', alpha=.25)
            if all(r['development_auc'] is not None for r in group):
                axis.plot(study['checkpoints'], np.mean([[p[1] for p in r['development_curve']] for r in group], axis=0),
                          marker='o', color=f'C{i}', label=arm)
        axis.axhline(baseline['success'], color='black', linestyle='--', label='Frozen SFT')
        axis.set(xlabel='Round (4 executed episodes, 2 Adam steps)', ylabel='Development success', ylim=(0, 1))
        axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(root/'results/learning_curves.png', dpi=160)
        plt.close(fig)
    return summary


def allocation_evidence(effects, *, complete, stage):
    """Do not turn a win over EMPG alone into evidence for uncertainty routing."""
    if stage != 'long' or not complete:
        return {'status': 'exploratory_or_incomplete',
                'interpretation': 'A completed eight-seed confirmation is required for the allocation claim.'}
    primary = next((e for e in effects if e['temperature'] == 1. and e['priority'] == 'primary'), None)
    if primary is None:
        raise ValueError('Complete confirmation lacks the primary allocation contrast')
    required = [e for e in effects if e['temperature'] == 1. and e['control'] in ('token', 'shuffled', 'inverse')]
    primary_positive = primary['mean_delta'] > 0 and primary['exact_sign_flip_p'] < .05
    secondary_positive = len(required) == 3 and all(
        e['mean_delta'] > 0 and e.get('holm_p', 1.) < .05 for e in required)
    strong = primary_positive and secondary_positive
    return {'status': 'allocation_supported_in_this_setting' if strong else 'allocation_not_established',
        'primary_positive': primary_positive, 'direction_and_signal_controls_positive': secondary_positive,
        'practical_gain_reached': primary['mean_delta'] >= .05,
        'interpretation': ('Positive primary and corrected signal/shuffle/inverse comparisons support '
            'the tested allocation in this setting only.' if strong else
            'A win over EMPG alone, or nonsignificant control comparisons, does not establish that '
            'action-disagreement-directed allocation helps. Wide intervals remain inconclusive.')+
            ' Neither outcome establishes literature novelty, generality, or publication readiness.'}
