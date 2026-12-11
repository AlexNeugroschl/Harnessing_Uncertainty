"""Paired learning-curve effects; partial cohorts never become complete results."""
import json
from pathlib import Path
import statistics

from benchmarks.artifacts import write_json
from .protocol import ARMS, Protocol, verify_artifacts


def normalized_auc(points, total):
    points = sorted(points)
    if ([x for x, _ in points] != [0, total//2, total]
            or any(not 0 <= y <= 1 for _, y in points)):
        raise ValueError('AUC requires the complete frozen learning-curve grid')
    return sum((b[0]-a[0])*(a[1]+b[1])/2 for a, b in zip(points, points[1:]))/total


def report(root, study, *, plot=True):
    from .engine import verify_branch
    from benchmarks.nonstationary.forked.state import file_digest
    root = Path(root)
    p = Protocol.from_dict(study['protocol'])
    total = study['workload']['updates']
    episodes_per_round = study['workload'].get('training_episodes_per_round', 8)
    results, missing = {}, []
    for seed in p.seeds:
        base_path = root/'baselines'/f's{seed}.json'
        base = json.loads(base_path.read_text()) if base_path.exists() else None
        if base is not None and (base['identity'] != study['identity']
                or [r['task'] for r in base['per_task']] != study['tasks']['development']):
            raise ValueError('Shared baseline panel changed')
        initial_hashes, first_rollouts = set(), set()
        for arm in ARMS:
            directory = root/'branches'/f'{arm}_s{seed}'
            if not (directory/'complete.json').exists():
                missing.append({'seed': seed, 'arm': arm})
                continue
            marker = verify_branch(directory, study, seed, arm)
            if (base is None or marker['initial_sha256'] != base['initial_sha256']
                    or marker['baseline_sha256'] != file_digest(base_path)):
                raise ValueError('Completed branch is missing its paired initial evaluation')
            initial_hashes.add(marker['initial_sha256'])
            first_rollouts.add(marker['first_rollout_sha256'])
            points = [(0, base['success'])]
            final_cells = {}
            for iteration in study['workload']['checkpoints'][1:]:
                cell = json.loads((directory/'evaluations'/f'u{iteration:04d}.json').read_text())
                verify_artifacts(directory, cell['artifacts'])
                if cell['identity'] != study['identity'] or cell['iteration'] != iteration:
                    raise ValueError('Evaluation does not belong to this frozen study')
                for score in cell['cells']:
                    key = (score['split'], score['temperature'])
                    if (score['sampling_seed'] != p.sampling_seed
                            or score['success'] != statistics.mean(bool(r['won']) for r in score['per_task'])):
                        raise ValueError('Evaluation stream or task-success ledger changed')
                    expected = study['tasks']['development' if score['split'] == 'valid_seen' else 'confirmation']
                    if [r['task'] for r in score['per_task']] != expected:
                        raise ValueError('Evaluation methods used different task panels')
                    if key == ('valid_seen', 1.):
                        points.append((iteration, score['success']))
                    if iteration == total:
                        if key in final_cells:
                            raise ValueError('Duplicate final evaluation cell')
                        final_cells[key] = score
            if set(final_cells) != {('valid_seen', 1.), ('valid_unseen', 1.), ('valid_unseen', .4)}:
                raise ValueError('Missing final temperature/split panel')
            history = json.loads((directory/'metrics.json').read_text())
            if ([r['iteration'] for r in history] != list(range(1, total+1))
                    or any(r['optimizer_steps'] != 2 or r['episodes'] != episodes_per_round for r in history)):
                raise ValueError('Branch training workload changed')
            results[(seed, arm)] = {'seed': seed, 'arm': arm, 'development_curve': points,
                'development_auc': normalized_auc(points, total),
                'final_development': final_cells[('valid_seen', 1.)]['success'],
                'final_confirmation_t1': final_cells[('valid_unseen', 1.)]['success'],
                'final_confirmation_t04': final_cells[('valid_unseen', .4)]['success'],
                'training_success': [r['success'] for r in history],
                'training_episodes': sum(r['episodes'] for r in history),
                'training_environment_steps': sum(r['n_steps'] for r in history),
                'training_seconds': sum(r['t_rollout']+r['t_update'] for r in history),
                'mean_effective_curiosity': statistics.mean(r['intrinsic_effective_abs'] for r in history)}
        if len(initial_hashes) > 1 or len(first_rollouts) > 1:
            raise RuntimeError('Paired arms did not share initial full states and first rollout data')
    effects = []
    contrasts = [('empg_cur_uncertain', 'empg_cur_matched', 'primary'),
                 ('empg_cur_uncertain', 'empg', 'secondary'),
                 ('empg_cur_constant', 'empg', 'secondary')]
    contrasts.extend(tuple(c) for c in study.get('additional_contrasts', []))
    for treatment, control, priority in contrasts:
        if not all((s, a) in results for s in p.seeds for a in (treatment, control)):
            continue
        for metric in ('development_auc', 'final_confirmation_t1', 'final_confirmation_t04'):
            deltas = [results[(s, treatment)][metric]-results[(s, control)][metric] for s in p.seeds]
            effects.append({'treatment': treatment, 'control': control, 'metric': metric,
                'priority': 'primary' if priority == 'primary' and metric == 'development_auc' else 'secondary',
                'seeds': list(p.seeds), 'paired_seed_deltas': deltas, 'mean_delta': statistics.mean(deltas)})
    summary = {'identity': study['identity'], 'complete': not missing,
        'missing': missing, 'workload': study['workload'], 'runs': list(results.values()), 'effects': effects,
        'interpretation': 'Exploratory three-seed study on fixed ALFWorld panels. Seed, not episode, is the training replication unit. AUC is a coarse trapezoidal estimate from three checkpoints. Raw curiosity budgets match counterfactually on identical data; independently learned policies need not realize equal budgets.'}
    if study.get('initial_weights_sha256'):
        summary['initialization'] = {'source_identity': study['source']['identity'],
            'adapter_sha256': study['source']['adapter_sha256'], 'fresh_optimizer': True,
            'weights_sha256': study['initial_weights_sha256'], 'hardware': study['hardware'],
            'reference_policy': study.get('reference_policy', 'base_model')}
    write_json(root/'results/summary.json', summary)
    lines = ['# Confidence-conditioned curiosity', '',
        f"Complete branches: {len(results)}/{len(ARMS)*len(p.seeds)}; rounds per branch: {total}.", '',
        'Primary comparison: uncertainty-gated minus matched-budget curiosity, development success AUC.', '',
        '| Contrast | Metric | Mean difference (percentage points) | Paired seed differences |',
        '|---|---|---:|---|']
    for e in effects:
        lines.append(f"| {e['treatment']} minus {e['control']} | {e['metric']} | {100*e['mean_delta']:.2f} | "
                     + ', '.join(f'{100*v:.2f}' for v in e['paired_seed_deltas'])+' |')
    lines.extend(['', summary['interpretation'], '',
                  'Incomplete cohorts are omitted from effects. Three seeds support exploratory comparisons, not strong claims of general effectiveness.'])
    (root/'results/report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    if plot and results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axis = plt.subplots(figsize=(8, 4))
        for i, arm in enumerate(ARMS):
            rows = [results[(s, arm)] for s in p.seeds if (s, arm) in results]
            for row in rows:
                axis.plot(*zip(*row['development_curve']), color=f'C{i}', alpha=.3)
            if len(rows) == len(p.seeds):
                axis.plot([0, total//2, total],
                    [statistics.mean(r['development_curve'][j][1] for r in rows) for j in range(3)],
                    marker='o', label=arm, color=f'C{i}')
        axis.set(xlabel=f'Training round ({episodes_per_round} episodes, 2 optimizer steps)', ylabel='Development success', ylim=(-.02, 1.02))
        axis.grid(alpha=.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(root/'results/learning_curves.png', dpi=160)
        plt.close(fig)
    return summary
