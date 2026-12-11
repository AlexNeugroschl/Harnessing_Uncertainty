"""Paired before/after development results, including completed negative outcomes."""
import json
from pathlib import Path
import statistics

from benchmarks.artifacts import write_json
from benchmarks.confidence.protocol import verify_artifacts
from .data import Spec


def validate_stage(value, study, name):
    spec = Spec.from_dict(study['spec'])
    if value['identity'] != study['identity'] or value['stage'] != name:
        raise ValueError('Evaluation belongs to a different warm-start stage')
    cells = value['development']
    if [c['sampling_seed'] for c in cells] != list(spec.streams):
        raise ValueError('Development sampling streams changed')
    for c in [*cells, value['train_probe']]:
        expected = study['tasks']['train_probe'] if c is value['train_probe'] else study['tasks']['development']
        if ([r['task'] for r in c['per_task']] != expected or c['temperature'] != 1.
                or c['success'] != statistics.mean(bool(r['won']) for r in c['per_task'])):
            raise ValueError('Evaluation panel or task-success ledger changed')
        if c['state_sha256'] != value['state_sha256']:
            raise ValueError('Evaluation streams used different model states')


def report(root, study):
    root = Path(root)
    complete = root/'complete.json'
    if complete.exists():
        marker = json.loads(complete.read_text())
        if marker['identity'] != study['identity']:
            raise ValueError('Completion belongs to another warm-start test')
        verify_artifacts(root, marker['artifacts'])
    result = {'identity': study['identity'], 'complete': False,
        'interpretation': 'Single training seed, paired development tasks and sampling streams. '
                          'Repeated rollouts are not independent training replications. '
                          'This tests supervised baseline readiness, not EMPG or curiosity efficacy.'}
    stages = {}
    for name in ('before', 'after'):
        path = root/'evaluations'/f'{name}.json'
        if path.exists():
            value = json.loads(path.read_text())
            validate_stage(value, study, name)
            stages[name] = value
            cells = value['development']
            result[name] = {'development_success': statistics.mean(c['success'] for c in cells),
                'development_successes': sum(bool(r['won']) for c in cells for r in c['per_task']),
                'development_episodes': sum(len(c['per_task']) for c in cells),
                'train_probe_success': value['train_probe']['success'],
                'training_nll': value['training_nll']['nll_per_response_token'],
                'evaluation_seconds': sum(c['seconds'] for c in cells)+value['train_probe']['seconds']}
    if set(stages) == {'before', 'after'}:
        result['complete'] = True
        before, after = result['before'], result['after']
        delta = after['development_success']-before['development_success']
        result['development_success_delta'] = delta
        result['paired_task_deltas'] = [{'task': task, 'delta': statistics.mean(
            float(stages['after']['development'][j]['per_task'][i]['won'])
            -float(stages['before']['development'][j]['per_task'][i]['won'])
            for j in range(len(stages['before']['development'])))}
            for i, task in enumerate(study['tasks']['development'])]
        usable = after['development_success'] >= study['readiness']['minimum_after_success']
        improved = delta >= study['readiness']['minimum_paired_improvement']
        result['readiness'] = ('improved_and_usable' if usable and improved else
                               'usable_without_clear_improvement' if usable else 'not_yet_usable')
        result['training_nll_decreased'] = after['training_nll'] < before['training_nll']
    else:
        result['readiness'] = 'incomplete'
    metrics = root/'training/metrics.json'
    if metrics.exists():
        history = json.loads(metrics.read_text())
        result['supervised_optimizer_steps'] = len(history)
        result['supervised_seconds'] = sum(r['seconds'] for r in history)
        result['supervised_response_tokens'] = sum(r['response_tokens'] for r in history)
    write_json(root/'results/summary.json', result)
    lines = ['# ALFWorld baseline warm-start diagnostic', '',
        f"Status: {'completed' if result['complete'] else 'incomplete'}; readiness: {result['readiness']}.", '',
        '| Stage | Development solved | Development success | Training probe success | Training token NLL |',
        '|---|---:|---:|---:|---:|']
    for name in ('before', 'after'):
        if name in result:
            row = result[name]
            lines.append(f"| {name} | {row['development_successes']}/{row['development_episodes']} | "
                         f"{100*row['development_success']:.1f}% | {100*row['train_probe_success']:.1f}% | {row['training_nll']:.4f} |")
    if result['complete']:
        lines.extend(['', f"Paired development change: {100*result['development_success_delta']:+.1f} percentage points."])
    lines.extend(['', result['interpretation'], '',
        'Readiness thresholds are operational, not statistical significance tests. '
        'A completed result with not_yet_usable is a valid negative outcome, not a software failure. '
        'No final-test tasks or expert development labels are used.'])
    (root/'results/report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result
