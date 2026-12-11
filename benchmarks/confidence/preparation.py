"""Explain preparation evidence without rerunning training or relaxing its gates."""
import json
from pathlib import Path

from benchmarks.artifacts import write_json
from .protocol import Protocol, verify_artifacts, workload_forecast


class PreparationRejected(RuntimeError):
    """A completed pilot failed its predeclared research prerequisites."""


def qualification(profile):
    initial, final = profile['initial_development'], profile['final_development']
    for score in (initial, final):
        records = score['per_task']
        if not records or score['success'] != sum(bool(r['won']) for r in records)/len(records):
            raise ValueError('Preparation development task-success ledger disagrees with its score')
    successful = profile['successful_training_episodes']
    if successful != sum(round(r['success']*r['episodes']) for r in profile['training']):
        raise ValueError('Preparation training success ledger disagrees with its episode counts')
    checks = {'replay_passed': bool(profile['replay_passed']),
        'memory_passed': bool(profile['memory_check']['passed']),
        'training_has_success': successful > 0,
        'development_has_success': final['success'] > 0,
        'development_has_headroom': max(initial['success'], final['success']) < .95}
    return {'passed': all(checks.values()), 'checks': checks,
        'failed_checks': [name for name, passed in checks.items() if not passed],
        'successful_training_episodes': successful,
        'training_episodes': sum(r['episodes'] for r in profile['training']),
        'initial_development_successes': sum(bool(r['won']) for r in initial['per_task']),
        'final_development_successes': sum(bool(r['won']) for r in final['per_task']),
        'development_tasks': len(final['per_task'])}


def rejection_message(profile):
    q = qualification(profile)
    return (f"Preparation did not qualify: {q['successful_training_episodes']}/{q['training_episodes']} "
            f"successful training episodes; {q['final_development_successes']}/{q['development_tasks']} "
            f"successful final development tasks. Failed checks: {', '.join(q['failed_checks'])}. "
            'The main study was not launched. See results/preparation_report.md; rerunning the same failed pilot will not fix this.')


def report_preparation(root, definition):
    """Historical reporting accepts the original code identity and verifies raw evidence."""
    from benchmarks.nonstationary.forked.state import file_digest
    root = Path(root)
    profile_path = root/'preparation/profile.json'
    profile = json.loads(profile_path.read_text())
    if profile['identity'] != definition['identity']:
        raise ValueError('Preparation belongs to another definition')
    verify_artifacts(root/'preparation', profile['artifacts'])
    q = qualification(profile)
    if q['passed'] != profile['passed']:
        raise ValueError('Preparation qualification and saved score evidence disagree')
    budget_path = root/'budget.json'
    budget = json.loads(budget_path.read_text()) if budget_path.exists() else None
    if budget is not None and budget['identity'] != definition['identity']:
        raise ValueError('Preparation budget belongs to another definition')
    spent = budget['spent_seconds'] if budget else 0.
    costs = workload_forecast(Protocol.from_dict(definition['protocol']), profile, spent)
    summary = {'definition_identity': definition['identity'], 'profile_sha256': file_digest(profile_path),
        'qualification': q, 'costs': costs, 'spent_seconds': spent, 'main_study_started': (root/'experiment.json').exists(),
        'interpretation': 'A failed small-panel pilot does not establish that EMPG or curiosity cannot work. '
                          'It does not provide a qualified starting point for this planned comparison. '
                          'Timings are a conservative forecast, not an actual completed-study duration.'}
    write_json(root/'results/preparation_summary.json', summary)
    lines = ['# Preparation diagnosis', '',
        f"Qualification: {'passed' if q['passed'] else 'failed'}.", '',
        f"Training successes: {q['successful_training_episodes']}/{q['training_episodes']}.",
        f"Development successes: {q['initial_development_successes']}/{q['development_tasks']} initially; "
        f"{q['final_development_successes']}/{q['development_tasks']} finally.",
        f"Full-state replay: {'passed' if q['checks']['replay_passed'] else 'failed'}.",
        f"Maximum-context memory check: {'passed' if q['checks']['memory_passed'] else 'failed'}.", '',
        f"Failed checks: {', '.join(q['failed_checks']) or 'none'}.", '',
        f"Minimum balanced-study forecast, including preparation: {costs['minimum_total_seconds']/3600:.2f} hours.",
        f"Required cap including the configured completion reserve: {costs['minimum_cap_hours_with_reserve']:.2f} hours.",
        f"Fits the declared budget: {'yes' if costs['minimum_fits'] else 'no'}.", '',
        summary['interpretation'], '',
        'Preserve this evidence. Establish baseline learnability and explicitly redesign the workload '
        'before another overnight comparison. Do not bypass the gate or reuse confirmation outcomes for tuning.']
    (root/'results/preparation_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return summary
