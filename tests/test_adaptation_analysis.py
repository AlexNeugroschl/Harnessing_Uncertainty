from benchmarks.artifacts import write_json
from benchmarks.nonstationary.adaptation_analysis import analyze


def write_seed(root, seed):
    for update in (8, 16):
        cells = []
        for split in ('train', 'valid_seen'):
            for temperature in (.4, 1.):
                success = (.1 if update == 8 else .7)+(0.1 if temperature == 1. else 0.)
                cells.append({'split': split, 'temperature': temperature,
                              'success': success, 'env_return': success-0.5})
        write_json(root/f's{seed}'/'evaluations'/f'u{update:04d}.json',
                   {'identity': 'test', 'seed': seed, 'post_update': update, 'cells': cells})


def test_paired_diagnostic_effects_require_the_whole_fixed_seed_cohort(tmp_path):
    write_json(tmp_path/'experiment.json', {'identity': 'test', 'protocol': {'seeds': [10, 11, 12]},
        'updates': 16, 'checkpoints': [0, 8, 16], 'splits': ['train', 'valid_seen'], 'temperatures': [.4, 1.]})
    write_seed(tmp_path, 10);write_seed(tmp_path, 11)
    assert analyze(tmp_path, plot=False)['effects'] == []
    write_seed(tmp_path, 12)
    effects = analyze(tmp_path, plot=False)['effects']
    duration = [r for r in effects if r['kind'] == 'duration']
    assert len(duration) == 4  # 16 appears only once when it is also the endpoint.
    assert all(abs(r['mean_success_delta']-.6) < 1e-12 for r in duration)
    assert all(r['seeds'] == [10, 11, 12] for r in effects)
