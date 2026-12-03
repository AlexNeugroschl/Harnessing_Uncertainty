"""Summarize duration/temperature diagnostics without changing their artifacts."""
import argparse
import json
from pathlib import Path
import statistics
import os
import sys

from benchmarks.artifacts import write_json


def analyze(root, *, plot=True):
    root = Path(root)
    experiment = json.loads((root/'experiment.json').read_text())
    seeds = experiment['protocol']['seeds']
    lookup = {}
    for seed in seeds:
        for path in sorted((root/f's{seed}'/'evaluations').glob('u*.json')):
            panel = json.loads(path.read_text())
            if panel['identity'] != experiment['identity'] or panel['seed'] != seed:
                raise ValueError('Evaluation belongs to a different diagnostic')
            for cell in panel['cells']:
                key = (seed, panel['post_update'], cell['split'], cell['temperature'])
                if key in lookup:
                    raise ValueError('Duplicate diagnostic cell')
                lookup[key] = cell
    effects = []
    # Only summarize effects when the entire fixed cohort has both cells.
    for split in experiment['splits']:
        for temperature in experiment['temperatures']:
            for endpoint in sorted({16, 24, experiment['updates']}):
                if endpoint not in experiment['checkpoints']:
                    continue
                pairs = [(lookup.get((s, 8, split, temperature)), lookup.get((s, endpoint, split, temperature))) for s in seeds]
                if not all(a is not None and b is not None for a, b in pairs):
                    continue
                effects.append({'kind': 'duration', 'split': split, 'temperature': temperature,
                    'from_update': 8, 'to_update': endpoint,
                    'success_seed_deltas': [b['success']-a['success'] for a, b in pairs],
                    'return_seed_deltas': [b['env_return']-a['env_return'] for a, b in pairs]})
        for update in experiment['checkpoints']:
            pairs = [(lookup.get((s, update, split, .4)), lookup.get((s, update, split, 1.))) for s in seeds]
            if all(a is not None and b is not None for a, b in pairs):
                effects.append({'kind': 'temperature', 'split': split, 'post_update': update,
                    'from_temperature': .4, 'to_temperature': 1.,
                    'success_seed_deltas': [b['success']-a['success'] for a, b in pairs],
                    'return_seed_deltas': [b['env_return']-a['env_return'] for a, b in pairs]})
    for effect in effects:
        effect['seeds'] = seeds
        effect['mean_success_delta'] = statistics.mean(effect['success_seed_deltas'])
        effect['mean_return_delta'] = statistics.mean(effect['return_seed_deltas'])
    result = {'identity': experiment['identity'], 'expected_seeds': seeds,
              'observed_cells': len(lookup), 'effects': effects,
              'note': 'Development-only diagnostics. Repeated evaluations are averaged within each model; only complete fixed-seed cohorts enter paired effects.'}
    write_json(root/'results/diagnostic_effects.json', result)
    if lookup and plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        colors = {.4: 'tab:blue', 1.: 'tab:orange'}
        for axis, split in zip(axes, experiment['splits']):
            for temperature in experiment['temperatures']:
                for seed in seeds:
                    points = [(u, lookup[(seed, u, split, temperature)]['success'])
                              for u in experiment['checkpoints'] if (seed, u, split, temperature) in lookup]
                    if points:
                        axis.plot([p[0] for p in points], [p[1] for p in points], marker='.',
                                  alpha=.55, color=colors[temperature], label=f'T={temperature:g}, seed {seed}')
            axis.set(xlabel='Post-change training round', ylabel='Success', title=split, ylim=(-.02, 1.02))
            axis.grid(alpha=.2);axis.legend(fontsize=7)
        fig.tight_layout();fig.savefig(root/'results/duration_temperature.png', dpi=160);plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='runs/nonstationary/adaptation_diagnostic')
    parser.add_argument('--tier', default='novelgym_fork', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.name == 'nt':
        from run_benchmarks import ROOT, launch_in_wsl
        from run_adaptation_diagnostic import linux_path
        root = Path(args.root)
        root = root.resolve() if root.is_absolute() else (ROOT/root).resolve()
        return launch_in_wsl(['benchmarks.nonstationary.adaptation_analysis', '--tier', 'novelgym_fork',
                              '--root', linux_path(root)], entrypoint='-m')
    print(json.dumps(analyze(args.root), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
