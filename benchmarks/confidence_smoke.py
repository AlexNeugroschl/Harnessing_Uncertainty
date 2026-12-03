"""Real-environment GPU check of EMPG plus uncertainty-conditioned curiosity.

Every arm gets the same initial model and first rollout batch. One update checks
the mechanism and its budget controls; it is not an efficacy experiment.
"""
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
import time

from benchmarks.artifacts import write_json
from benchmarks.process import run_process
from run_benchmarks import ROOT, launch_in_wsl

ARMS = ('empg', 'empg_cur_constant', 'empg_cur_uncertain', 'empg_cur_matched', 'empg_cur_shuffled')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='runs/confidence_curiosity/smoke')
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--hours', type=float, default=1.5)
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--report-only', action='store_true')
    p.add_argument('--worker-arm', choices=ARMS, help=argparse.SUPPRESS)
    p.add_argument('--tier', default='paper_optimized', help=argparse.SUPPRESS)
    return p


def arm_config(arm, root, seed):
    from benchmarks.common import load
    from empg.curiosity import CuriosityConfig
    cfg = load('empg', 'paper_optimized', [
        f'out_dir={root}', 'env.workers=0', 'train.iterations=1', 'train.games_per_iter=2',
        'train.group_size=4', 'train.max_steps=50', 'train.ppo_epochs=1',
        'train.mini_batch_size=0', 'train.mini_batches=2', 'train.shuffle=false',
        'train.save_every=0', 'train.lr=3e-6', 'policy.backend=vllm',
        'policy.stable_sampling=true', 'policy.vllm_batch_invariant=true',
        'policy.gen_batch_size=16', 'policy.vllm_max_num_seqs=16',
        'policy.max_prompt_tokens=2048', 'policy.max_new_tokens=512', 'policy.vllm_max_model_len=2560',
        'policy.micro_batch_tokens=2560', 'policy.deduplicate_responses=true',
        'policy.deduplicate_advantage_sign=true', 'policy.prefer_cached_model=true'], seed=seed)
    modes = {'empg': 'none', 'empg_cur_constant': 'none', 'empg_cur_uncertain': 'uncertain',
             'empg_cur_matched': 'uncertain_matched', 'empg_cur_shuffled': 'uncertain_shuffled'}
    if arm not in modes:
        raise ValueError('Unknown confidence-check arm')
    cur = CuriosityConfig(weight=0. if arm == 'empg' else .02, key='parsed', scope='episodic',
                          bonus='first_visit', mode='step', modulate=modes[arm])
    cur.validate()
    return replace(cfg, name=arm, advantage=replace(cfg.advantage, method='empg', curiosity=cur),
                   nonstationary=replace(cfg.nonstationary, enabled=False))


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def definition(args):
    import numpy as np
    from empg.config import config_dict
    from empg.envs.base import make_benchmark
    from benchmarks.nonstationary.calibration import execution_fingerprint
    from benchmarks.nonstationary.forked.protocol import fingerprint
    from benchmarks.nonstationary.forked.state import file_digest
    if args.seed < 0 or not math.isfinite(args.hours) or args.hours <= 0:
        raise ValueError('Invalid mechanism-check seed or deadline')
    root = Path(args.root).resolve()
    cfg = arm_config(ARMS[0], root, args.seed)
    benchmark = make_benchmark(cfg.benchmark, **cfg.env)
    try:
        available = benchmark.tasks('train')
        selected = np.random.default_rng(args.seed).choice(len(available), cfg.train.games_per_iter, replace=False)
        tasks = [available[i] for i in selected]
    finally:
        benchmark.close()
    files = [p for task in tasks for p in (Path(task), Path(task).parent/'traj_data.json') if p.exists()]
    result = {'schema': 1, 'arms': list(ARMS), 'seed': args.seed, 'hours': args.hours,
        'tasks': tasks, 'task_files': {str(p): file_digest(p) for p in files},
        'configs': {arm: config_dict(arm_config(arm, root, args.seed)) for arm in ARMS},
        'core_sha256': execution_fingerprint(), 'code': file_digest(Path(__file__)),
        'entrypoint_code': file_digest(ROOT/'run_confidence_smoke.py'),
        'interpretation': 'One-update paired mechanism smoke test on stationary ALFWorld training tasks; no held-out evaluation and no efficacy claim.'}
    result['identity'] = fingerprint(result)
    return result


def worker(root, study, arm):
    import numpy as np
    import torch
    from empg.envs.base import make_benchmark
    from empg.policy import LLMPolicy
    from empg.rollout import run_episodes
    from empg.trainer import seed_everything, update, gpu_memory_check
    from benchmarks.nonstationary.forked.engine import setup_execution
    from benchmarks.nonstationary.forked.evaluation import trajectory_digest
    from benchmarks.nonstationary.forked.state import object_digest, artifact_manifest
    from benchmarks.nonstationary.calibration import runtime_identity, execution_fingerprint
    setup_execution();seed_everything(study['seed'])
    cfg = arm_config(arm, root, study['seed'])
    policy = LLMPolicy(cfg.policy, seed=cfg.seed)
    benchmark = None
    try:
        benchmark = make_benchmark(cfg.benchmark, **cfg.env)
        initial = object_digest({n: p for n, p in policy.model.named_parameters() if p.requires_grad})
        groups = [i for i in range(len(study['tasks'])) for _ in range(cfg.train.group_size)]
        tasks = [task for task in study['tasks'] for _ in range(cfg.train.group_size)]
        stream = int(np.random.SeedSequence([cfg.seed, 1, 7]).generate_state(1)[0])
        started = time.perf_counter()
        with policy.sampling(stream):
            trajectories = run_episodes(policy, benchmark, tasks, groups, cfg.train.max_steps,
                cfg.train.success_reward, cfg.train.invalid_penalty,
                progress=lambda turn, active: print(f'{arm}: turn {turn}/50, {active} active', flush=True))
        rollout_seconds = time.perf_counter()-started
        digest = trajectory_digest(trajectories)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.train.lr,
                                      weight_decay=cfg.train.weight_decay, foreach=False)
        started = time.perf_counter()
        stats = update(policy, optimizer, trajectories, cfg, np.random.default_rng(29))
        torch.cuda.synchronize()
        if stats['optimizer_steps'] != 2 or not all(math.isfinite(stats[k]) for k in ['pg_loss','kl','grad_norm','adv_std']):
            raise RuntimeError('Mechanism check produced invalid optimizer state')
        result = {'identity': study['identity'], 'arm': arm, 'initial_weights_sha256': initial,
                  'trajectory_sha256': digest, 'runtime': runtime_identity(cfg),
                  'rollout_seconds': rollout_seconds, 'update_seconds': time.perf_counter()-started,
                  'metrics': finite_json(stats), **gpu_memory_check()}
        if execution_fingerprint() != study['core_sha256']:
            raise ValueError('Numerical code changed during the mechanism check')
        directory = root/'arms'/arm
        policy.save(str(directory/'adapter'))
        write_json(directory/'trajectories.json', [{'task': t.task, 'won': t.won,
            'init_key': t.init_keys.get('parsed'), 'steps': [{'action': s.action, 'response': s.text,
                'observation': s.obs, 'state_key': s.state_keys.get('parsed'), 'entropy': s.entropy,
                'diagnostics': s.diagnostics} for s in t.steps]} for t in trajectories])
        result['artifacts'] = {name: value for name, value in artifact_manifest(directory).items() if name != 'result.json'}
        write_json(directory/'result.json', result)
        return result
    finally:
        if benchmark is not None:
            benchmark.close()
        policy.close()


def report(root, study):
    import numpy as np
    from benchmarks.nonstationary.forked.state import file_digest
    from benchmarks.nonstationary.adaptation_diagnostic import check_runtime
    rows = []
    for arm in study['arms']:
        path = root/'arms'/arm/'result.json'
        if path.exists():
            row = json.loads(path.read_text())
            if row['arm'] != arm:
                raise ValueError('Mechanism evidence has a different arm label')
            rows.append(row)
    if any(row['identity'] != study['identity'] for row in rows):
        raise ValueError('Mechanism evidence belongs to a different study')
    for row in rows:
        directory = root/'arms'/row['arm']
        if not row.get('artifacts') or any(
                not (directory/name).is_file() or file_digest(directory/name) != value
                for name, value in row['artifacts'].items()):
            raise ValueError('Saved mechanism evidence is missing or changed')
        check_runtime(rows[0]['runtime'], row['runtime'])
    paired = len({r['initial_weights_sha256'] for r in rows}) <= 1 and len({r['trajectory_sha256'] for r in rows}) <= 1
    if not paired:
        raise RuntimeError('Arms did not share identical initial weights and rollout data')
    controls = {r['arm']: r for r in rows}
    if all(arm in controls for arm in ('empg_cur_uncertain','empg_cur_matched','empg_cur_shuffled')):
        budgets = [controls[a]['metrics']['curiosity_budget_by_trajectory'] for a in
                   ('empg_cur_uncertain','empg_cur_matched','empg_cur_shuffled')]
        if any(not np.allclose(budgets[0], b, atol=1e-12, rtol=1e-12) for b in budgets[1:]):
            raise RuntimeError('Paired counterfactual arms did not receive equal trajectory-level curiosity budgets')
    result = {'identity': study['identity'], 'complete': len(rows) == len(study['arms']),
              'paired_initialization_and_rollouts': paired, 'runs': rows, 'interpretation': study['interpretation']}
    active = all(arm in controls and sum(controls[arm]['metrics'].get('curiosity_budget_by_trajectory', [])) > 0
                 and controls[arm]['metrics'].get('intrinsic_effective_abs', 0.) > 0
                 for arm in ('empg_cur_uncertain','empg_cur_matched','empg_cur_shuffled'))
    result['mechanism_exercised'] = active
    result['readiness'] = ('active_curiosity_signal' if active else 'incomplete_or_inactive_curiosity_signal')
    write_json(root/'results/summary.json', result)
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if os.name == 'nt':
        from benchmarks.nonstationary.adaptation_diagnostic import ac_connected
        if '--plan-only' not in argv and '--report-only' not in argv and not ac_connected():
            raise RuntimeError('Connect AC power before running the GPU mechanism check')
        return launch_in_wsl(['--tier', 'paper_optimized', *argv], entrypoint='run_confidence_smoke.py')
    os.chdir(ROOT)
    os.environ.setdefault('PYTHONHASHSEED', '0')
    args = parser().parse_args(argv)
    root = Path(args.root).resolve()
    if args.report_only:
        from benchmarks.nonstationary.forked.protocol import fingerprint
        study = json.loads((root/'experiment.json').read_text())
        if study['identity'] != fingerprint({k: v for k, v in study.items() if k != 'identity'}):
            raise ValueError('Saved mechanism definition changed')
        report(root, study);return 0
    study = definition(args)
    path = root/'experiment.json'
    if path.exists() and json.loads(path.read_text()) != study:
        raise ValueError('Mechanism code, configuration or task data changed; use a fresh root')
    write_json(path, study)
    if args.plan_only:
        print(json.dumps(study, indent=2));return 0
    if args.worker_arm:
        worker(root, study, args.worker_arm);return 0
    started = time.monotonic()
    status = {'status': 'running', 'identity': study['identity']}
    try:
        for arm in ARMS:
            status['arm'] = arm;write_json(root/'system_run.json', status)
            if not (root/'arms'/arm/'result.json').exists():
                run_process([sys.executable, '-u', 'run_confidence_smoke.py', '--root', str(root),
                             '--seed', str(args.seed), '--hours', str(args.hours), '--worker-arm', arm],
                            timeout=max(0., args.hours*3600-(time.monotonic()-started)))
            report(root, study)
        status['status'] = 'complete'
    except BaseException as error:
        status.update(status='failed', error=str(error));raise
    finally:
        status['seconds'] = time.monotonic()-started
        write_json(root/'system_run.json', status)
    return 0
