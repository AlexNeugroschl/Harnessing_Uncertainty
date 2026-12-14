"""Paired training, per-round transactions and chunked observer evaluations."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks.artifacts import write_json
from benchmarks.confidence.engine import Engine as BaseEngine, execution_identity
from benchmarks.confidence.protocol import digest, verify_artifacts
from benchmarks.nonstationary.adaptation_diagnostic import latest_snapshot, prune_snapshots, check_runtime
from benchmarks.nonstationary.forked.evaluation import trajectory_digest
from benchmarks.nonstationary.forked.state import object_digest, save_state, file_digest, artifact_manifest
from empg.rollout import run_episodes
from empg.trainer import update, gpu_memory_check
from . import method
from .policy import ActionPolicy
from .protocol import Design, config, final_temperatures
from .storage import require_time, write_audit, evaluate_cell, save_adapter, immutable_manifest
from .diagnostics import round_diagnostics


class Engine(BaseEngine):
    def __init__(self, cfg, study):
        if not torch.cuda.is_available():
            raise RuntimeError('The native allocation study requires CUDA in the WSL empg-vllm environment')
        super().__init__(cfg, study, policy_class=ActionPolicy)

    def round(self, arm, iteration, *, task=None):
        cfg = self.cfg
        task = task or self.study['schedules'][str(cfg.seed)][iteration-1]
        self.policy.clear_measurements()
        sampling_seed = int(np.random.SeedSequence([cfg.seed, iteration, 7]).generate_state(1)[0])
        started = time.perf_counter()
        print(f'{arm}, seed {cfg.seed}, round {iteration}: 4 executed episodes + 4 independent probes per step', flush=True)
        with self.policy.sampling(sampling_seed):
            trajectories = run_episodes(self.policy, self.bench, [task]*4, [0]*4,
                cfg.train.max_steps, cfg.train.success_reward, cfg.train.invalid_penalty,
                progress=lambda turn, active: print(f'  turn {turn}/50: {active} active', flush=True))
        rollout_seconds = time.perf_counter()-started
        started = time.perf_counter()
        stats = update(self.policy, self.optimizer, trajectories, cfg, self.update_rng, iteration,
            intrinsic_provider=lambda ts: method.bonuses(ts, self.policy.measurements, cfg, arm, iteration))
        torch.cuda.synchronize()
        update_seconds = time.perf_counter()-started
        if stats['optimizer_steps'] != 2 or not all(math.isfinite(stats[k]) for k in
                ('pg_loss', 'kl', 'grad_norm', 'entropy_mean', 'adv_std')):
            raise RuntimeError('Invalid native training update')
        n, token, action, tr, records = method.arrays(trajectories, self.policy.measurements,
                                                   cfg.advantage.entropy_eps)
        values = method.bonuses(trajectories, self.policy.measurements, cfg, arm, iteration)
        failed = np.asarray([bool(s.diagnostics.get('failed')) for t in trajectories for s in t.steps])
        probe_tokens = sum(len(r) for row in records for r in row['probe_response_ids'])
        row = {**stats, 'iteration': iteration, 'tasks': [task], 'rollout_seed': sampling_seed,
            'trajectory_sha256': trajectory_digest(trajectories),
            'probe_sha256': object_digest(self.policy.measurements),
            't_rollout': rollout_seconds, 't_update': update_seconds,
            't_probes': self.policy.probe_seconds, 'probe_response_tokens': probe_tokens,
            'executed_response_tokens': sum(len(s.response_ids) for t in trajectories for s in t.steps),
            'action_entropy_mean': float(action.mean()),
            'token_action_absolute_difference': float(np.abs(token-action).mean()),
            'action_entropy_failed': float(action[failed].mean()) if failed.any() else None,
            'action_entropy_nonfailed': float(action[~failed].mean()) if (~failed).any() else None,
            'probe_invalid_rate': sum(r['invalid_probes'] for r in records)/(4*len(records)),
            'probe_truncation_rate': sum(r['truncated_probes'] for r in records)/(4*len(records)),
            'probe_split_half_absolute_difference': float(np.mean([abs(method.action_entropy(r['commands'][:2])-
                method.action_entropy(r['commands'][2:])) for r in records])),
            'raw_bonus_by_trajectory': np.bincount(tr, weights=values).tolist(),
            'target_bonus_by_trajectory': (cfg.advantage.curiosity.weight*np.bincount(tr, weights=n)).tolist(),
            'mechanism': round_diagnostics(trajectories, self.policy.measurements, cfg),
            'coverage_fallback': method.coverage_fallback(trajectories, cfg)[1] if arm == 'covgpo' else None,
            **gpu_memory_check()}
        if arm == 'covgpo':
            # This arm supplies a signed advantage replacement, not a positive
            # novelty budget, so the budget-conservation audit does not apply.
            row['target_bonus_by_trajectory'] = None
        row = {k: None if isinstance(v, (float, np.floating)) and not math.isfinite(v) else v
               for k, v in row.items()}
        return row, trajectories


def directory_for(root, arm, seed):
    return Path(root)/'branches'/f'{arm}_s{seed}'


def verify_trained(directory, study):
    directory = Path(directory)
    marker = json.loads((directory/'trained.json').read_text())
    if (marker['identity'] != study['identity'] or marker['rounds'] != study['design']['rounds']
            or directory.name != f"{marker['arm']}_s{marker['seed']}"):
        raise ValueError('Training completion belongs to another condition')
    verify_artifacts(directory, marker['artifacts'])
    return marker


def verify_complete(directory, study):
    directory = Path(directory)
    marker = json.loads((directory/'complete.json').read_text())
    if marker['identity'] != study['identity']:
        raise ValueError('Completion belongs to another study')
    verify_artifacts(directory, marker['artifacts'])
    verify_trained(directory, study)
    return marker


def initial_state(engine, root, study, seed):
    from benchmarks.nonstationary.forked.state import load_state
    state = engine.capture([])
    if object_digest(state['weights']) != study['initial_weights_sha256'] or state['optimizer']['state']:
        raise ValueError('Study did not load the common SFT tensors with fresh Adam')
    path = Path(root)/'initials'/f's{seed}'/'state.pt'
    identity = digest({'study': study['identity'], 'seed': seed})
    if path.with_suffix('.json').exists():
        previous, _ = load_state(path, identity)
        if object_digest(previous) != object_digest(state):
            raise ValueError('Fresh-process initialization differs across paired conditions')
        return previous
    save_state(path, state, {'identity': identity, 'post_update': 0})
    return state


def checkpoint_evaluations(engine, state, directory, study, iteration, deadline):
    save_adapter(engine, state, directory/'adapters'/f'u{iteration:04d}', study)
    base = directory/'evaluations'/f'u{iteration:04d}'
    evaluate_cell(engine, state, study['tasks']['development'], 1., base/'development_t1', study, deadline=deadline)
    if iteration == study['design']['rounds']:
        tasks = study['tasks']['train_probe_by_seed'][str(engine.cfg.seed)]
        evaluate_cell(engine, state, tasks, 1., base/'train_probe_t1', study, deadline=deadline)
        if study['design']['stage'] == 'overnight':
            evaluate_cell(engine, state, study['tasks']['development'], .4, base/'development_t04', study, deadline=deadline)


def train_branch(root, study, arm, seed, target, deadline=None):
    design = Design.from_dict(study['design'])
    if seed not in design.seeds or arm not in study['arms'] or target not in study['blocks']:
        raise ValueError('Worker is outside the fixed workload')
    directory = directory_for(root, arm, seed)
    if (directory/'trained.json').exists():
        return verify_trained(directory, study)
    cfg = config(root, study['source'], arm, seed, design)
    engine = Engine(cfg, study)
    try:
        check_runtime(study['runtime'], execution_identity(cfg))
        initial = initial_state(engine, root, study, seed)
        state_id = digest({'study': study['identity'], 'seed': seed, 'arm': arm})
        header = {'identity': study['identity'], 'arm': arm, 'seed': seed,
                  'state_sha256': object_digest(initial), 'weights_sha256': object_digest(initial['weights'])}
        if (directory/'initial.json').exists() and json.loads((directory/'initial.json').read_text()) != header:
            raise ValueError('Branch initialization changed')
        write_json(directory/'initial.json', header)
        previous = latest_snapshot(directory, state_id)
        state, iteration = (previous[0], previous[1]['post_update']) if previous else (initial, 0)
        if len(state['history']) != iteration:
            raise ValueError('Committed history length disagrees with optimizer checkpoint')
        engine.restore(state)
        history = list(state['history'])
        for row in history:
            if file_digest(directory/row['audit_path']) != row['audit_sha256']:
                raise ValueError('Committed raw rollout audit changed')
        write_json(directory/'metrics.json', history)
        if iteration in study['checkpoints'][1:]:
            checkpoint_evaluations(engine, state, directory, study, iteration, deadline)
        for current in range(iteration+1, target+1):
            require_time(deadline, study['forecast']['round_reserve_seconds'])
            row, trajectories = engine.round(arm, current)
            audit = directory/'audits'/f'u{current:04d}.json.gz'
            row['audit_path'] = audit.relative_to(directory).as_posix()
            row['audit_sha256'] = write_audit(audit, trajectories, engine.policy.measurements)
            history.append(row)
            state = engine.capture(history)
            save_state(directory/'snapshots'/f'u{current:04d}'/'state.pt', state,
                       {'identity': state_id, 'post_update': current, 'initial_sha256': header['state_sha256']})
            prune_snapshots(directory, {current-1, current}, state_id)
            write_json(directory/'metrics.json', history)
            write_json(directory/'status.json', {'identity': study['identity'], 'post_update': current})
            print(f'Committed round {current}/{design.rounds}', flush=True)
            if current in study['checkpoints'][1:]:
                checkpoint_evaluations(engine, state, directory, study, current, deadline)
        if len(history) == design.rounds:
            marker = {'identity': study['identity'], 'seed': seed, 'arm': arm, 'rounds': design.rounds,
                'initial_sha256': header['state_sha256'], 'first_rollout_sha256': history[0]['trajectory_sha256'],
                'first_probe_sha256': history[0]['probe_sha256'], 'artifacts': immutable_manifest(directory)}
            write_json(directory/'trained.json', marker)
            if design.stage == 'overnight':
                write_json(directory/'complete.json', {'identity': study['identity'], 'artifacts': artifact_manifest(directory)})
            return marker
        return None
    finally:
        engine.close()


def frozen_baseline(root, study, *, confirmation=False, deadline=None):
    design = Design.from_dict(study['design'])
    if confirmation:
        assert_all_trained(root, study)
    cfg = config(root, study['source'], 'empg', design.pilot_seed, design)
    engine = Engine(cfg, study)
    try:
        check_runtime(study['runtime'], execution_identity(cfg))
        state = engine.capture([])
        if object_digest(state['weights']) != study['initial_weights_sha256']:
            raise ValueError('Frozen baseline differs from the source SFT policy')
        if confirmation:
            for temperature in (1., .4):
                evaluate_cell(engine, state, study['tasks']['confirmation'], temperature,
                    Path(root)/'frozen'/f'confirmation_t{temperature}', study, deadline=deadline)
        else:
            for temperature in (1., .4):
                evaluate_cell(engine, state, study['tasks']['development'], temperature,
                    Path(root)/'frozen'/f'development_t{temperature}', study, deadline=deadline)
            for seed in design.seeds:
                evaluate_cell(engine, state, study['tasks']['train_probe_by_seed'][str(seed)], 1.,
                    Path(root)/'frozen'/f'train_probe_s{seed}', study, deadline=deadline)
    finally:
        engine.close()


def assert_all_trained(root, study):
    barrier = Path(root)/'training_complete.json'
    if barrier.exists():
        marker = json.loads(barrier.read_text())
        if marker['identity'] != study['identity']:
            raise ValueError('Held-out evaluation barrier belongs to another study')
        verify_artifacts(root, marker['artifacts'])
        return
    artifacts = {}
    for seed in study['design']['seeds']:
        for arm in study['arms']:
            directory = directory_for(root, arm, seed)
            verify_trained(directory, study)
            path = directory/'trained.json'
            artifacts[path.relative_to(root).as_posix()] = file_digest(path)
    write_json(barrier, {'identity': study['identity'], 'artifacts': artifacts})


def confirm_branch(root, study, arm, seed, deadline=None):
    assert_all_trained(root, study)
    directory = directory_for(root, arm, seed)
    if (directory/'complete.json').exists():
        return verify_complete(directory, study)
    design = Design.from_dict(study['design'])
    cfg = config(root, study['source'], arm, seed, design)
    engine = Engine(cfg, study)
    try:
        check_runtime(study['runtime'], execution_identity(cfg))
        state_id = digest({'study': study['identity'], 'seed': seed, 'arm': arm})
        state, marker = latest_snapshot(directory, state_id)
        if marker['post_update'] != design.rounds:
            raise ValueError('Confirmation requires final trained weights')
        engine.restore(state)
        for temperature in final_temperatures(arm, design):
            evaluate_cell(engine, state, study['tasks']['confirmation'], temperature,
                directory/'confirmation'/f't{temperature}', study, deadline=deadline)
        write_json(directory/'complete.json', {'identity': study['identity'], 'artifacts': artifact_manifest(directory)})
    finally:
        engine.close()
