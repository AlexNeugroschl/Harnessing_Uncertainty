"""Native GPU workers with complete optimizer/RNG resume and observer evaluation."""
from dataclasses import replace
import json
import importlib.metadata
import math
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks.artifacts import write_json
from benchmarks.nonstationary.adaptation_diagnostic import latest_snapshot, prune_snapshots, check_runtime
from benchmarks.nonstationary.forked.engine import setup_execution, memory_trajectories
from benchmarks.nonstationary.forked.evaluation import trajectory_digest
from benchmarks.nonstationary.forked.state import (
    capture, restore, object_digest, save_state, artifact_manifest, file_digest,
)
from benchmarks.nonstationary.calibration import runtime_identity
from empg.envs.base import make_benchmark
from empg.policy import LLMPolicy
from empg.rollout import run_episodes
from empg.trainer import seed_everything, update, gpu_memory_check
from .protocol import Protocol, arm_config, digest, verify_artifacts
from .preparation import PreparationRejected, qualification, rejection_message


def execution_identity(cfg):
    runtime = runtime_identity(cfg)
    # The environment and optimizer libraries are part of the numerical method.
    runtime['packages'] = {name: importlib.metadata.version(name) for name in
                           ('alfworld', 'textworld', 'transformers', 'peft', 'numpy', 'triton')}
    source = Path(runtime['resolved_model_source'])
    runtime['base_model_files'] = {p.name: file_digest(p) for p in sorted(source.iterdir())
        if p.is_file() and (p.suffix in ('.safetensors', '.json') or p.name == 'merges.txt')}
    if not any(name.endswith('.safetensors') for name in runtime['base_model_files']):
        raise ValueError('Missing pinned base-model tensor files')
    return runtime


class Engine:
    def __init__(self, cfg, study, *, policy_class=None):
        setup_execution()
        seed_everything(cfg.seed)
        started = time.perf_counter()
        self.cfg, self.study = cfg, study
        self.policy = (policy_class or LLMPolicy)(cfg.policy, seed=cfg.seed)
        self.bench = None
        try:
            if cfg.train.initial_adapter:
                from empg.config import adapter_fingerprint
                if adapter_fingerprint(cfg.train.initial_adapter) != cfg.train.initial_adapter_sha256:
                    raise ValueError('Initial adapter fingerprint changed')
                self.policy.load_adapter(cfg.train.initial_adapter)
                if study.get('reference_policy') == 'initial_adapter':
                    self.policy.freeze_reference()
            self.bench = make_benchmark(cfg.benchmark, **cfg.env)
            self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay, foreach=False)
            self.task_rng = np.random.default_rng(cfg.seed)
            self.update_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 1]))
            with self.policy.generation():
                pass
            self.startup_seconds = time.perf_counter()-started
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            if self.bench is not None:
                self.bench.close()
        finally:
            self.policy.close()

    def capture(self, history):
        return capture(self.policy, self.optimizer, self.task_rng, self.update_rng, history)

    def restore(self, state):
        restore(state, self.policy, self.optimizer, self.task_rng, self.update_rng)

    def step(self, iteration):
        cfg, tc = self.cfg, self.cfg.train
        chosen = self.task_rng.choice(len(self.study['tasks']['train']), tc.games_per_iter, replace=False)
        selected = [self.study['tasks']['train'][i] for i in chosen]
        tasks = [task for task in selected for _ in range(tc.group_size)]
        groups = [i for i in range(len(selected)) for _ in range(tc.group_size)]
        sampling_seed = int(np.random.SeedSequence([cfg.seed, iteration, 7]).generate_state(1)[0])
        print(f'{cfg.name}, seed {cfg.seed}, round {iteration}: {len(tasks)} training episodes', flush=True)
        started = time.perf_counter()
        with self.policy.sampling(sampling_seed):
            trajectories = run_episodes(self.policy, self.bench, tasks, groups, tc.max_steps,
                tc.success_reward, tc.invalid_penalty,
                progress=lambda turn, active: print(f'  turn {turn}/50: {active} active', flush=True))
        rollout_seconds = time.perf_counter()-started
        trajectory_hash = trajectory_digest(trajectories)
        started = time.perf_counter()
        stats = update(self.policy, self.optimizer, trajectories, cfg, self.update_rng, iteration=iteration)
        torch.cuda.synchronize()
        if stats['optimizer_steps'] != 2 or not all(math.isfinite(stats[k]) for k in
                ('pg_loss', 'kl', 'grad_norm', 'entropy_mean', 'adv_std')):
            raise RuntimeError('Invalid fixed-budget optimizer update')
        return {**stats, 'iteration': iteration, 'tasks': selected, 'rollout_seed': sampling_seed,
                'trajectory_sha256': trajectory_hash, 't_rollout': rollout_seconds,
                't_update': time.perf_counter()-started, **gpu_memory_check()}


def observe(engine, state, tasks, temperature, sampling_seed):
    """A fixed panel; never advances training state or the training sampling stream."""
    before = object_digest(state)
    engine.restore(state)
    original_cfg = engine.policy.cfg
    records = []
    started = time.perf_counter()
    try:
        engine.policy.cfg = replace(original_cfg, temperature=temperature)
        with engine.policy.sampling(sampling_seed), engine.policy.generation():
            for start in range(0, len(tasks), engine.cfg.eval.batch_envs):
                chunk = tasks[start:start+engine.cfg.eval.batch_envs]
                trajectories = run_episodes(engine.policy, engine.bench, chunk, list(range(len(chunk))),
                    engine.cfg.eval.max_steps, engine.cfg.train.success_reward, engine.cfg.train.invalid_penalty,
                    progress=lambda turn, active: print(f'  eval turn {turn}/50: {active} active', flush=True))
                for tr in trajectories:
                    records.append({'task': tr.task, 'type': engine.bench.task_type(tr.task),
                        'won': tr.won, 'steps': len(tr.steps), 'invalid': tr.n_invalid,
                        'failed_actions': sum(bool(s.diagnostics.get('failed')) for s in tr.steps)})
    finally:
        engine.policy.cfg = original_cfg
        engine.restore(state)
    if object_digest(engine.capture(state['history'])) != before:
        raise RuntimeError('Evaluation altered full training state')
    return {'temperature': temperature, 'sampling_seed': sampling_seed,
            'success': float(np.mean([r['won'] for r in records])), 'per_task': records,
            'seconds': time.perf_counter()-started, 'state_sha256': before}


def evaluate_checkpoint(engine, state, directory, study, iteration, *, final=False):
    path = directory/'evaluations'/f'u{iteration:04d}.json'
    signature = object_digest(state)
    if path.exists():
        data = json.loads(path.read_text())
        if (data['identity'] != study['identity'] or data['state_sha256'] != signature
                or data['iteration'] != iteration):
            raise ValueError('Evaluation checkpoint identity changed')
        verify_artifacts(directory, data['artifacts'])
        return data
    protocol = Protocol.from_dict(study['protocol'])
    cells = [{'split': 'valid_seen', **observe(engine, state, study['tasks']['development'], 1., protocol.sampling_seed)}]
    if final:
        for temperature in (1., .4):
            cells.append({'split': 'valid_unseen', **observe(engine, state,
                study['tasks']['confirmation'], temperature, protocol.sampling_seed)})
    adapter = directory/'adapters'/f'u{iteration:04d}'
    engine.policy.save(str(adapter))
    artifacts = {f'adapters/u{iteration:04d}/{k}': v for k, v in artifact_manifest(adapter).items()}
    result = {'identity': study['identity'], 'iteration': iteration, 'state_sha256': signature,
              'cells': cells, 'artifacts': artifacts}
    write_json(path, result)
    return result


def verify_branch(directory, study, seed, arm):
    marker = json.loads((directory/'complete.json').read_text())
    if (marker['identity'] != study['identity'] or marker['seed'] != seed or marker['arm'] != arm
            or marker['updates'] != study['workload']['updates']
            or marker['optimizer_steps'] != 2*study['workload']['updates']):
        raise ValueError('Branch completion belongs to a different condition')
    verify_artifacts(directory, marker['artifacts'])
    return marker


def run_branch(root, study, seed, arm, target, *, cfg=None):
    total = study['workload']['updates']
    if target not in study['workload']['checkpoints'][1:]:
        raise ValueError('Worker target is not a frozen checkpoint')
    directory = root/'branches'/f'{arm}_s{seed}'
    if (directory/'complete.json').exists():
        return verify_branch(directory, study, seed, arm)
    cfg = cfg if cfg is not None else arm_config(arm, root, seed, total)
    engine = Engine(cfg, study)
    try:
        runtime = execution_identity(cfg)
        check_runtime(study['runtime'], runtime)
        state_id = digest({'study': study['identity'], 'seed': seed, 'arm': arm})
        previous = latest_snapshot(directory, state_id)
        if previous:
            state, marker = previous
            iteration = marker['post_update']
            engine.restore(state)
            header = json.loads((directory/'initial.json').read_text())
            if header['identity'] != study['identity'] or marker['initial_sha256'] != header['state_sha256']:
                raise ValueError('Initial state and checkpoint ownership disagree')
        else:
            iteration = 0
            state = engine.capture([])
            header = {'identity': study['identity'], 'seed': seed, 'arm': arm,
                      'state_sha256': object_digest(state), 'weights_sha256': object_digest(state['weights']),
                      'runtime': runtime}
            existing = directory/'initial.json'
            if existing.exists() and json.loads(existing.read_text()) != header:
                raise ValueError('Initialization changed during resume')
            write_json(existing, header)
            save_state(directory/'snapshots/u0000/state.pt', state,
                       {'identity': state_id, 'post_update': 0, 'initial_sha256': header['state_sha256']})
        history = list(state['history'])
        if (study.get('initial_weights_sha256')
                and header['weights_sha256'] != study['initial_weights_sha256']):
            raise ValueError('Paired branch did not start from the verified common adapter')
        if len(history) != iteration:
            raise ValueError('Checkpoint round and optimizer history disagree')
        # One shared initial panel per seed; the state must match across arms.
        base = root/'baselines'/f's{seed}.json'
        if base.exists():
            data = json.loads(base.read_text())
            if data['identity'] != study['identity'] or data['initial_sha256'] != header['state_sha256']:
                raise ValueError('Paired arms have different initial full states')
        elif iteration == 0:
            p = Protocol.from_dict(study['protocol'])
            score = observe(engine, state, study['tasks']['development'], 1., p.sampling_seed)
            write_json(base, {'identity': study['identity'], 'initial_sha256': header['state_sha256'], **score})
        else:
            raise ValueError('Missing shared initial evaluation for resumed branch')
        # Recover observer work interrupted after committing a training update.
        if iteration in study['workload']['checkpoints'][1:]:
            evaluate_checkpoint(engine, state, directory, study, iteration, final=iteration == total)
        for current in range(iteration+1, target+1):
            row = engine.step(current)
            history.append(row)
            started = time.perf_counter()
            state = engine.capture(history)
            save_state(directory/'snapshots'/f'u{current:04d}'/'state.pt', state,
                {'identity': state_id, 'post_update': current, 'initial_sha256': header['state_sha256']})
            prune_snapshots(directory, {0, current-1, current}, state_id)
            print(f'  saved round {current} in {time.perf_counter()-started:.1f}s', flush=True)
            write_json(directory/'metrics.json', history)
            write_json(directory/'status.json', {'status': 'running', 'post_update': current,
                                               'identity': study['identity']})
            if current in study['workload']['checkpoints'][1:]:
                evaluate_checkpoint(engine, state, directory, study, current, final=current == total)
        # Re-publish metrics from the committed state after a partially published update.
        write_json(directory/'metrics.json', history)
        finished = len(history) == total
        write_json(directory/'status.json', {'status': 'complete' if finished else 'midpoint_complete',
                                           'post_update': len(history), 'identity': study['identity']})
        if finished:
            marker = {'identity': study['identity'], 'seed': seed, 'arm': arm, 'updates': total,
                'initial_sha256': header['state_sha256'], 'first_rollout_sha256': history[0]['trajectory_sha256'],
                'baseline_sha256': file_digest(base),
                'optimizer_steps': sum(r['optimizer_steps'] for r in history),
                'artifacts': artifact_manifest(directory)}
            write_json(directory/'complete.json', marker)
            return marker
        return None
    finally:
        engine.close()


def prepare(root, definition):
    """Independent baseline pilot, replay, and maximum-context memory qualification."""
    p = Protocol.from_dict(definition['protocol'])
    cfg = arm_config('empg', root, p.pilot_seed, p.pilot_updates)
    engine = Engine(cfg, definition)
    output = root/'preparation'
    try:
        initial = engine.capture([])
        initial_score = observe(engine, initial, definition['tasks']['calibration'], 1., p.sampling_seed)
        # Maximum context follows the identical scoring, entropy and optimizer path.
        torch.cuda.reset_peak_memory_stats()
        memory_stats = update(engine.policy, engine.optimizer,
            memory_trajectories(cfg.policy.max_prompt_tokens, cfg.policy.max_new_tokens), cfg,
            np.random.default_rng(321))
        torch.cuda.synchronize()
        memory = {'passed': True, **gpu_memory_check(), 'optimizer_steps': memory_stats['optimizer_steps'],
                  'prompt_tokens': cfg.policy.max_prompt_tokens, 'response_tokens': cfg.policy.max_new_tokens}
        engine.restore(initial)
        first = engine.step(1)
        first_state = engine.capture([first])
        engine.restore(initial)
        replay = engine.step(1)
        replay_state = engine.capture([replay])
        for key in ('trajectory_sha256', 'tasks', 'rollout_seed', 'pg_loss', 'kl', 'grad_norm', 'adv_std'):
            if first[key] != replay[key]:
                raise RuntimeError(f'Full-state replay differed in {key}')
        for key in ('weights', 'optimizer', 'task_rng', 'update_rng', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng'):
            if object_digest(first_state[key]) != object_digest(replay_state[key]):
                raise RuntimeError(f'Full-state replay differed in {key}')
        # Histories contain wall times; numerical state and random streams must match.
        history = [replay]
        round_seconds = [first['t_rollout']+first['t_update'], replay['t_rollout']+replay['t_update']]
        for iteration in range(2, p.pilot_updates+1):
            row = engine.step(iteration)
            history.append(row)
            round_seconds.append(row['t_rollout']+row['t_update'])
        state = engine.capture(history)
        final_score = observe(engine, state, definition['tasks']['calibration'], 1., p.sampling_seed)
        started = time.perf_counter()
        save_state(output/'pilot_state.pt', state, {'identity': definition['identity'], 'post_update': p.pilot_updates})
        save_seconds = time.perf_counter()-started
        # A zero-outcome screen must not silently become an efficacy experiment.
        successful_episodes = sum(round(r['success']*r['episodes']) for r in history)
        qualified = successful_episodes > 0 and final_score['success'] > 0 and max(
            initial_score['success'], final_score['success']) < .95
        profile = {'identity': definition['identity'], 'passed': qualified, 'replay_passed': True,
            'runtime': execution_identity(cfg), 'memory_check': memory, 'startup_seconds': engine.startup_seconds,
            'round_seconds': [s+save_seconds for s in round_seconds],
            'evaluation_seconds_per_task': [r['seconds']/len(r['per_task']) for r in (initial_score, final_score)],
            'initial_development': initial_score, 'final_development': final_score,
            'successful_training_episodes': successful_episodes, 'training': history,
            'development_improved': final_score['success'] > initial_score['success'],
            'qualification_note': 'Requires nonzero task-success feedback and room to improve. This screen does not establish convergence or a curiosity benefit.'}
        profile['qualification'] = qualification(profile)
        engine.policy.save(str(output/'pilot_adapter'))
        # Profile is published last and binds its companion training state and adapter.
        profile['artifacts'] = {k: v for k, v in artifact_manifest(output).items() if k != 'profile.json'}
        write_json(output/'profile.json', profile)
        if not qualified:
            raise PreparationRejected(rejection_message(profile))
        return profile
    finally:
        engine.close()
