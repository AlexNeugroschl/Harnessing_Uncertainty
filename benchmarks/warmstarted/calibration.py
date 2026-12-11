"""Shared-rollout kernel qualification and native costs from the saved adapter."""
from dataclasses import asdict
import gc
import math
import statistics
import time

import numpy as np
import torch

from benchmarks.artifacts import write_json
from benchmarks.confidence.engine import Engine, execution_identity, observe
from benchmarks.nonstationary.forked.engine import memory_trajectories
from benchmarks.nonstationary.forked.state import object_digest, save_state, artifact_manifest
from benchmarks.nonstationary.forked.evaluation import trajectory_digest
from empg.rollout import run_episodes
from empg.trainer import update
from empg.advantages import normalize_entropy
from empg.curiosity import intrinsic_rewards
from .protocol import HARDWARE, config
from benchmarks.confidence.protocol import Protocol


def verify_source_model(source, runtime):
    previous = source['model_runtime']
    for field in ('resolved_model_source', 'torch', 'cuda', 'vllm', 'packages', 'base_model_files'):
        if previous[field] != runtime[field]:
            raise ValueError(f'Warm-start base model or numerical library changed: {field}')


def select_hardware(results):
    if not results['reference']['passed']:
        raise RuntimeError('Reference GPU configuration did not pass qualification')
    fast = results.get('expanded', {})
    # A small apparent difference can be timer noise; require a useful speedup.
    if (fast.get('passed') and fast['median_seconds'] < .95*results['reference']['median_seconds']):
        return 'expanded'
    return 'reference'


def numerical_match(reference, candidate):
    return all(math.isclose(reference[k], candidate[k], rel_tol=.02, abs_tol=.002)
               for k in ('pg_loss', 'entropy_mean', 'adv_std', 'grad_norm'))


def calibrate(root, study):
    p = Protocol.from_dict(study['protocol'])
    cfg = config(root, study['source'], 'empg_cur_uncertain', p.pilot_seed, p.min_updates)
    engine = Engine(cfg, study)
    directory = root/'preparation'
    try:
        runtime = execution_identity(cfg)
        verify_source_model(study['source'], runtime)
        initial = engine.capture([])
        if object_digest(initial['weights']) != study['source']['weights_sha256']:
            raise RuntimeError('The actual loaded policy does not match the saved warm-start tensors')
        if initial['optimizer']['state']:
            raise RuntimeError('Warm-started RL must begin with fresh optimizer moments')
        batches, rollout_rates = [], []
        # The six tasks were stratified and fixed before collecting any outcomes.
        games = study['tasks']['calibration_train']
        for batch_index in range(6):
            selected = games[batch_index:batch_index+1]
            tasks = [t for t in selected for _ in range(4)]
            started = time.perf_counter()
            with engine.policy.sampling(8101+batch_index):
                trajectories = run_episodes(engine.policy, engine.bench, tasks, [0]*4, 50,
                    cfg.train.success_reward, cfg.train.invalid_penalty,
                    progress=lambda turn, active: print(f'Calibration rollout turn {turn}/50: {active} active', flush=True))
            elapsed = time.perf_counter()-started
            steps = sum(len(t.steps) for t in trajectories)
            rollout_rates.append(elapsed/steps)
            batches.append({'trajectories': trajectories, 'seconds': elapsed, 'steps': steps,
                            'sha256': trajectory_digest(trajectories), 'games': selected})
        results = {}
        replay_signature = None
        for label, settings in HARDWARE.items():
            variant = config(root, study['source'], 'empg_cur_uncertain', p.pilot_seed, p.min_updates, label)
            engine.policy.cfg = variant.policy
            records = []
            try:
                # Both extremes exercise the real scoring/entropy/backward path.
                for shape, prompt, response in [('maximum_context', 2048, 512),
                                                 ('packed_responses', 512, 512),
                                                 ('long_pair', 1536, 512)]:
                    engine.restore(initial)
                    torch.cuda.reset_peak_memory_stats()
                    update(engine.policy, engine.optimizer, memory_trajectories(prompt, response), variant,
                           np.random.default_rng(321))
                    torch.cuda.synchronize()
                    records.append({'shape': shape, 'passed': True,
                                    'peak_reserved_gb': torch.cuda.max_memory_reserved()/2**30})
                # Memory tests warm both kernels; reference gets one exact replay probe.
                if label == 'reference':
                    engine.restore(initial)
                    update(engine.policy, engine.optimizer, batches[0]['trajectories'], variant,
                           np.random.default_rng(29))
                    replay_signature = object_digest(engine.capture([]))
                results[label] = {'passed': True, 'configuration': settings, 'memory_checks': records, 'timings': []}
            except torch.OutOfMemoryError as error:
                results[label] = {'passed': False, 'reason': 'out_of_memory', 'memory_checks': records}
                del error
                gc.collect();torch.cuda.empty_cache()
                engine.restore(initial)
        if not results['reference']['passed']:
            raise RuntimeError('Reference GPU configuration failed its maximum-context memory qualification')
        # Alternate candidate order, using identical trajectories and full restores.
        for index, batch in enumerate(batches):
            order = list(HARDWARE) if index % 2 == 0 else list(reversed(HARDWARE))
            for label in order:
                if not results[label]['passed']:
                    continue
                variant = config(root, study['source'], 'empg_cur_uncertain', p.pilot_seed, p.min_updates, label)
                engine.policy.cfg = variant.policy
                engine.restore(initial)
                started = time.perf_counter()
                stats = update(engine.policy, engine.optimizer, batch['trajectories'], variant,
                               np.random.default_rng(29))
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-started
                if label == 'reference' and index == 0 and object_digest(engine.capture([])) != replay_signature:
                    raise RuntimeError('Exact reference update replay changed weights, Adam state or RNG streams')
                if stats['optimizer_steps'] != 2 or not all(math.isfinite(stats[k]) for k in
                        ('pg_loss', 'grad_norm', 'entropy_mean', 'adv_std')):
                    raise RuntimeError('Invalid native update during GPU qualification')
                results[label]['timings'].append({'seconds': elapsed, 'steps': batch['steps'],
                    'trajectory_sha256': batch['sha256'],
                    **{k: stats[k] for k in ('pg_loss', 'entropy_mean', 'adv_std', 'grad_norm')}})
        for label, value in results.items():
            if value['passed']:
                value['median_seconds'] = statistics.median(t['seconds'] for t in value['timings'])
                if label != 'reference':
                    value['numerical_match'] = all(numerical_match(a, b) for a, b in
                        zip(results['reference']['timings'], value['timings']))
                    value['passed'] = value['numerical_match']
        hardware = select_hardware(results)
        chosen = config(root, study['source'], 'empg', p.pilot_seed, p.min_updates, hardware)
        engine.cfg, engine.policy.cfg = chosen, chosen.policy
        engine.restore(initial)
        # Bonus controls use the same real scored entropies; no redundant GPU updates.
        controls = {}
        trajectories = batches[0]['trajectories']
        sequences = [t.key_seq('parsed') for t in trajectories]
        groups, won = [t.group for t in trajectories], [t.won for t in trajectories]
        step_traj = np.repeat(np.arange(len(trajectories)), [len(t.steps) for t in trajectories])
        h = normalize_entropy([s.entropy for t in trajectories for s in t.steps], chosen.advantage.entropy_eps)
        for arm in study['arms']:
            variant = config(root, study['source'], arm, p.pilot_seed, p.min_updates, hardware)
            bonuses = intrinsic_rewards(sequences, groups, won, variant.advantage.curiosity, h_norm=h)
            controls[arm] = {'curiosity_budget_by_trajectory': np.bincount(step_traj, weights=bonuses,
                minlength=len(trajectories)).tolist(), 'raw_bonus_total': float(bonuses.sum()),
                'check': 'Pure bonus math on shared native scored trajectories'}
        left = controls['empg_cur_uncertain']['curiosity_budget_by_trajectory']
        right = controls['empg_cur_matched']['curiosity_budget_by_trajectory']
        if not np.allclose(left, right, atol=1e-12, rtol=1e-12):
            raise RuntimeError('Matched-budget control failed on identical calibration trajectories')
        engine.restore(initial)
        bulk = observe(engine, initial, study['tasks']['calibration'], 1., p.sampling_seed)
        tail = observe(engine, initial, study['tasks']['calibration'][:2], 1., p.sampling_seed)
        started = time.perf_counter()
        save_state(directory/'initial_state.pt', initial, {'identity': study['identity']})
        checkpoint_seconds = time.perf_counter()-started
        chosen_runtime = execution_identity(chosen)
        profile = {'identity': study['identity'], 'passed': True, 'exact_replay_passed': True, 'hardware': hardware,
            'runtime': chosen_runtime, 'initial_weights_sha256': object_digest(initial['weights']),
            'fresh_optimizer': not bool(initial['optimizer']['state']), 'candidates': results,
            'common_rollout_controls': controls, 'startup_seconds': engine.startup_seconds,
            'checkpoint_seconds': checkpoint_seconds,
            'rates': {'rollout_per_action': max(rollout_rates),
                'update_per_action': max(t['seconds']/t['steps'] for t in results[hardware]['timings']),
                'eval_bulk_per_action': bulk['seconds']/sum(t['steps'] for t in bulk['per_task']),
                'eval_tail_per_action': tail['seconds']/sum(t['steps'] for t in tail['per_task'])},
            'rollout_summaries': [{k: v for k, v in b.items() if k != 'trajectories'} for b in batches],
            'evaluation': {'bulk': bulk, 'tail': tail},
            'note': 'Hardware and duration calibration only; no method-effectiveness or final-test selection.'}
        write_json(directory/'rollouts.json', [[asdict(t) for t in b['trajectories']] for b in batches])
        profile['artifacts'] = {k: v for k, v in artifact_manifest(directory).items() if k != 'profile.json'}
        write_json(directory/'profile.json', profile)
        return profile
    finally:
        engine.close()
