"""Resumable native qualification, including probes and a fresh-process replay."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks.artifacts import write_json
from benchmarks.confidence.engine import execution_identity
from benchmarks.confidence.protocol import digest, verify_artifacts
from benchmarks.nonstationary.forked.engine import memory_trajectories
from benchmarks.nonstationary.forked.state import object_digest, save_state, load_state, file_digest, artifact_manifest
from benchmarks.warmstarted.calibration import verify_source_model
from empg.trainer import update
from empg.rollout import run_episodes
from benchmarks.nonstationary.forked.evaluation import trajectory_digest
from .engine import Engine
from .method import bonuses
from .protocol import Design, config, final_temperatures
from .storage import evaluate_cell, write_audit, require_time


def proof(engine, initial, row):
    state = engine.capture([])
    return {'initial_sha256': object_digest(initial),
        'trajectory_sha256': row['trajectory_sha256'], 'probe_sha256': row['probe_sha256'],
        **{k: object_digest(state[k]) for k in ('weights', 'optimizer', 'task_rng', 'update_rng',
            'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng')}}


def calibrate(root, study, deadline=None):
    design = Design.from_dict(study['design'])
    cfg = config(root, study['source'], 'action', design.pilot_seed, design)
    directory = Path(root)/'preparation'
    engine = Engine(cfg, study)
    try:
        runtime = execution_identity(cfg)
        verify_source_model(study['source'], runtime)
        initial = engine.capture([])
        if object_digest(initial['weights']) != study['initial_weights_sha256'] or initial['optimizer']['state']:
            raise ValueError('Preparation did not load the exact SFT policy and fresh Adam')
        initial_path = directory/'initial_state.pt'
        if initial_path.with_suffix('.json').exists():
            saved, _ = load_state(initial_path, study['identity'])
            if object_digest(saved) != object_digest(initial):
                raise ValueError('Preparation initialization changed across processes')
        else:
            save_state(initial_path, initial, {'identity': study['identity']})
        memory_path = directory/'memory.json'
        if not memory_path.exists():
            require_time(deadline, 300.)
            torch.cuda.reset_peak_memory_stats()
            update(engine.policy, engine.optimizer, memory_trajectories(2048, 512), cfg,
                np.random.default_rng(321), intrinsic_provider=lambda ts: np.full(sum(len(t.steps) for t in ts), .005))
            torch.cuda.synchronize()
            memory = {'identity': study['identity'], 'passed': True, 'prompt_tokens': 2048,
                      'response_tokens': 512, 'peak_reserved_gib': torch.cuda.max_memory_reserved()/2**30}
            memory['checksum'] = digest(memory)
            write_json(memory_path, memory)
        memory = json.loads(memory_path.read_text())
        if (memory['identity'] != study['identity'] or not memory['passed']
                or memory['checksum'] != digest({k: v for k, v in memory.items() if k != 'checksum'})):
            raise ValueError('Memory qualification changed')
        records = []
        for index, task in enumerate(study['tasks']['calibration_train']):
            path = directory/f'game_{index}.json'
            if path.exists():
                record = json.loads(path.read_text())
                if record['identity'] != study['identity'] or record['task'] != task:
                    raise ValueError('Calibration task or code identity changed')
                if record['checksum'] != digest({k: v for k, v in record.items() if k != 'checksum'}):
                    raise ValueError('Calibration record changed')
                verify_artifacts(directory, record['artifacts'])
            else:
                require_time(deadline, 300.)
                engine.restore(initial)
                row, trajectories = engine.round('action', index+1, task=task)
                # Every counterfactual allocation is tested on this exact native
                # scored batch, with no extra optimizer work for the controls.
                for arm in study['arms']:
                    variant = config(root, study['source'], arm, design.pilot_seed, design)
                    values = bonuses(trajectories, engine.policy.measurements, variant, arm, index+1)
                    if not np.isfinite(values).all():
                        raise RuntimeError('Invalid counterfactual bonus')
                control_updates = {}
                if index == 0:
                    action_state = engine.capture([])
                    # Qualify both new paths through native scoring, backward
                    # and Adam, on the same already-generated real trajectories.
                    for arm in ('covgpo', 'inverse'):
                        engine.restore(initial)
                        variant = config(root, study['source'], arm, design.pilot_seed, design)
                        stats = update(engine.policy, engine.optimizer, trajectories, variant,
                            engine.update_rng, index+1, intrinsic_provider=lambda ts, a=arm, c=variant:
                            bonuses(ts, engine.policy.measurements, c, a, index+1))
                        if stats['optimizer_steps'] != 2 or not all(math.isfinite(stats[k]) for k in
                                ('pg_loss', 'kl', 'grad_norm', 'adv_std')):
                            raise RuntimeError('Native control update failed')
                        control_updates[arm] = {k: stats[k] for k in
                            ('optimizer_steps', 'pg_loss', 'kl', 'grad_norm', 'adv_std')}
                    engine.restore(action_state)
                audit = directory/f'game_{index}.json.gz'
                audit_sha = write_audit(audit, trajectories, engine.policy.measurements)
                record = {'identity': study['identity'], 'task': task, 'metrics': row,
                    'control_updates': control_updates,
                    'proof': proof(engine, initial, row), 'artifacts': {audit.name: audit_sha}}
                record['checksum'] = digest(record)
                write_json(path, record)
                print(f'Qualified native task {index+1}/6; {row["t_rollout"]+row["t_update"]:.1f}s, '
                      f'{row["probe_response_tokens"]} diagnostic tokens', flush=True)
            records.append(record)
        engine.restore(initial)
        bulk = evaluate_cell(engine, initial, study['tasks']['calibration'], 1., directory/'evaluation_bulk',
                             study, deadline=deadline)
        tail = evaluate_cell(engine, initial, study['tasks']['calibration'][:2], 1., directory/'evaluation_tail',
                             study, deadline=deadline)
        costs = [r['metrics']['t_rollout']+r['metrics']['t_update'] for r in records]
        profile = {'identity': study['identity'], 'passed': True, 'runtime': runtime,
            'initial_weights_sha256': object_digest(initial['weights']), 'fresh_optimizer': True,
            'startup_seconds': engine.startup_seconds, 'memory': memory,
            'round_seconds': costs,
            'round_per_action': [c/r['metrics']['n_steps'] for c, r in zip(costs, records)],
            'eval_bulk_per_action': bulk['seconds']/sum(r['steps'] for r in bulk['per_task']),
            'eval_tail_per_action': tail['seconds']/sum(r['steps'] for r in tail['per_task']),
            'signal_action_entropy': [r['metrics']['action_entropy_mean'] for r in records],
            'signal_difference': [r['metrics']['token_action_absolute_difference'] for r in records],
            'expected_replay': records[0]['proof'],
            'note': 'Reference hardware only: previous expanded batches failed agreement and were slower. Native costs include all four independent diagnostic probes.'}
        profile['artifacts'] = {k: v for k, v in artifact_manifest(directory).items()
                                if k != 'profile.json' and not k.startswith('replay')}
        write_json(directory/'profile.json', profile)
        return profile
    finally:
        engine.close()


def replay(root, study, deadline=None):
    directory = Path(root)/'preparation'
    profile = json.loads((directory/'profile.json').read_text())
    verify_artifacts(directory, profile['artifacts'])
    design = Design.from_dict(study['design'])
    cfg = config(root, study['source'], 'action', design.pilot_seed, design)
    engine = Engine(cfg, study)
    try:
        initial = engine.capture([])
        # This fresh process has observed evaluation data; the calibration
        # process had not. Exact equality verifies both observer and probe RNGs.
        evaluate_cell(engine, initial, study['tasks']['calibration'][:2], 1.,
                      directory/'replay_observer', study, deadline=deadline)
        require_time(deadline, 300.)
        row, _ = engine.round('action', 1, task=study['tasks']['calibration_train'][0])
        actual = proof(engine, initial, row)
        if actual != profile['expected_replay']:
            changed = [k for k in actual if actual[k] != profile['expected_replay'][k]]
            raise RuntimeError(f'Fresh-process probe/observer replay differed: {changed}')
        # Check that diagnostic requests do not perturb future executed actions,
        # including vLLM cache/adapter state, not only Python-side RNG counters.
        engine.restore(initial)
        sampling_seed = int(np.random.SeedSequence([cfg.seed, 1, 7]).generate_state(1)[0])
        task = study['tasks']['calibration_train'][0]
        started = time.perf_counter()
        with engine.policy.without_probes(), engine.policy.sampling(sampling_seed):
            plain = run_episodes(engine.policy, engine.bench, [task]*4, [0]*4, 50,
                                 cfg.train.success_reward, cfg.train.invalid_penalty)
        if trajectory_digest(plain) != actual['trajectory_sha256']:
            raise RuntimeError('Diagnostic sampling changed the executed action stream')
        result = {'identity': study['identity'], 'passed': True, 'proof': actual,
                  'execution_independent_of_probes': True,
                  'plain_rollout_seconds': time.perf_counter()-started,
                  'instrumented_rollout_seconds': row['t_rollout'],
                  'instrumented_probe_seconds': row['t_probes'],
                  'executed_response_tokens': row['executed_response_tokens'],
                  'cost_scope': 'One paired fixed-policy rollout, instrumented first; descriptive timing, not an equal-wall-time learning comparison.',
                  'profile_sha256': file_digest(directory/'profile.json'),
                  'artifacts': {f'replay_observer/{k}': v for k, v in artifact_manifest(directory/'replay_observer').items()}}
        write_json(directory/'replay.json', result)
    finally:
        engine.close()


def forecast(study, profile):
    design = Design.from_dict(study['design'])
    count = len(design.arms)*len(design.seeds)
    startup = max(profile['startup_seconds'], 30.)
    rounds = design.rounds*count
    # Give both an observed balanced-family estimate and a full-horizon envelope.
    # Neither changes the predeclared training budget or drops methods/seeds.
    central_round = float(np.mean(profile['round_seconds']))
    upper_round = max(200*r for r in profile['round_per_action'])*1.25
    bulk, tail = profile['eval_bulk_per_action'], profile['eval_tail_per_action']
    def evaluate(n):
        full, leftover = divmod(n, 16)
        return full*800*bulk + leftover*50*(tail if leftover <= 2 else bulk)
    initial = 2*evaluate(24)+len(design.seeds)*evaluate(12)
    development = count*((len(design.checkpoints)-1)*evaluate(24)+evaluate(12))
    confirmation_cells = len(design.seeds)*sum(len(final_temperatures(a, design)) for a in design.arms)
    final = (2*count*evaluate(24) if design.stage == 'overnight' else
             (confirmation_cells+2)*evaluate(96))
    # Overnight final T=1 is already included in development; charge only T=.4.
    if design.stage == 'overnight':
        final = count*evaluate(24)
    process_starts = count*len(design.blocks)+1+(count+1 if design.stage == 'long' else 0)
    fixed = initial+development+final+startup*process_starts
    return {'training_rounds': rounds, 'branches': count, 'rounds_per_branch': design.rounds,
        'training_episodes': 4*rounds, 'optimizer_steps': 2*rounds,
        'central_remaining_hours': (fixed+rounds*central_round)/3600,
        'conservative_remaining_hours': (1.25*fixed+rounds*upper_round)/3600,
        'round_reserve_seconds': max(300., 1.5*max(profile['round_seconds'])+30.),
        'note': 'Measured probe-inclusive costs. Full scientific workload stays fixed across nights; extend the time allowance if needed. No method-effectiveness guarantee.'}
