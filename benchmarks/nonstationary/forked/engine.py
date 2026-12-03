"""GPU workers: shared prefixes, exact forks, fixed optimization and one-shot detection."""
from dataclasses import replace
import json
import math
from pathlib import Path
import time
import shutil

import numpy as np
import torch

from benchmarks.artifacts import write_json, read_jsonl
from empg.curiosity import CuriosityController
from empg.envs.base import make_benchmark
from empg.policy import LLMPolicy
from empg.rollout import run_episodes, Step, Trajectory
from empg.trainer import seed_everything, update, gpu_memory_check
from .evaluation import panel, qualification, trajectory_digest, recovery, shortfall
from .protocol import coefficient, fork_identity, post_config
from .state import capture, restore, load_state, save_state, object_digest, file_digest, verify_complete, artifact_manifest


def setup_execution():
    import os
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG',':4096:8')!=':4096:8':
        raise ValueError('forked study requires CUBLAS_WORKSPACE_CONFIG=:4096:8')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['VLLM_BATCH_INVARIANT'] = '1'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def memory_trajectories(prompt_len, response_len):
    """Valid synthetic trajectories that exercise the normal curiosity/scoring path."""
    return [Trajectory(task=f'synthetic:{i}',group=0,won=bool(i%2),env_return=float(i%2),
        steps=[Step([3+i]*prompt_len,[4+i%2]*response_len,
                    'synthetic memory stress','nop',True,
                    state_keys={'obs':str(i),'progress':str(i)})],
        init_keys={'obs':'initial','progress':'initial'}) for i in range(8)]


class OneShotDetector:
    """Calibrate on prefix feedback; at most one full boost before the deadline.

    End-of-study eligibility uses the known compute budget, never the hidden
    physical regime. A stationary branch uses exactly the same logic.
    """
    def __init__(self, cur, protocol, updates, history):
        count = len(history)
        if (not protocol.prefix_updates <= count <= protocol.maximum_prefix_updates
                or [r['iteration'] for r in history]!=list(range(1,count+1))
                or any(r['episodes']<=0 or not 0<=r['episodes_with_failure']<=r['episodes'] for r in history)):
            raise ValueError('detector requires the complete common-prefix failure history')
        self.controller = CuriosityController(replace(cur,boost='observed_failure',
            detector_warmup=count))
        self.events = 0
        self.last_trigger = count+updates-protocol.boost_updates
        for row in history:
            self.controller.observe(row['iteration'],row['episodes_with_failure']/row['episodes'])

    def multiplier(self, iteration, nc):
        return self.controller.multiplier(iteration,nc)

    def observe(self, iteration, failure_rate):
        if not math.isfinite(failure_rate) or not 0<=failure_rate<=1:
            raise ValueError('detector feedback must be a finite episode fraction')
        c = self.controller
        prior = c.ema
        if self.events or iteration>self.last_trigger:
            c.triggered = False
            c.ema = (1-c.cfg.failure_ema)*c.ema+c.cfg.failure_ema*failure_rate
            c.seen += 1
        else:
            c.observe(iteration,failure_rate)
            self.events += int(c.triggered)
        return {'curiosity_detector_triggered':c.triggered,'failure_ema_prior':prior,
                'failure_ema':c.ema,'detector_failure_rate':failure_rate,'detector_events':self.events}


class Engine:
    def __init__(self, cfg):
        setup_execution()
        seed_everything(cfg.seed)
        started = time.perf_counter()
        self.cfg = cfg
        self.policy = LLMPolicy(cfg.policy,seed=cfg.seed)
        try:
            self.policy.load_adapter(cfg.train.initial_adapter)
            self.bench = make_benchmark(cfg.benchmark,**cfg.env)
            self.optimizer = torch.optim.AdamW(self.policy.parameters(),lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay,foreach=False)
            self.task_rng = np.random.default_rng(cfg.seed)
            self.update_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed,1]))
            self.tasks = self.bench.tasks('train')
            with self.policy.generation():
                pass
            self.startup_seconds = time.perf_counter()-started
        except BaseException:
            self.policy.close()
            raise

    def close(self):
        try:
            self.bench.close()
        finally:
            self.policy.close()

    def step(self, iteration, regime, cur, multiplier=1.):
        tc = self.cfg.train
        cfg = replace(self.cfg,advantage=replace(self.cfg.advantage,curiosity=cur))
        self.bench.intervention = cfg.nonstationary.intervention(regime)
        chosen = self.task_rng.choice(len(self.tasks),tc.games_per_iter,replace=False)
        tasks = [self.tasks[i] for i in chosen for _ in range(tc.group_size)]
        groups = [i for i in range(tc.games_per_iter) for _ in range(tc.group_size)]
        sampling_seed = int(np.random.SeedSequence([cfg.seed,iteration,7]).generate_state(1)[0])
        start = time.perf_counter()
        print(f'update {iteration}, {regime}: collecting {len(tasks)} episodes',flush=True)
        with self.policy.sampling(sampling_seed):
            trajectories = run_episodes(self.policy,self.bench,tasks,groups,tc.max_steps,
                tc.success_reward,tc.invalid_penalty,reward_source=tc.reward_source,
                environment_reward_scale=tc.environment_reward_scale,
                progress=lambda t,n:print(f'  turn {t}/{tc.max_steps}, {n} active',flush=True))
        rollout_seconds = time.perf_counter()-start
        digest = trajectory_digest(trajectories)
        start = time.perf_counter()
        stats = update(self.policy,self.optimizer,trajectories,cfg,self.update_rng,
                       iteration=iteration,curiosity_multiplier=multiplier)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stats.update(iteration=iteration,regime=regime,tasks=[self.tasks[i] for i in chosen],
            rollout_seed=sampling_seed,trajectory_sha256=digest,t_rollout=rollout_seconds,
            t_update=time.perf_counter()-start,**gpu_memory_check())
        if stats['optimizer_steps']!=tc.mini_batches*tc.ppo_epochs:
            raise RuntimeError('fixed optimizer-step invariant failed')
        if not all(math.isfinite(stats[k]) for k in ('pg_loss','kl','grad_norm','entropy_mean','adv_std')):
            raise RuntimeError('nonfinite update')
        expected = stats['success']*stats['episodes']-cfg.env['action_cost']*stats['n_steps']
        if not math.isclose(stats['env_return_sum'],expected,abs_tol=1e-9):
            raise RuntimeError('native reward ledger does not match goal minus action cost')
        return stats

    def kernel_checks(self, state):
        """Native diverse-row timing plus explicit worst-context memory checks."""
        restore(state,self.policy,self.optimizer,self.task_rng,self.update_rng)
        count = self.cfg.train.games_per_iter*self.cfg.train.group_size
        tasks = [self.tasks[i] for i in np.random.default_rng(999).choice(len(self.tasks),count,replace=False)]
        self.bench.intervention = self.cfg.nonstationary.intervention('baseline')
        with self.policy.sampling(999):
            trajectories = run_episodes(self.policy,self.bench,tasks,list(range(count)),8,
                reward_source='environment',environment_reward_scale=self.cfg.train.environment_reward_scale)
        start = time.perf_counter()
        stats = update(self.policy,self.optimizer,trajectories,self.cfg,np.random.default_rng(321))
        torch.cuda.synchronize()
        diversity = {'update_seconds':time.perf_counter()-start,'steps':stats['n_steps'],
                     'gradient_rows':stats['gradient_rows'],'note':'kernel stress only; no learning evidence'}
        checks = []
        for label,prompt_len in [('maximum_context',self.cfg.policy.max_prompt_tokens),
            ('padded_token_budget',self.cfg.policy.micro_batch_tokens//self.cfg.policy.micro_batch_size-self.cfg.policy.max_new_tokens)]:
            restore(state,self.policy,self.optimizer,self.task_rng,self.update_rng)
            trajectories = memory_trajectories(prompt_len,self.cfg.policy.max_new_tokens)
            torch.cuda.reset_peak_memory_stats()
            stats = update(self.policy,self.optimizer,trajectories,self.cfg,np.random.default_rng(321))
            if not all(math.isfinite(stats[k]) for k in ('pg_loss','kl','grad_norm','entropy_mean')):
                raise RuntimeError('memory stress produced nonfinite gradients')
            checks.append({'kind':label,'passed':True,'prompt_tokens':prompt_len,
                'response_tokens':self.cfg.policy.max_new_tokens,
                'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30})
        restore(state,self.policy,self.optimizer,self.task_rng,self.update_rng)
        return diversity,checks


def replay_signature(score):
    return object_digest([p['per_task'] for p in score['repeats']])


def prefix(cfg, protocol, root, identity, source=None):
    identity = fork_identity(identity,cfg.seed)
    directory = Path(root)/'prefixes'/f's{cfg.seed}'
    path = directory/'state.pt'
    if path.with_suffix('.json').exists():
        _,manifest = load_state(path,identity)
        if not manifest['qualification']['passed']:
            raise ValueError('saved prefix did not pass qualification')
        return manifest
    directory.mkdir(parents=True,exist_ok=True)
    engine = Engine(cfg)
    rows = []
    try:
        if source:
            source = Path(source)
            producer = json.loads((source/'experiment.json').read_text())
            previous = source/'prefixes'/f's{cfg.seed}'
            state,original = load_state(previous/'state.pt',fork_identity(producer['identity'],cfg.seed))
            if original['seed']!=cfg.seed:
                raise ValueError('source checkpoint belongs to a different primary seed')
            restore(state,engine.policy,engine.optimizer,engine.task_rng,engine.update_rng)
            old = panel(engine.policy,cfg,protocol,'baseline')
            changed = panel(engine.policy,cfg,protocol,'novelty')
            for regime,score in [('baseline',old),('novelty',changed)]:
                expected = json.loads((previous/f'{regime}.json').read_text())
                if replay_signature(score)!=replay_signature(expected):
                    raise RuntimeError('imported prefix does not exactly replay under the current engine')
            gate = qualification(old,changed,protocol)
            if not gate['passed']:
                raise RuntimeError('imported prefix failed the current qualification thresholds')
            for name in ('metrics.json','baseline_attempts.json'):
                shutil.copyfile(previous/name,directory/name)
            write_json(directory/'producer_experiment.json',producer)
            write_json(directory/'producer_state.json',original)
            write_json(directory/'baseline.json',old);write_json(directory/'novelty.json',changed)
            write_json(directory/'qualification.json',gate)
            names = ('metrics.json','baseline_attempts.json','qualification.json','baseline.json','novelty.json',
                     'producer_experiment.json','producer_state.json')
            return save_state(path,state,{'identity':identity,'qualification':gate,'seed':cfg.seed,
                'startup_seconds':engine.startup_seconds,'prefix_updates':len(state['history']),
                'producer':{'root':str(source),'identity':producer['identity'],
                    'state_sha256':original['state_sha256'],'exact_panel_replay':True},
                'artifacts':{name:file_digest(directory/name) for name in names}})
        cur = replace(cfg.advantage.curiosity,weight=0.,boost='none')
        old = changed = gate = None
        attempts = []
        for it in range(1,protocol.maximum_prefix_updates+1):
            rows.append(engine.step(it,'baseline',cur))
            write_json(directory/'metrics.json',rows)
            if it < protocol.prefix_updates or ((it-protocol.prefix_updates)%2 and it!=protocol.maximum_prefix_updates):
                continue
            old = panel(engine.policy,cfg,protocol,'baseline')
            attempts.append({'updates':it,'old_success':old['all'],'old_return':old['env_return']})
            write_json(directory/'baseline_attempts.json',attempts)
            if old['all']>=protocol.competence_success and old['env_return']>=protocol.competence_return:
                changed = panel(engine.policy,cfg,protocol,'novelty')
                gate = qualification(old,changed,protocol)
                break  # never keep training to manufacture a larger shock
        if gate is None:
            gate = {'passed':False,'reason':'baseline return/success floor not reached within the fixed warmup cap',
                    'old_success':old['all'],'old_return':old['env_return']}
        write_json(directory/'qualification.json',gate)
        if not gate['passed']:
            raise RuntimeError(f'common pre-switch state failed competence/shift qualification: {directory}')
        write_json(directory/'baseline.json',old);write_json(directory/'novelty.json',changed)
        state = capture(engine.policy,engine.optimizer,engine.task_rng,engine.update_rng,rows)
        manifest = save_state(path,state,{'identity':identity,'qualification':gate,'seed':cfg.seed,
            'startup_seconds':engine.startup_seconds,'prefix_updates':len(rows),
            'artifacts':{name:file_digest(directory/name) for name in
                         ('metrics.json','baseline_attempts.json','qualification.json','baseline.json','novelty.json')}})
        return manifest
    finally:
        engine.close()


def replay_worker(cfg, protocol, destination, fork_path=None, identity=None):
    """An entire restored PPO update is replayed, not just its sampling seed."""
    if fork_path:
        cfg = post_config(cfg,protocol)
    engine = Engine(cfg)
    try:
        if fork_path:
            state,manifest = load_state(fork_path,identity)
        else:
            state = capture(engine.policy,engine.optimizer,engine.task_rng,engine.update_rng,[])
            manifest = None
        passes,measurements,panels = [],[],[]
        for repeat in range(2):
            restore(state,engine.policy,engine.optimizer,engine.task_rng,engine.update_rng)
            score = panel(engine.policy,cfg,protocol,'baseline')
            panels.append(score)
            row = engine.step(len(state['history'])+1,'novelty',replace(cfg.advantage.curiosity,
                weight=protocol.eta,boost='none')) if fork_path else None
            final_state = capture(engine.policy,engine.optimizer,engine.task_rng,engine.update_rng,[])
            if row:
                measurements.append(row)
            passes.append({'panel_sha256':replay_signature(score),
                'trajectory_sha256':row['trajectory_sha256'] if row else None,
                'weights_sha256':object_digest(final_state['weights']),
                'optimizer_sha256':object_digest(final_state['optimizer']),
                'tasks':row['tasks'] if row else None})
        result = {'passed':passes[0]==passes[1],'passes':passes,'measurements':measurements,
                  'evaluation_panels':panels,'startup_seconds':engine.startup_seconds,
                  'initial_weights_sha256':object_digest(state['weights']),
                  'fork_sha256':manifest['state_sha256'] if manifest else None}
        write_json(destination,result)
        if not result['passed']:
            raise RuntimeError('exact replay qualification failed; the long study remains disabled')
        if fork_path:
            restore(state,engine.policy,engine.optimizer,engine.task_rng,engine.update_rng)
            result['measurements'].append(engine.step(len(state['history'])+1,'baseline',
                replace(cfg.advantage.curiosity,weight=protocol.eta,boost='none')))
            result['diversity'],result['memory_checks'] = engine.kernel_checks(state)
            write_json(destination,result)
        return result
    finally:
        engine.close()


def branch(cfg, protocol, root, identity, spec, updates):
    from .protocol import branch_name
    directory = Path(root)/'branches'/branch_name(spec)
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'complete.json').exists():
        return verify_complete(directory,identity,updates)
    state,manifest = load_state(Path(root)/'prefixes'/f's{cfg.seed}'/'state.pt',fork_identity(identity,cfg.seed))
    prefix_count = len(state['history'])
    cfg = post_config(cfg,protocol)
    cfg = replace(cfg,nonstationary=replace(cfg.nonstationary,schedule=spec['schedule'],
                  stationary_regime='baseline',switch_iteration=prefix_count+1),
                  train=replace(cfg.train,iterations=prefix_count+updates,mini_batches=protocol.optimizer_steps))
    exposure = None
    donor = None
    if spec['treatment']=='dose_matched':
        donor = Path(root)/'branches'/f"switch_detected_s{cfg.seed}"/'complete.json'
        metadata = verify_complete(donor.parent,identity,updates)
        exposure = metadata['coefficient_exposure']
    weight = coefficient(spec['treatment'],protocol,exposure,updates)
    cur = replace(cfg.advantage.curiosity,weight=weight,
        boost='observed_failure' if spec['treatment']=='detected' else 'none',
        boost_factor=protocol.boost_factor,boost_updates=protocol.boost_updates)
    engine = Engine(cfg)
    try:
        restore(state,engine.policy,engine.optimizer,engine.task_rng,engine.update_rng)
        initial = capture(engine.policy,engine.optimizer,engine.task_rng,engine.update_rng,state['history'])
        write_json(directory/'initial_state.json',{'fork_sha256':manifest['state_sha256'],
            'weights_sha256':object_digest(initial['weights']),
            'optimizer_sha256':object_digest(initial['optimizer']),
            'data_rng_sha256':object_digest((initial['task_rng'],initial['update_rng']))})
        detector = OneShotDetector(cur,protocol,updates,state['history']) if spec['treatment']=='detected' else None
        regime = 'novelty' if spec['schedule']=='switch' else 'baseline'
        # Check the initialized fork in every real worker before any gradient.
        first = panel(engine.policy,cfg,protocol,'baseline')
        common = json.loads((Path(root)/'prefixes'/f's{cfg.seed}'/'baseline.json').read_text())
        if replay_signature(first)!=replay_signature(common):
            raise RuntimeError('branch baseline replay differs from the common fork')
        rows,probes = [],[]
        with (directory/'metrics.jsonl').open('w') as metrics_file:
            for post in range(1,updates+1):
                it = prefix_count+post
                multiplier = detector.multiplier(it,cfg.nonstationary) if detector else 1.
                row = engine.step(it,regime,cur,multiplier)
                row['post_update'] = post
                if detector:
                    row.update(detector.observe(it,row['episodes_with_failure']/row['episodes']))
                rows.append(row)
                metrics_file.write(json.dumps(row)+'\n');metrics_file.flush()
                if post in protocol.probe_updates(updates):
                    p = panel(engine.policy,cfg,protocol,regime)
                    p.update(update=post,env_steps=sum(r['n_steps'] for r in rows),
                             optimizer_steps=sum(r['optimizer_steps'] for r in rows))
                    probes.append(p);write_json(directory/'probes.json',probes)
        score = panel(engine.policy,cfg,protocol,regime,final=True)
        write_json(directory/'final.json',score)
        old = panel(engine.policy,cfg,protocol,'baseline') if regime=='novelty' else probes[-1]
        write_json(directory/'retention.json',old)
        actual_exposure = sum(r['curiosity_weight'] for r in rows)
        if exposure is not None and not math.isclose(actual_exposure,exposure,rel_tol=0,abs_tol=1e-12):
            raise RuntimeError('yoked coefficient exposure did not match its detector donor')
        initial_panel = 'novelty' if regime=='novelty' else 'baseline'
        initial_return = json.loads((Path(root)/'prefixes'/f's{cfg.seed}'/f'{initial_panel}.json').read_text())['env_return']
        marker = {'identity':identity,**spec,'updates':updates,'coefficient_exposure':actual_exposure,
            'prefix_updates':prefix_count,
            'dose_donor_sha256':file_digest(donor) if donor else None,
            'optimizer_steps':sum(r['optimizer_steps'] for r in rows),
            'recovery':recovery(probes,protocol) if regime=='novelty' else {'status':'not applicable (stationary)'},
            'shortfall_auc_updates':shortfall(initial_return,probes,protocol.recovery_target),
            'detector_triggers':[r['post_update'] for r in rows if r.get('curiosity_detector_triggered')],
            'actual_boost_updates':[r['post_update'] for r in rows if r['curiosity_weight']>weight+1e-12],
            'final_success':score['all'],'final_return':score['env_return'],
            'baseline_retention_return':old['env_return'],'baseline_retention_success':old['all'],
            'fork_sha256':manifest['state_sha256']}
        engine.policy.save(str(directory/'adapter'))
        final_state = capture(engine.policy,engine.optimizer,engine.task_rng,engine.update_rng,[])
        marker['final_weights_sha256'] = object_digest(final_state['weights'])
        marker['final_optimizer_sha256'] = object_digest(final_state['optimizer'])
        marker['artifacts'] = artifact_manifest(directory)
        write_json(directory/'complete.json',marker)
        return marker
    finally:
        engine.close()
