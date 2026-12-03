"""Counterfactual validity, complete forks, stable streams, and equal optimization."""
from dataclasses import replace
from types import SimpleNamespace
import random

import numpy as np
import pytest
import torch

from benchmarks.nonstationary.forked.protocol import Protocol, branch_specs, coefficient, fit
from benchmarks.nonstationary.forked.evaluation import recovery, shortfall
from benchmarks.nonstationary.forked.state import capture, restore, object_digest, save_state, load_state
from benchmarks.nonstationary.forked.engine import OneShotDetector
from empg.curiosity import CuriosityConfig
from empg.policy import LLMPolicy, PolicyConfig


def test_stable_request_streams_survive_compaction_reordering_and_new_sessions():
    policy = LLMPolicy.__new__(LLMPolicy)
    policy._sampling_seed,policy._sampling_calls,policy._request_context = 17,0,None
    a,b = ('task_a',0),('task_b',0)
    with policy.request_context([a,b],2):
        expected = policy.request_seeds(2)
    with policy.request_context([b],2):
        assert policy.request_seeds(1)==expected[1:]
    with policy.request_context([b,a],2):
        assert policy.request_seeds(2)==expected[::-1]
    with policy.request_context([a,('task_a',1)],3):
        assert len(set(policy.request_seeds(2)))==2
        assert policy.request_seeds(2)[0]!=expected[0]
    with pytest.raises(ValueError,match='explicit sampling'):
        policy.request_seeds(1)


def test_fork_restores_adam_moments_weights_data_and_random_streams(tmp_path):
    model = torch.nn.Linear(2,1)
    policy = SimpleNamespace(model=model)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    task_rng,update_rng = np.random.default_rng(10),np.random.default_rng(11)
    def step():
        optimizer.zero_grad()
        model(torch.tensor([[.3,.7]])).square().sum().backward()
        optimizer.step()
    step()
    state = capture(policy,optimizer,task_rng,update_rng,[{'iteration':1}])
    manifest = save_state(tmp_path/'state.pt',state,{'identity':'test'})
    loaded,_ = load_state(tmp_path/'state.pt','test')
    step();expected = object_digest(capture(policy,optimizer,task_rng,update_rng,[])['optimizer'])
    expected_weights = object_digest(dict(model.named_parameters()))
    task_rng.random(4);update_rng.random(5);random.random();torch.rand(4)
    restore(loaded,policy,optimizer,task_rng,update_rng)
    step()
    assert object_digest(dict(model.named_parameters()))==expected_weights
    assert object_digest(capture(policy,optimizer,task_rng,update_rng,[])['optimizer'])==expected
    assert manifest['weights_sha256']==object_digest(state['weights'])
    with pytest.raises(ValueError,match='identity changed'):
        load_state(tmp_path/'state.pt','different')
    (tmp_path/'state.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='state or its training identity changed'):
        load_state(tmp_path/'state.pt','test')


def test_common_recovery_requires_consecutive_crossings_and_preserves_censoring():
    protocol = Protocol()
    probes = [dict(update=i,env_return=v) for i,v in [(1,.67),(2,.6),(3,.67),(4,.67)]]
    assert recovery(probes,protocol)['confirmed_at']==4
    assert recovery(probes,protocol)['first_crossing']==3
    assert recovery(probes[:-1],protocol)['confirmed_at'] is None
    with pytest.raises(ValueError,match='distinct observed'):
        recovery([probes[0],probes[0]],protocol)
    assert shortfall(.5,[dict(update=2,env_return=.67)],.665)==pytest.approx(.165)


def history():
    return [{'iteration':1,'episodes_with_failure':0,'episodes':16},
            {'iteration':2,'episodes_with_failure':0,'episodes':16}]


def test_detector_has_one_full_window_and_no_noise_rearming():
    protocol = Protocol()
    cur = CuriosityConfig(weight=.02,boost='observed_failure',boost_factor=2,boost_updates=2)
    detector = OneShotDetector(cur,protocol,8,history())
    detector.observe(3,1.)
    assert detector.events==1
    assert detector.multiplier(4,None)==detector.multiplier(5,None)==2
    for it,rate in [(4,1.),(5,0.),(6,0.),(7,0.),(8,1.)]:
        detector.observe(it,rate)
    assert detector.events==1 and detector.multiplier(9,None)==1
    late = OneShotDetector(cur,protocol,8,history())
    late.observe(9,1.)
    assert late.events==0 and late.multiplier(10,None)==1


@pytest.mark.parametrize('boosted',[0,2])
def test_yoked_control_matches_actual_coefficient_exposure(boosted):
    protocol = Protocol()
    exposure = protocol.eta*(8+boosted*(protocol.boost_factor-1))
    weight = coefficient('dose_matched',protocol,exposure,8)
    assert weight*8==pytest.approx(exposure)
    assert coefficient('none',protocol)==0
    with pytest.raises(ValueError,match='completed detector'):
        coefficient('dose_matched',protocol)


def test_fixed_primary_seeds_and_unseen_panel_version():
    from benchmarks.common import load
    from empg.envs.novelgym_env import NovelGymBenchmark
    from empg.trainer import optimizer_minibatches
    protocol = Protocol();protocol.validate()
    assert len(list(branch_specs(protocol)))==21
    cfg = load('grpo','novelgym_fork')
    assert cfg.policy.stable_sampling and cfg.policy.vllm_batch_invariant
    for length in (16,528,1184):
        batches = optimizer_minibatches(length,cfg.train,np.random.default_rng(1))
        assert len(batches)==4
        assert sum(map(len,batches))==length
    old = NovelGymBenchmark(novelty='tool_swap',suite_version=5)
    new = NovelGymBenchmark(novelty='tool_swap',suite_version=6)
    assert not set(old.tasks('valid_unseen')) & set(new.tasks('valid_unseen'))
    assert new.tasks('valid_unseen')[0].endswith(':6000000')


def test_protocol_rejects_removing_seeds_or_incomplete_windows():
    with pytest.raises(ValueError,match='three distinct'):
        replace(Protocol(),seeds=(10,11)).validate()
    with pytest.raises(ValueError,match='counts'):
        replace(Protocol(),boost_updates=8).validate()


def test_detector_rejects_incomplete_calibration_history():
    with pytest.raises(ValueError,match='complete common-prefix'):
        OneShotDetector(CuriosityConfig(),Protocol(),8,history()[:1])


def measurements():
    return {'schema':1,'complete':True,
        'training':[{'regime':r,'steps':592,'gradient_rows':200,'rollout_seconds':10.,'update_seconds':u}
                    for r,u in [('baseline',80.),('novelty',100.)]],
        'evaluation':[{'regime':r,'steps':s,'tasks':8,'seconds':8.,'success':v}
                      for r,s,v in [('baseline',264,1.),('novelty',592,0.)]],
        'evaluation_shapes':[{'tasks_per_stream':n,'streams':2,'split':'valid_seen','horizon':74,
                              'steps':n*2*74,'seconds':t} for n,t in [(8,8.),(32,16.)]],
        'diversity':{'update_seconds':30.,'steps':128,'gradient_rows':128},
        'startup_seconds':30.,'shutdown_seconds':10.,'evaluation_session_overhead_seconds':0.}


def test_fixed_cohort_fit_uses_measured_costs_and_never_removes_conditions():
    result = fit(Protocol(),measurements())
    assert 8<=result['updates']<=20
    assert result['distinct_branches']==21 and result['seeds']==[10,11,12]
    assert result['optimizer_steps_per_branch']==Protocol().optimizer_steps*result['updates']
    assert result['estimated_seconds']<=12*3600*.92
    assert len(result['branch_estimates'])==21
    with pytest.raises(ValueError,match='does not fit'):
        fit(replace(Protocol(),hours=.001),measurements())
    bad = measurements();bad['diversity']['gradient_rows']=0
    with pytest.raises(ValueError,match='diversity'):
        fit(Protocol(),bad)


def test_fitter_uses_measured_parallel_panel_shapes_and_rejects_final_task_calibration():
    from copy import deepcopy
    protocol=replace(Protocol(),maximum_updates=8)
    original=measurements()
    expected=fit(protocol,original)
    changed=deepcopy(original)
    for row in changed['evaluation']:
        row['seconds']*=1000  # A smaller batch's per-episode rate cannot replace measured full-panel cost.
    assert fit(protocol,changed)==expected
    changed=deepcopy(original)
    changed['evaluation_shapes'][1]['seconds']+=10
    assert fit(protocol,changed)['estimated_seconds']-expected['estimated_seconds']==pytest.approx(21*10*1.1)
    for field,value in [('split','valid_unseen'),('steps',10**6),('seconds',float('nan'))]:
        changed=deepcopy(original);changed['evaluation_shapes'][1][field]=value
        with pytest.raises(ValueError,match='batch-shape timing'):
            fit(protocol,changed)
    changed=deepcopy(original);changed.pop('evaluation_shapes')
    with pytest.raises(ValueError,match='batch shapes must be measured'):
        fit(protocol,changed)


def test_active_rollout_compaction_preserves_episode_identity():
    from contextlib import nullcontext
    from empg.rollout import run_episodes
    class Policy:
        cfg = PolicyConfig(stable_sampling=True)
        _sampling_seed,_request_context = 17,None
        request_context,request_seeds = LLMPolicy.request_context,LLMPolicy.request_seeds
        calls = []
        def generate(self,prompts,greedy=False):
            self.calls.append((self._request_context,self.request_seeds(len(prompts))))
            return [[1]]*len(prompts),[[2]]*len(prompts),['look']*len(prompts)
        def generation(self):return nullcontext()
        def truncated(self,r):return False
    class Env:
        def __init__(self,task):self.task,self.turn=task,0
        def reset(self):return 'start',{'task':self.task,'admissible':['look']}
        def step(self,action):
            self.turn+=1
            return 'next',0.,self.turn==(1 if self.task=='a' else 2),{'task':self.task,'admissible':['look']}
        def close(self):pass
    bench = SimpleNamespace(make_env=Env,prompt=lambda *args:'prompt')
    policy = Policy()
    run_episodes(policy,bench,['a','b'],[0,1],2)
    assert policy.calls[0][0]==((('a',0),('b',0)),1)
    assert policy.calls[1][0]==((('b',0),),2)
    with policy.request_context([('b',0)],2):
        assert policy.calls[1][1]==policy.request_seeds(1)


def test_scalar_effects_keep_training_seeds_as_replicates():
    from benchmarks.nonstationary.forked.reporting import scalar_comparison
    left={s:{'auc':2.} for s in [10,11,12]}
    right={s:{'auc':1.} for s in [10,11,12]}
    result=scalar_comparison(left,right,'auc')
    assert result['delta']==-1 and result['ci95']==[-1,-1]
    assert result['seeds']==[10,11,12]
    with pytest.raises(ValueError,match='same nonempty'):
        scalar_comparison(left,{10:{'auc':1.}},'auc')


def test_rule_interaction_allows_only_the_intended_regime_difference():
    from benchmarks.nonstationary.forked.reporting import interaction
    def cell(value,regime):
        return [{'seed':s,'protocol':{'per_stream':{'intervention':{'regime':regime,'feedback':'generic'}}},
                 'per_task':[{'task':'same','env_return':value}]} for s in [10,11,12]]
    cells=[cell(.2,'novelty'),cell(.3,'novelty'),cell(.6,'baseline'),cell(.65,'baseline')]
    assert interaction(cells,'env_return')['delta']==pytest.approx(.05)
    cells[2][0]['protocol']['per_stream']['intervention']['feedback']='explicit'
    with pytest.raises(ValueError,match='beyond the physical regime'):
        interaction(cells,'env_return')


def test_saved_definition_canonicalizes_adapter_paths_and_rejects_protocol_drift(tmp_path,monkeypatch):
    from benchmarks.artifacts import write_json
    from benchmarks.nonstationary.forked.runner import parser,load_definition
    monkeypatch.chdir(tmp_path)
    adapter = tmp_path/'adapter';adapter.mkdir()
    (adapter/'adapter_config.json').write_text('{}')
    (adapter/'adapter_model.safetensors').write_bytes(b'weights')
    root = tmp_path/'study'
    args = parser().parse_args(['--root',str(root),'--initial-adapter','adapter'])
    _,first = load_definition(root,args)
    write_json(root/'experiment.json',first)
    _,second = load_definition(root,parser().parse_args(['--root',str(root)]))
    assert first==second
    with pytest.raises(ValueError,match='protocol changed'):
        load_definition(root,parser().parse_args(['--root',str(root),'--hours','13']))


def test_prefix_identity_binds_each_training_seed():
    from benchmarks.nonstationary.forked.protocol import fork_identity
    assert fork_identity('study',10)!=fork_identity('study',11)


@pytest.mark.parametrize('deadline_hit',[False,True])
def test_runner_resumes_fixed_cohort_in_donor_order_and_preserves_deadlines(tmp_path,monkeypatch,deadline_hit):
    import json
    import subprocess
    from benchmarks.artifacts import write_json
    from benchmarks.nonstationary.forked import runner, reporting
    from benchmarks.nonstationary.forked.protocol import branch_name
    monkeypatch.chdir(tmp_path)
    plan = write_finished_study(tmp_path)
    plan['workload']['branch_estimates'] = {branch_name(s):100. for s in branch_specs(Protocol())}
    write_json(tmp_path/'plan.json',plan)
    pending = ['switch_detected_s10','switch_dose_matched_s10']
    markers = {}
    for name in pending:
        path = tmp_path/'branches'/name/'complete.json'
        markers[name] = json.loads(path.read_text())
        path.unlink()
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'load_definition',lambda *a:(Protocol(),{'identity':'test'}))
    monkeypatch.setattr(runner,'verify_plan',lambda *a:plan)
    monkeypatch.setattr(reporting,'report',lambda *a:None)
    calls = []
    def phase(root,worker,*,seed,schedule,treatment,timeout):
        name = branch_name(dict(seed=seed,schedule=schedule,treatment=treatment))
        calls.append(name)
        assert worker=='branch' and timeout>0
        if deadline_hit:
            raise subprocess.TimeoutExpired('branch',timeout)
        if treatment=='dose_matched':
            assert (root/'branches'/pending[0]/'complete.json').exists()
        write_json(root/'branches'/name/'complete.json',markers[name])
    monkeypatch.setattr(runner,'phase',phase)
    assert runner.main(['--root',str(tmp_path)])==(124 if deadline_hit else 0)
    state = json.loads((tmp_path/'system_run.json').read_text())
    assert state['status']==('interrupted_or_deadline' if deadline_hit else 'complete')
    assert calls==(pending[:1] if deadline_hit else pending)
    if not deadline_hit:
        calls.clear()
        assert runner.main(['--root',str(tmp_path)])==0
        assert calls==[]  # All verified completed branches are retained on resume.


def write_finished_study(tmp_path):
    import json
    from benchmarks.artifacts import write_json
    from benchmarks.nonstationary.forked.protocol import branch_name
    from benchmarks.nonstationary.forked.state import file_digest
    protocol = Protocol()
    plan={'identity':'test','protocol':protocol.to_dict(),'workload':{'updates':8}}
    for spec in branch_specs(protocol):
        seed,schedule,treatment=spec['seed'],spec['schedule'],spec['treatment']
        directory=tmp_path/'branches'/branch_name(spec);directory.mkdir(parents=True)
        value = .66 if schedule=='stationary' else {'none':.60,'constant':.61,'detected':.64,'dose_matched':.62}[treatment]
        result={'seed':seed,'protocol':{'per_stream':{'intervention':{'regime':'novelty' if schedule=='switch' else 'baseline'}}},
                'all':1.,'env_return':value,'per_task':[{'task':t,'success_rate':1.,'env_return':value} for t in ['a','b']]}
        write_json(directory/'final.json',result)
        write_json(directory/'initial_state.json',{'fork':seed})
        boost=[2,3] if treatment=='detected' and schedule=='switch' else []
        equivalent='constant' if treatment=='detected' and not boost else treatment
        rows=[]
        for i in range(1,9):
            rows.append({'post_update':i,'episodes':16,'success':1.,'env_return_sum':16*value,
                'failed_actions':16,'first_harvest_step_sum':48,'first_harvest_observed_episodes':16,
                'n_steps':528,'optimizer_steps':4,'trajectory_sha256':f'{seed}-{schedule}-{equivalent}-{i}'})
        (directory/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        write_json(directory/'probes.json',[dict(update=i,env_return=value) for i in range(1,9)])
        marker={**spec,'identity':'test','updates':8,'coefficient_exposure':.2 if boost else .16,
                'optimizer_steps':32,'actual_boost_updates':boost,'detector_triggers':[1] if boost else [],
                'final_success':1.,'final_return':value,'final_weights_sha256':f'w-{seed}-{schedule}-{equivalent}',
                'final_optimizer_sha256':f'o-{seed}-{schedule}-{equivalent}',
                'shortfall_auc_updates':4 if treatment=='none' else 2,
                'recovery':{'status':'not observed (right-censored)'}}
        marker['artifacts']={p.name:file_digest(p) for p in directory.iterdir()}
        write_json(directory/'complete.json',marker)
    return plan


def test_full_report_keeps_return_effects_and_stationary_interactions(tmp_path,monkeypatch):
    from benchmarks.nonstationary.forked import reporting
    monkeypatch.setattr(reporting,'plot_curves',lambda *a:None)
    plan=write_finished_study(tmp_path)
    result=reporting.report(tmp_path,plan)
    effect=next(r for r in result['comparisons'] if r['schedule']=='switch-minus-stationary'
                and r['candidate']=='detected' and r['control']=='constant' and r['metric']=='env_return')
    assert effect['delta']==pytest.approx(.03) and effect['seeds']==[10,11,12]
    assert all(r['delta']==0 for r in result['comparisons'] if r['metric']=='success_rate')
    auc=next(r for r in result['adaptation_comparisons'] if r['schedule']=='switch'
             and r['candidate']=='detected' and r['control']=='none' and r['metric']=='shortfall_auc_updates')
    assert auc['delta']==-2 and auc['better']=='lower'
    assert all(r['complete'] for r in result['runs'])


def test_report_never_turns_a_missing_primary_branch_into_a_two_seed_comparison(tmp_path,monkeypatch):
    from benchmarks.nonstationary.forked import reporting
    monkeypatch.setattr(reporting,'plot_curves',lambda *a:None)
    plan=write_finished_study(tmp_path)
    (tmp_path/'branches/switch_detected_s12/complete.json').unlink()
    result=reporting.report(tmp_path,plan)
    assert not any(r['schedule']=='switch' and r['candidate']=='detected' for r in result['comparisons'])
    assert not any(r['schedule']=='switch-minus-stationary' and r['candidate']=='detected' for r in result['comparisons'])
    assert sum(r['complete'] for r in result['runs'])==20


def test_artifact_integrity_is_required_even_for_completed_results(tmp_path,monkeypatch):
    from benchmarks.nonstationary.forked import reporting
    monkeypatch.setattr(reporting,'plot_curves',lambda *a:None)
    plan=write_finished_study(tmp_path)
    (tmp_path/'branches/switch_none_s10/final.json').write_text('{}')
    with pytest.raises(ValueError,match='artifact is missing or changed'):
        reporting.report(tmp_path,plan)


def test_interrupted_completion_temporary_is_not_hashed_as_a_committed_artifact(tmp_path):
    from benchmarks.artifacts import write_json
    from benchmarks.nonstationary.forked.state import artifact_manifest,verify_complete
    directory=tmp_path/'switch_none_s10';directory.mkdir()
    (directory/'final.json').write_text('{}')
    (directory/'complete.json.tmp').write_text('interrupted prior write')
    marker={'identity':'test','updates':8,'schedule':'switch','treatment':'none','seed':10,
            'artifacts':artifact_manifest(directory)}
    assert set(marker['artifacts'])=={'final.json'}
    write_json(directory/'complete.json',marker)
    assert verify_complete(directory,'test',8)==marker


def test_detector_warmup_tracks_actual_qualified_prefix_length():
    protocol=Protocol()
    rows=[{'iteration':i,'episodes_with_failure':0,'episodes':16} for i in range(1,5)]
    detector=OneShotDetector(CuriosityConfig(boost_factor=2,boost_updates=2),protocol,8,rows)
    detector.observe(5,1.)
    assert detector.events==1 and detector.multiplier(6,None)==2


@pytest.mark.parametrize('qualified_at',[4,None])
def test_baseline_warmup_preserves_return_floor_and_never_trains_changed_rules(tmp_path,monkeypatch,qualified_at):
    from benchmarks.nonstationary.forked import engine as module
    class FakeEngine:
        def __init__(self,cfg):
            self.policy=SimpleNamespace(model=torch.nn.Linear(2,1))
            self.optimizer=torch.optim.AdamW(self.policy.model.parameters())
            self.task_rng,self.update_rng=np.random.default_rng(1),np.random.default_rng(2)
            self.iteration=0;self.startup_seconds=1.
        def step(self,iteration,regime,cur):
            assert regime=='baseline' and cur.weight==0
            self.iteration=iteration
            return {'iteration':iteration,'episodes':16,'episodes_with_failure':0}
        def close(self):pass
    calls=[]
    def fake_panel(policy,cfg,protocol,regime):
        # Native math and gradients are covered separately; this checks the
        # qualification/stopping transaction with controlled development scores.
        count=len(__import__('json').loads((tmp_path/'prefixes/s10/metrics.json').read_text()))
        calls.append((count,regime))
        value=.65 if qualified_at is not None and count>=qualified_at else .42
        return {'all':1. if regime=='baseline' else 0.,'env_return':value if regime=='baseline' else -.74,
            'per_task':[{'task':'a'}], 'repeats':[{'per_task':[{'task':'a','score':value if regime=='baseline' else -.74}]}],
            'protocol':{'sampling_seeds':[17,29],
                'per_stream':{'intervention':{'regime':regime}}}}
    monkeypatch.setattr(module,'Engine',FakeEngine);monkeypatch.setattr(module,'panel',fake_panel)
    cfg=SimpleNamespace(seed=10,advantage=SimpleNamespace(curiosity=CuriosityConfig()))
    if qualified_at:
        result=module.prefix(cfg,Protocol(),tmp_path,'test')
        assert result['prefix_updates']==4
        assert calls==[(2,'baseline'),(4,'baseline'),(4,'novelty')]
        assert (tmp_path/'prefixes/s10/state.json').exists()
        from benchmarks.artifacts import write_json
        from benchmarks.nonstationary.forked.protocol import fork_identity
        write_json(tmp_path/'experiment.json',{'identity':'test'})
        imported=module.prefix(cfg,Protocol(),tmp_path/'imported','new_study',source=tmp_path)
        assert imported['producer']['exact_panel_replay']
        assert imported['producer']['state_sha256']==result['state_sha256']
        assert calls[-2:]==[(4,'baseline'),(4,'novelty')]
        before,_=load_state(tmp_path/'prefixes/s10/state.pt',fork_identity('test',10))
        after,_=load_state(tmp_path/'imported/prefixes/s10/state.pt',fork_identity('new_study',10))
        assert object_digest(before)==object_digest(after)
    else:
        with pytest.raises(RuntimeError,match='failed competence'):
            module.prefix(cfg,Protocol(),tmp_path,'test')
        assert calls==[(n,'baseline') for n in (2,4,6,8)]
        assert not (tmp_path/'prefixes/s10/state.json').exists()


def test_memory_stress_trajectories_use_the_real_state_key_contract():
    from benchmarks.nonstationary.forked.engine import memory_trajectories
    trajectories=memory_trajectories(1536,256)
    assert len(trajectories)==8
    for t in trajectories:
        assert len(t.steps[0].prompt_ids)==1536
        assert len(t.steps[0].response_ids)==256
        for key in ('obs','progress'):
            assert len(t.key_seq(key))==2


def test_post_fork_budget_reduces_episodes_while_preserving_groups_and_shared_baseline():
    from benchmarks.common import load
    from benchmarks.nonstationary.forked.protocol import post_config
    prefix=load('grpo','novelgym_fork')
    post=post_config(prefix,Protocol())
    assert prefix.train.games_per_iter*prefix.train.group_size==16
    assert prefix.train.mini_batches==4
    assert post.train.games_per_iter*post.train.group_size==8
    assert post.train.group_size==4 and post.train.mini_batches==2
    assert post.train.ppo_epochs==1


def test_replay_worker_records_actual_post_fork_runtime_settings(tmp_path,monkeypatch):
    import json
    from benchmarks.common import load
    from benchmarks.nonstationary import calibration
    from benchmarks.nonstationary.forked import runner,engine
    monkeypatch.setattr(engine,'setup_execution',lambda:None)
    monkeypatch.setattr(engine,'replay_worker',lambda *a,**k:{'passed':True})
    monkeypatch.setattr(runner,'config',lambda *a:load('grpo','novelgym_fork'))
    monkeypatch.setattr(calibration,'runtime_identity',lambda c:{'episodes':c.train.games_per_iter*c.train.group_size,
                                                               'optimizer_steps':c.train.mini_batches})
    args=SimpleNamespace(worker='fork_replay',worker_seed=10)
    assert runner.worker(tmp_path,args,Protocol(),{'identity':'study','initial_adapter':'unused'})==0
    result=json.loads((tmp_path/'preparation/fork_replay.json').read_text())
    assert result['runtime']=={'episodes':16,'optimizer_steps':4}
    assert result['post_runtime']=={'episodes':8,'optimizer_steps':2}


def test_prefix_reuse_rejects_changed_baseline_configuration_and_producer_identity(tmp_path):
    import json
    from benchmarks.artifacts import write_json
    from benchmarks.nonstationary.forked.runner import definition
    from benchmarks.nonstationary.forked.protocol import fingerprint
    adapter=tmp_path/'adapter';adapter.mkdir()
    (adapter/'adapter_config.json').write_text('{}')
    (adapter/'adapter_model.safetensors').write_bytes(b'weights')
    producer=definition(Protocol(),adapter)
    producer['identity']=fingerprint(producer)
    source=tmp_path/'source'
    write_json(source/'experiment.json',producer)
    for seed in Protocol().seeds:
        write_json(source/'prefixes'/f's{seed}'/'state.json',{'seed':seed})
    reused=definition(Protocol(),adapter,source)
    assert reused['prefix_source']['root']==str(source.resolve())
    producer['base_config']['train']['lr']*=2
    write_json(source/'experiment.json',producer)
    with pytest.raises(ValueError,match='recorded identity'):
        definition(Protocol(),adapter,source)
    producer['identity']=fingerprint({k:v for k,v in producer.items() if k!='identity'})
    write_json(source/'experiment.json',producer)
    with pytest.raises(ValueError,match='identical baseline configuration'):
        definition(Protocol(),adapter,source)


def test_numerical_signature_allows_planner_changes_but_rejects_method_changes(tmp_path):
    import shutil
    from pathlib import Path
    from benchmarks.nonstationary.forked.evidence import numerical_signature
    directory=Path('benchmarks/nonstationary/forked')
    for name in ('engine.py','state.py','evaluation.py','protocol.py'):
        shutil.copyfile(directory/name,tmp_path/name)
    shutil.copyfile('benchmarks/configs/tiers/novelgym_fork.yaml',tmp_path/'tier.yaml')
    expected=numerical_signature(tmp_path,'core')
    path=tmp_path/'protocol.py'
    text=path.read_text();path.write_text(text[:text.index('def fit(')]+'def fit(protocol,calibration):\n    return {}\n')
    assert numerical_signature(tmp_path,'core')==expected
    path.write_text(path.read_text().replace('return 0.','return 1.'))
    assert numerical_signature(tmp_path,'core')!=expected


def test_qualification_cache_preserves_full_state_and_detects_changed_producer_source(tmp_path):
    import json
    import shutil
    from pathlib import Path
    from benchmarks.artifacts import write_json
    from benchmarks.nonstationary.calibration import execution_fingerprint
    from benchmarks.nonstationary.forked.runner import definition
    from benchmarks.nonstationary.forked.protocol import fingerprint,fork_identity
    from benchmarks.nonstationary.forked.state import file_digest
    from benchmarks.nonstationary.forked.evidence import reuse_qualification,compatible_source
    adapter=tmp_path/'adapter';adapter.mkdir()
    (adapter/'adapter_config.json').write_text('{}');(adapter/'adapter_model.safetensors').write_bytes(b'weights')
    producer=definition(Protocol(),adapter);producer['identity']=fingerprint(producer)
    source=tmp_path/'source';write_json(source/'experiment.json',producer)
    snapshot=source/'preparation/source_code';snapshot.mkdir(parents=True)
    for path in Path('benchmarks/nonstationary/forked').glob('*.py'):
        shutil.copyfile(path,snapshot/path.name)
    shutil.copyfile('benchmarks/configs/tiers/novelgym_fork.yaml',snapshot/'tier.yaml')
    certificate={'producer_code_sha256':producer['code_sha256'],'core_sha256':execution_fingerprint(),
                 'files':{p.name:file_digest(p) for p in snapshot.iterdir()}}
    write_json(source/'preparation/source_certificate.json',certificate)
    policy=SimpleNamespace(model=torch.nn.Linear(2,1));optimizer=torch.optim.AdamW(policy.model.parameters())
    state=capture(policy,optimizer,np.random.default_rng(1),np.random.default_rng(2),history())
    manifests={}
    for seed in Protocol().seeds:
        manifests[seed]=save_state(source/'prefixes'/f's{seed}'/'state.pt',state,
            {'identity':fork_identity(producer['identity'],seed),'seed':seed,'qualification':{'passed':True}})
    write_json(source/'preparation/fork_replay.json',{'identity':producer['identity'],'passed':True,
        'memory_checks':[{'passed':True},{'passed':True}],'fork_sha256':manifests[10]['state_sha256']})
    experiment={**producer,'prefix_source':{'root':str(source)}}
    experiment['identity']=fingerprint({k:v for k,v in experiment.items() if k!='identity'})
    destination=tmp_path/'new';assert reuse_qualification(destination,Protocol(),experiment)
    restored,_=load_state(destination/'prefixes/s10/state.pt',fork_identity(experiment['identity'],10))
    assert object_digest(restored)==object_digest(state)
    reused=json.loads((destination/'preparation/fork_replay.json').read_text())
    assert reused['producer']['identity']==producer['identity']
    assert reused['fork_sha256']==manifests[10]['state_sha256']
    # A second import binds the producer's applicability field to its current
    # full state, while preserving the original GPU replay archive identity.
    write_json(destination/'experiment.json',experiment)
    shutil.copytree(snapshot,destination/'preparation/source_code')
    write_json(destination/'preparation/source_certificate.json',certificate)
    reused['fork_sha256']='original_archive_identity'
    write_json(destination/'preparation/fork_replay.json',reused)
    third={**experiment,'protocol':replace(Protocol(),hours=12.5).to_dict(),
           'prefix_source':{'root':str(destination)}}
    third['identity']=fingerprint({k:v for k,v in third.items() if k!='identity'})
    assert reuse_qualification(tmp_path/'third',replace(Protocol(),hours=12.5),third)
    restored,_=load_state(tmp_path/'third/prefixes/s10/state.pt',fork_identity(third['identity'],10))
    assert object_digest(restored)==object_digest(state)
    (snapshot/'engine.py').write_text('changed implementation')
    with pytest.raises(ValueError,match='source snapshot changed'):
        compatible_source(source,experiment)
