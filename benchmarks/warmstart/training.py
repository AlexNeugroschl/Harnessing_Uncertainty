"""Response-only teacher forcing with exact token-mean gradient accumulation."""
import json
import math
import time

import numpy as np
import torch

from benchmarks.artifacts import write_json
from benchmarks.confidence.engine import execution_identity, observe
from benchmarks.nonstationary.adaptation_diagnostic import check_runtime, latest_snapshot, prune_snapshots
from benchmarks.nonstationary.forked.engine import setup_execution
from benchmarks.nonstationary.forked.state import capture, restore, save_state, object_digest, artifact_manifest, file_digest
from empg.envs.base import make_benchmark
from empg.policy import LLMPolicy, token_microbatches
from empg.trainer import seed_everything, gpu_memory_check
from .data import Spec, config
from benchmarks.confidence.protocol import digest, verify_artifacts


def windows(examples, spec):
    """Fixed membership across resume; sort only inside each optimizer batch."""
    result = []
    for epoch in range(spec.epochs):
        indices = np.random.default_rng(np.random.SeedSequence([spec.seed, epoch, 421])).permutation(len(examples))
        for start in range(0, len(indices), spec.batch_examples):
            result.append((epoch+1, indices[start:start+spec.batch_examples].tolist()))
    return result


def response_loss(logp, mask, total_tokens):
    if total_tokens <= 0 or logp.shape != mask.shape:
        raise ValueError('Invalid response-token loss inputs')
    return -logp.masked_select(mask).sum()/total_tokens


def supervised_update(policy, optimizer, examples, indices, max_grad_norm=1.):
    if not indices:
        raise ValueError('Empty supervised optimizer batch')
    total_tokens = sum(len(examples[i]['response_ids']) for i in indices)
    lengths = [len(r['prompt_ids'])+len(r['response_ids']) for r in examples]
    order = sorted(indices, key=lambda i: lengths[i])
    policy.model.train()
    for module in policy.model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.
    started = time.perf_counter()
    for batch in token_microbatches(order, lengths, policy.cfg.micro_batch_size, policy.cfg.micro_batch_tokens):
        logp, _, mask = policy.forward_logprobs([examples[i]['prompt_ids'] for i in batch],
                                               [examples[i]['response_ids'] for i in batch])
        if int(mask.sum()) != sum(len(examples[i]['response_ids']) for i in batch):
            raise RuntimeError('Supervised response mask omitted or added target tokens')
        loss = response_loss(logp, mask, total_tokens)
        loss.backward()
        loss_sum += float(loss.detach())
    norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm))
    if not math.isfinite(loss_sum) or not math.isfinite(norm):
        raise RuntimeError('Nonfinite supervised loss or gradient norm')
    optimizer.step()
    policy.model.eval()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return {'loss': loss_sum, 'response_tokens': total_tokens, 'examples': len(indices),
            'gradient_norm': norm, 'seconds': time.perf_counter()-started, 'optimizer_steps': 1}


def teacher_nll(policy, examples):
    with torch.no_grad():
        scores, _ = policy.score([r['prompt_ids'] for r in examples], [r['response_ids'] for r in examples],
                                 with_entropy=False)
    tokens = sum(len(row) for row in scores)
    if tokens != sum(len(r['response_ids']) for r in examples):
        raise RuntimeError('Teacher-forced likelihood omitted target tokens')
    value = -sum(float(row.double().sum()) for row in scores)/tokens
    if not math.isfinite(value):
        raise RuntimeError('Nonfinite teacher-forced likelihood')
    return {'nll_per_response_token': value, 'response_tokens': tokens}


class Engine:
    def __init__(self, cfg):
        setup_execution()
        seed_everything(cfg.seed)
        self.cfg = cfg
        if cfg.advantage.curiosity.weight != 0 or cfg.nonstationary.enabled:
            raise ValueError('Warm-start diagnostic must disable curiosity and rule changes')
        self.policy = LLMPolicy(cfg.policy, seed=cfg.seed)
        self.bench = None
        try:
            self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=cfg.train.lr,
                weight_decay=cfg.train.weight_decay, foreach=False)
            self.bench = make_benchmark(cfg.benchmark, **cfg.env)
            self.task_rng = np.random.default_rng(cfg.seed)
            self.update_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 1]))
        except BaseException:
            self.close()
            raise

    def capture(self, history):
        return capture(self.policy, self.optimizer, self.task_rng, self.update_rng, history)

    def restore(self, state):
        restore(state, self.policy, self.optimizer, self.task_rng, self.update_rng)

    def close(self):
        try:
            if self.bench is not None:
                self.bench.close()
        finally:
            self.policy.close()


def evaluate_stage(engine, state, root, study, name, nll):
    path = root/'evaluations'/f'{name}.json'
    signature = object_digest(state)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous['identity'] != study['identity'] or previous['state_sha256'] != signature:
            raise ValueError('Warm-start evaluation belongs to another model state')
        return previous
    spec = Spec.from_dict(study['spec'])
    development = [observe(engine, state, study['tasks']['development'], 1., stream) for stream in spec.streams]
    train_probe = observe(engine, state, study['tasks']['train_probe'], 1., spec.streams[0])
    result = {'identity': study['identity'], 'stage': name, 'state_sha256': signature,
              'development': development, 'train_probe': train_probe, 'training_nll': nll}
    write_json(path, result)
    return result


def train_worker(root, study, *, smoke=False):
    spec = Spec.from_dict(study['spec'])
    cfg = config(root, spec)
    marker = json.loads((root/'data/complete.json').read_text())
    if marker['identity'] != study['identity']:
        raise ValueError('Dataset definition changed')
    verify_artifacts(root/'data', marker['artifacts'])
    examples = json.loads((root/'data/demonstrations.json').read_text())['examples']
    plan = windows(examples, spec)
    if smoke:
        plan = plan[:2]
    work = root/'validation' if smoke else root
    state_id = digest({'study': study['identity'], 'data': marker['artifacts'], 'smoke': smoke})
    engine = Engine(cfg)
    started = time.perf_counter()
    try:
        runtime = execution_identity(cfg)
        header_path = work/'execution.json'
        initial = engine.capture([])
        initial_hash = object_digest(initial)
        if header_path.exists():
            header = json.loads(header_path.read_text())
            if header['identity'] != state_id or header['initial_sha256'] != initial_hash:
                raise ValueError('Warm-start initialization or training identity changed')
            check_runtime(header['runtime'], runtime)
        else:
            write_json(header_path, {'identity': state_id, 'runtime': runtime, 'initial_sha256': initial_hash})
        committed = latest_snapshot(work/'training', state_id)
        if committed:
            state, checkpoint = committed
            done = checkpoint['post_update']
            if len(state['history']) != done or done > len(plan):
                raise ValueError('Supervised checkpoint and batch plan disagree')
            engine.restore(state)
        else:
            state, done = initial, 0
            save_state(work/'training/snapshots/u0000/state.pt', state,
                       {'identity': state_id, 'post_update': 0})
        history = list(state['history'])
        if not smoke:
            if done == 0:
                nll = teacher_nll(engine.policy, examples)
                evaluate_stage(engine, state, root, study, 'before', nll)
            elif not (root/'evaluations/before.json').exists():
                raise ValueError('Resumed supervised model has no baseline evaluation')
        # The smoke test measures real loss improvement on the first update batch.
        smoke_examples = [examples[i] for i in plan[0][1]]
        before_nll = None
        if smoke:
            initial_nll_path = work/'initial_nll.json'
            if initial_nll_path.exists():
                saved_nll = json.loads(initial_nll_path.read_text())
                if saved_nll['identity'] != state_id:
                    raise ValueError('GPU smoke likelihood belongs to another dataset')
                before_nll = saved_nll['nll']
            elif done == 0:
                before_nll = teacher_nll(engine.policy, smoke_examples)
                write_json(initial_nll_path, {'identity': state_id, 'nll': before_nll})
            else:
                raise ValueError('Resumed GPU smoke has no initial likelihood')
        for update_index in range(done, len(plan)):
            epoch, indices = plan[update_index]
            stats = supervised_update(engine.policy, engine.optimizer, examples, indices, cfg.train.max_grad_norm)
            stats.update(update=update_index+1, epoch=epoch)
            history.append(stats)
            state = engine.capture(history)
            save_state(work/'training/snapshots'/f'u{update_index+1:04d}'/'state.pt', state,
                       {'identity': state_id, 'post_update': update_index+1})
            prune_snapshots(work/'training', {0, update_index, update_index+1}, state_id)
            write_json(work/'training/metrics.json', history)
            write_json(work/'worker_status.json', {'status': 'training', 'completed_updates': update_index+1,
                       'planned_updates': len(plan), 'epoch': epoch, 'loss': stats['loss']})
            print(f'SFT update {update_index+1}/{len(plan)}, epoch {epoch}, NLL {stats["loss"]:.4f}', flush=True)
        final_nll = teacher_nll(engine.policy, smoke_examples if smoke else examples)
        changed = object_digest(state['weights']) != object_digest(initial['weights'])
        if not changed or not history:
            raise RuntimeError('Supervised warm-start did not update the adapter')
        if smoke:
            write_json(work/'smoke.json', {'identity': study['identity'], 'complete': True,
                'optimizer_steps': len(history), 'adapter_changed': changed,
                'before_batch_nll': before_nll, 'after_batch_nll': final_nll,
                'seconds': time.perf_counter()-started, **gpu_memory_check(),
                'interpretation': 'Real GPU optimizer check only; no environment-learning result.'})
        else:
            engine.policy.save(str(root/'adapter'))
            evaluate_stage(engine, state, root, study, 'after', final_nll)
            write_json(root/'training/metrics.json', history)
            from .reporting import report
            report(root, study)
            artifacts = {**{f'evaluations/{k}': v for k, v in artifact_manifest(root/'evaluations').items()},
                         **{f'adapter/{k}': v for k, v in artifact_manifest(root/'adapter').items()},
                         **{f'training/{k}': v for k, v in artifact_manifest(root/'training').items()},
                         **{name: file_digest(root/name) for name in
                            ('execution.json', 'data/complete.json', 'data/demonstrations.json')}}
            write_json(root/'complete.json', {'identity': study['identity'], 'optimizer_steps': len(history),
                       'artifacts': artifacts, 'adapter_changed': changed})
    finally:
        engine.close()
