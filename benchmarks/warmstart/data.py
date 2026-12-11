"""Native-verified demonstrations with the same public prompts as evaluation."""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time

from benchmarks.artifacts import write_json
from benchmarks.confidence.protocol import digest, verify_artifacts


@dataclass(frozen=True)
class Spec:
    seed: int = 101
    train_tasks: int = 48
    development_tasks: int = 24
    epochs: int = 2
    batch_examples: int = 16
    learning_rate: float = 5e-5
    hours: float = 4.
    selection_seed: int = 20261209
    streams: tuple = (17, 29)

    def validate(self):
        import math
        if (any(type(v) is not int or v < 1 for v in
                (self.train_tasks, self.development_tasks, self.epochs, self.batch_examples))
                or self.train_tasks < 6 or self.development_tasks < 6
                or type(self.seed) is not int or self.seed < 0
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not math.isfinite(self.hours) or self.hours <= 0
                or len(self.streams) != 2 or len(set(self.streams)) != 2
                or any(type(v) is not int or v < 0 for v in self.streams)):
            raise ValueError('Invalid fixed warm-start protocol')

    def to_dict(self):
        return {**asdict(self), 'streams': list(self.streams)}

    @classmethod
    def from_dict(cls, value):
        spec = cls(**{**value, 'streams': tuple(value['streams'])})
        spec.validate()
        return spec


def config(root, spec):
    from benchmarks.confidence.protocol import arm_config
    cfg = arm_config('empg', root, spec.seed, 8)
    return replace(cfg, name='alfworld_demo_warmstart',
                   train=replace(cfg.train, lr=spec.learning_rate))


def teacher_response(action):
    # ALFWorld supplies actions, not reasoning annotations. Do not invent CoT.
    if any(c in action for c in ('<', '>')) or not action.strip():
        raise ValueError('Invalid native expert action')
    return '<think></think>\n<action>'+action+'</action>'


def demonstration(benchmark, task, max_steps=50):
    """Fail on any selected invalid walkthrough, without score-based replacement."""
    actions = json.loads(Path(task).read_text()).get('walkthrough')
    if not isinstance(actions, list) or not actions or len(actions) > max_steps:
        raise ValueError(f'Absent or over-horizon native walkthrough: {task}')
    env = benchmark.make_env(task)
    rows, history = [], []
    try:
        observation, info = env.reset()
        if info['won']:
            raise ValueError('Demonstration starts in a solved state')
        for step, action in enumerate(actions, 1):
            if not isinstance(action, str) or action not in info['admissible']:
                raise ValueError(f'Inadmissible expert action at {task}, step {step}: {action}')
            prompt = benchmark.prompt(info['task'], observation, info['admissible'], history)
            response = teacher_response(action)
            next_observation, _, done, next_info = env.step(action)
            if next_info.get('diagnostics', {}).get('failed'):
                raise ValueError(f'Failed native expert transition at {task}, step {step}')
            rows.append({'task': task, 'step': step, 'prompt': prompt, 'response': response,
                         'action': action, 'next_observation': next_observation, 'won': bool(next_info['won'])})
            history.append((observation, action))
            observation, info = next_observation, next_info
            if done:
                break
        if not rows or not info['won']:
            raise ValueError(f'Selected native walkthrough did not solve the task: {task}')
    finally:
        env.close()
    return rows


def code_manifest():
    from benchmarks.nonstationary.calibration import execution_fingerprint
    from benchmarks.nonstationary.forked.state import file_digest
    root = Path(__file__).resolve().parents[2]
    files = [*sorted((root/'benchmarks/warmstart').glob('*.py')), root/'run_alfworld_warmstart.py']
    files += [root/p for p in ('benchmarks/confidence/protocol.py', 'benchmarks/confidence/runner.py',
        'benchmarks/confidence/engine.py', 'benchmarks/nonstationary/forked/state.py',
        'benchmarks/nonstationary/forked/engine.py', 'benchmarks/nonstationary/adaptation_diagnostic.py',
        'benchmarks/process.py', 'benchmarks/artifacts.py', 'benchmarks/common.py',
        'benchmarks/confidence_smoke.py', 'empg/envs/batch.py', 'empg/envs/worker.py', 'run_benchmarks.py',
        'benchmarks/configs/base.yaml', 'benchmarks/configs/arms/empg.yaml',
        'benchmarks/configs/tiers/paper_lora.yaml', 'benchmarks/configs/tiers/paper_lora_fast.yaml',
        'benchmarks/configs/tiers/paper_overnight.yaml', 'benchmarks/configs/tiers/paper_optimized.yaml')]
    return {'core_sha256': execution_fingerprint(),
            'files': {p.relative_to(root).as_posix(): file_digest(p) for p in files}}


def definition(root, spec):
    from benchmarks.evaluate import select_tasks
    from empg.envs.base import make_benchmark
    from empg.config import config_dict
    from benchmarks.nonstationary.forked.state import file_digest
    spec.validate()
    cfg = config(root, spec)
    benchmark = make_benchmark(cfg.benchmark, **cfg.env)
    try:
        train = select_tasks(benchmark.tasks('train'), benchmark,
            replace(cfg.eval, max_tasks=spec.train_tasks, selection_seed=spec.selection_seed))
        development = select_tasks(benchmark.tasks('valid_seen'), benchmark,
            replace(cfg.eval, max_tasks=spec.development_tasks, selection_seed=spec.selection_seed+1))
        if len(train) != spec.train_tasks or len(development) != spec.development_tasks or set(train) & set(development):
            raise ValueError('Missing or overlapping native warm-start task panels')
        # Six fixed training probes distinguish imitation from generalization.
        train_probe = [next(t for t in train if benchmark.task_type(t) == kind)
                       for kind in sorted({benchmark.task_type(t) for t in train})]
    finally:
        benchmark.close()
    files = [p for task in train+development for p in (Path(task), Path(task).parent/'traj_data.json')]
    result = {'schema': 1, 'spec': spec.to_dict(), 'config': config_dict(cfg),
        'tasks': {'train': train, 'development': development, 'train_probe': train_probe},
        'task_files': {str(p): file_digest(p) for p in files}, 'code': code_manifest(),
        'objective': 'Response-token mean negative log likelihood of native expert actions, including EOS; prompt and pad tokens are masked. No RL update or curiosity reward.',
        'interpretation': 'Single-seed baseline-readiness diagnostic, not evidence of EMPG or curiosity efficacy.',
        'readiness': {'minimum_after_success': .125, 'minimum_paired_improvement': .10},
        'teacher_format': 'Empty think tags and the expert action; no reasoning annotations are invented.'}
    result['identity'] = digest(result)
    return result


def prepare_dataset(root, study):
    from transformers import AutoTokenizer
    from empg.policy import LLMPolicy, model_source
    from empg.envs.base import make_benchmark
    from benchmarks.nonstationary.forked.state import file_digest
    marker_path = root/'data/complete.json'
    if marker_path.exists():
        marker = json.loads(marker_path.read_text())
        if marker['identity'] != study['identity']:
            raise ValueError('Demonstrations belong to a different warm-start test')
        verify_artifacts(root/'data', marker['artifacts'])
        return marker
    started = time.perf_counter()
    cfg = config(root, Spec.from_dict(study['spec']))
    encoder = LLMPolicy.__new__(LLMPolicy)
    encoder.cfg = cfg.policy
    encoder.tokenizer = AutoTokenizer.from_pretrained(model_source(cfg.policy), local_files_only=True)
    if encoder.tokenizer.eos_token_id is None:
        raise ValueError('The pinned tokenizer has no EOS token')
    benchmark = make_benchmark(cfg.benchmark, **{**cfg.env, 'workers': 0})
    examples, games = [], []
    try:
        available_train = set(benchmark.tasks('train'))
        if any(t not in available_train for t in study['tasks']['train']):
            raise ValueError('Demonstrations must come exclusively from the training split')
        for task in study['tasks']['train']:
            rows = demonstration(benchmark, task, cfg.train.max_steps)
            for row in rows:
                row['prompt_ids'] = encoder.encode_prompt(row['prompt'])
                ids = encoder.tokenizer(row['response'], add_special_tokens=False)['input_ids']
                row['response_ids'] = [*ids, encoder.tokenizer.eos_token_id]
                if (len(row['response_ids']) > cfg.policy.max_new_tokens
                        or len(row['prompt_ids'])+len(row['response_ids']) > cfg.policy.micro_batch_tokens):
                    raise ValueError('Expert example exceeds the fixed token budget; no truncation was applied')
            examples.extend(rows)
            games.append({'task': task, 'type': benchmark.task_type(task), 'steps': len(rows), 'won': True})
            print(f'Validated training demonstration {len(games)}/{len(study["tasks"]["train"])}', flush=True)
    finally:
        benchmark.close()
    path = root/'data/demonstrations.json'
    write_json(path, {'identity': study['identity'], 'games': games, 'examples': examples})
    marker = {'identity': study['identity'], 'artifacts': {'demonstrations.json': file_digest(path)},
        'games': len(games), 'examples': len(examples), 'response_tokens': sum(len(r['response_ids']) for r in examples),
        'maximum_prompt_tokens': max(len(r['prompt_ids']) for r in examples),
        'seconds': time.perf_counter()-started, 'all_selected_walkthroughs_native_verified': True}
    write_json(marker_path, marker)
    return marker
