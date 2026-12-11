"""LLM policy: a causal LM + LoRA with batched generation and scoring.

Token entropy is computed in a no-grad forward pass *after* generation, rather
than from logits stored during generate(): keeping a 151k-vocab logit tensor
for every generated token would not fit in 8GB. The parameters are unchanged
between rollout and scoring, so the result is the same distribution.

Generation happens inside a ``generation()`` session (one per rollout), which
sets up the fast path and undoes it afterwards:
  - ``backend: hf``: LoRA is merged into the base weights while decoding, so each
    layer does one matmul per token instead of three. The frozen base weights are
    restored bit-exactly afterwards (a bf16 unmerge alone would leave rounding
    drift, and that would move the KL reference).
  - ``backend: vllm``: the HF model goes to CPU and a vLLM engine (continuous
    batching, prefix caching) samples with the current adapter, then sleeps and
    frees the GPU for the update. Scoring, entropy and training always use the
    HF model, so the PPO ratio and EMPG's H_t come from the model being trained.
"""

from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import shutil
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from empg.scoring import chunked_scores, analytic_scores


@dataclass
class PolicyConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    prefer_cached_model: bool = False  # use a complete local snapshot to avoid Hub metadata/save-adapter stalls
    dtype: str = "bfloat16"
    lora_r: int = 16             # 0 disables LoRA (full fine-tuning)
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: list[str] = field(default_factory=lambda: ["all-linear"])
    gradient_checkpointing: bool = True
    checkpoint_min_tokens: int = 0  # 0 always checkpoints; otherwise only above this padded-token count
    amp: bool = False           # CUDA bf16 autocast; retains FP32 LoRA master parameters
    max_new_tokens: int = 256
    max_prompt_tokens: int = 0  # 0 preserves legacy; paper framework errors above 2048
    temperature: float = 1.0
    top_p: float = 1.0
    gen_batch_size: int = 32     # prompts per generate() call
    micro_batch_size: int = 4    # sequences per forward pass when scoring / training
    score_batch_size: int = 0    # no-grad scoring rows; 0 reuses micro_batch_size
    micro_batch_tokens: int = 0  # ceiling on padded prompt+response tokens; 0 disables
    cuda_memory_fraction: float = 0.0  # HF allocator ceiling; 0 leaves the process setting unchanged
    head_chunk_size: int = 128   # response tokens per exact vocabulary projection
    head_backend: str = "checkpoint"  # checkpoint (reference) | analytic (exact custom backward)
    head_checkpointing: bool = True
    deduplicate_responses: bool = False  # exact shared scoring / weighted PPO rows; native research preset
    deduplicate_advantage_sign: bool = False  # measured opt-in: PPO is linear within each advantage sign
    independent_sampling_seeds: bool = False  # independent reproducible requests inside explicit sampling streams
    stable_sampling: bool = False  # episode identity/turn seeds, independent of active-batch compaction
    vllm_batch_invariant: bool = False  # deterministic inference kernels; qualified by the forked study
    chunked_head: bool = True   # false: dense reference path for equivalence/profiling
    backend: str = "hf"          # generation engine: hf | vllm (scoring/training are always HF)
    merge_lora: bool = True      # hf: merge LoRA into the weights while generating
    vllm_gpu_memory_utilization: float = 0.8  # share of VRAM vLLM may take (HF model is on CPU then)
    vllm_max_model_len: int = 8192
    vllm_max_num_seqs: int = 256  # legacy engine limit; use 32 for the local fast preset
    # Eager mode preserves the old memory profile. The fast preset bounds graph
    # capture to the actual batch size; generation, not env stepping, dominates.
    vllm_enforce_eager: bool = True


def model_source(cfg):
    """Prefer a complete cached snapshot, with normal downloads on cache misses.

    Using its directory also keeps PEFT adapter saving and vLLM initialization
    local. A partial snapshot must not prevent a first-time model download.
    """
    if not cfg.prefer_cached_model or Path(cfg.model_name).is_dir():
        return cfg.model_name
    from huggingface_hub import try_to_load_from_cache
    # snapshot_download(local_files_only=True) can reject usable weights because
    # documentation is uncached. Resolve one cached file, then check the actual
    # inference requirements ourselves, without probing the network.
    cached_config = try_to_load_from_cache(cfg.model_name, "config.json")
    if not isinstance(cached_config, str):
        return cfg.model_name
    directory = Path(cached_config).parent
    required = ["config.json", "tokenizer_config.json", "tokenizer.json"]
    if not all((directory / name).is_file() for name in required):
        return cfg.model_name
    for prefix, suffix in (("model", "safetensors"), ("pytorch_model", "bin")):
        if (directory / f"{prefix}.{suffix}").is_file():
            return str(directory)
        index = directory / f"{prefix}.{suffix}.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if shards and all((directory / name).is_file() for name in shards):
                return str(directory)
    return cfg.model_name


class LLMPolicy:
    def __init__(self, cfg: PolicyConfig, device: str | None = None, seed: int = 0):
        if cfg.backend not in ("hf", "vllm"):
            raise ValueError(f"unknown policy.backend {cfg.backend!r}")
        if min(cfg.gen_batch_size, cfg.micro_batch_size, cfg.max_new_tokens) < 1 or cfg.max_prompt_tokens < 0:
            raise ValueError("policy batch sizes/response limit must be positive; prompt limit nonnegative")
        if cfg.score_batch_size < 0 or cfg.micro_batch_tokens < 0 or cfg.head_chunk_size < 1:
            raise ValueError("score_batch_size/micro_batch_tokens must be nonnegative and head_chunk_size positive")
        if cfg.head_backend not in ("checkpoint", "analytic"):
            raise ValueError("head_backend must be checkpoint or analytic")
        if cfg.checkpoint_min_tokens < 0 or (cfg.checkpoint_min_tokens and not cfg.gradient_checkpointing):
            raise ValueError("checkpoint_min_tokens requires gradient_checkpointing and must be nonnegative")
        if not 0 <= cfg.cuda_memory_fraction <= 1:
            raise ValueError("cuda_memory_fraction must be between 0 and 1")
        if cfg.backend == "vllm" and importlib.util.find_spec("vllm") is None:
            raise RuntimeError("vLLM is not installed in this interpreter. Use ~/venvs/empg-vllm "
                               "or override policy.backend=hf; see README.")
        self.cfg = cfg
        self._model_source = model_source(cfg)
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if cfg.cuda_memory_fraction and torch.device(self.device).type == "cuda":
            index = torch.device(self.device).index
            torch.cuda.set_per_process_memory_fraction(float(cfg.cuda_memory_fraction),
                                                       torch.cuda.current_device() if index is None else index)
        self.tokenizer = AutoTokenizer.from_pretrained(self._model_source)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = getattr(torch, cfg.dtype) if self.device != "cpu" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(self._model_source, dtype=dtype)
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        self.use_lora = cfg.lora_r > 0
        if self.use_lora:
            from peft import LoraConfig, get_peft_model
            targets = cfg.lora_targets
            model = get_peft_model(model, LoraConfig(
                r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                target_modules=targets[0] if targets == ["all-linear"] else targets,
                task_type="CAUSAL_LM",
            ))
        self.model = model.to(self.device)
        # Models with architecture-specific output transforms (e.g. logit
        # soft-capping) must keep their causal-LM forward path.
        self._plain_head = model.config.model_type in ("qwen2", "qwen3", "llama", "mistral")
        if cfg.chunked_head and not self._plain_head:
            warnings.warn(f"chunked head unsupported for {model.config.model_type}; using dense scores")
        self.model.eval()
        self._in_generation = False
        self._base_snapshot = None   # hf merge: CPU copy of the frozen weights LoRA wraps
        self._llm = None             # vllm engine, created on first use
        self._lora_request = None
        self._lora_id = 0
        self._adapter_dir = None
        self._adapter_tmp = None
        self._engine_asleep = False
        self._closed = False
        self._sampling_seed = None
        self._sampling_calls = 0
        self._request_context = None
        self._reference_weights = None  # optional frozen initial LoRA policy, held on CPU

    # ------------------------------------------------------------------ io
    def encode_prompt(self, prompt: str | list[dict]) -> list[int]:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if self.cfg.max_prompt_tokens and len(ids) > self.cfg.max_prompt_tokens:
            raise ValueError(f"Prompt has {len(ids)} tokens, exceeding policy.max_prompt_tokens="
                             f"{self.cfg.max_prompt_tokens}. No prompt was silently truncated.")
        return ids

    @contextmanager
    def sampling(self, seed: int):
        """Reproducible evaluation, including when the engine was used to train."""
        previous = self._sampling_seed, self._sampling_calls
        self._sampling_seed, self._sampling_calls = seed, 0
        devices = [torch.device(self.device)] if torch.device(self.device).type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                yield
        finally:
            self._sampling_seed, self._sampling_calls = previous

    @contextmanager
    def request_context(self, identities, turn):
        """Stable episode identities survive completion of other episodes."""
        previous = getattr(self, '_request_context', None)
        self._request_context = (tuple(identities), turn)
        try:
            yield
        finally:
            self._request_context = previous

    def request_seeds(self, count):
        if self._sampling_seed is None or self._request_context is None:
            raise ValueError("stable sampling requires an explicit sampling stream and episode identities")
        identities, turn = self._request_context
        if len(identities) != count or turn < 1:
            raise ValueError("sampling identities must match the active requests and use a positive turn")
        return [int.from_bytes(hashlib.blake2b(json.dumps(
            [self._sampling_seed, identity, turn], separators=(",", ":")).encode(), digest_size=8).digest(),
            "little") & ((1 << 63) - 1) for identity in identities]

    def close(self):
        """Release the inference worker and our temporary adapter directory once."""
        if self._closed:
            return
        if self._in_generation:
            raise RuntimeError("cannot close a policy during generation")
        self._closed = True
        engine, self._llm = self._llm, None
        try:
            if engine is not None:
                # The allocator must own mapped storage when its worker tears down.
                # Make room before waking it; never hold the HF model on GPU too.
                self.model.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    if self._engine_asleep:
                        engine.wake_up()
                finally:
                    core = getattr(getattr(engine, "llm_engine", None), "engine_core", None)
                    if core is not None:
                        core.shutdown(timeout=10)
                    elif hasattr(engine, "shutdown"):
                        engine.shutdown()
        finally:
            if self._adapter_tmp is not None:
                self._adapter_tmp.cleanup()
                self._adapter_tmp = None
            self._adapter_dir = None

    def parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save(self, path: str):
        # This policy never resizes the vocabulary or trains base embeddings.
        # PEFT's "auto" mode otherwise checks the Hub config on every adapter
        # save (including every vLLM rollout), despite the base being frozen.
        kwargs = {"save_embedding_layers": False} if self.use_lora else {}
        self.model.save_pretrained(path, **kwargs)

    def load_adapter(self, path: str):
        from peft import set_peft_model_state_dict
        from peft.utils import load_peft_weights
        set_peft_model_state_dict(self.model, load_peft_weights(path, device=self.device))

    def freeze_reference(self):
        """Anchor KL to the current LoRA policy without a second full GPU model."""
        if not self.use_lora or getattr(self, '_reference_weights', None) is not None:
            raise ValueError('Freeze the initial LoRA reference exactly once, before training')
        self._reference_weights = {n: p.detach().cpu().clone()
            for n, p in self.model.named_parameters() if p.requires_grad}

    @contextmanager
    def _reference_context(self):
        reference = getattr(self, '_reference_weights', None)
        if reference is None:
            with self.model.disable_adapter():
                yield
            return
        parameters = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        if parameters.keys() != reference.keys():
            raise ValueError('Trainable parameter set changed after reference initialization')
        current = {n: p.detach().cpu().clone() for n, p in parameters.items()}
        try:
            with torch.no_grad():
                for name, p in parameters.items():
                    p.copy_(reference[name])
            yield
        finally:
            with torch.no_grad():
                for name, p in parameters.items():
                    p.copy_(current[name])

    # ------------------------------------------------------------ generate
    @contextmanager
    def generation(self):
        """Wraps one rollout's generate() calls. Nested sessions are no-ops."""
        if self._closed:
            raise RuntimeError("policy is closed")
        if self._in_generation:
            yield
            return
        enter, leave = ((self._vllm_wake, self._vllm_sleep) if self.cfg.backend == "vllm"
                        else (self._merge_lora, self._unmerge_lora))
        enter()
        self._in_generation = True
        try:
            yield
        finally:
            self._in_generation = False
            leave()

    def truncated(self, response_ids: list[int]) -> bool:
        """True if the response hit max_new_tokens before emitting EOS."""
        return (len(response_ids) >= self.cfg.max_new_tokens
                and response_ids[-1] != self.tokenizer.eos_token_id)

    @torch.no_grad()
    def generate(self, prompts: list[str], greedy: bool = False):
        """Returns (prompt_ids, response_ids, texts), one per prompt (ids as lists)."""
        if not self._in_generation:
            with self.generation():
                return self.generate(prompts, greedy)
        if self.cfg.backend == "vllm":
            return self._vllm_generate(prompts, greedy)
        self.model.eval()
        seeds = self.request_seeds(len(prompts)) if self.cfg.stable_sampling else None
        all_p, all_r, all_t = [], [], []
        pad, eos = self.tokenizer.pad_token_id, self.tokenizer.eos_token_id
        batch_size = 1 if seeds is not None else self.cfg.gen_batch_size
        for s in range(0, len(prompts), batch_size):
            if seeds is not None:
                torch.manual_seed(seeds[s])
            p_ids = [self.encode_prompt(p) for p in prompts[s:s + batch_size]]
            batch = self._left_pad(p_ids, pad)
            out = self.model.generate(
                **batch, max_new_tokens=self.cfg.max_new_tokens,
                do_sample=not greedy, temperature=self.cfg.temperature if not greedy else None,
                top_p=self.cfg.top_p if not greedy else None, top_k=0 if not greedy else None,
                # Qwen's generation_config sets repetition_penalty 1.1; left in, rollouts
                # would sample from a distribution other than the policy being scored.
                repetition_penalty=1.0, pad_token_id=pad,
            )
            gen = out[:, batch["input_ids"].shape[1]:].tolist()
            for p, r in zip(p_ids, gen):
                r = self._trim(r, eos, pad)
                all_p.append(p)
                all_r.append(r)
                all_t.append(self.tokenizer.decode(r, skip_special_tokens=True))
        return all_p, all_r, all_t

    # hf backend: merged-LoRA decoding
    def _lora_base_weights(self) -> dict:
        return {n: p for n, p in self.model.named_parameters() if n.endswith("base_layer.weight")}

    @torch.no_grad()
    def _merge_lora(self):
        if not (self.use_lora and self.cfg.merge_lora):
            return
        if self._base_snapshot is None:  # frozen, so one snapshot serves the whole run
            pin = torch.cuda.is_available()
            self._base_snapshot = {
                n: p.detach().cpu().pin_memory() if pin else p.detach().cpu().clone()
                for n, p in self._lora_base_weights().items()}
        self.model.merge_adapter()

    @torch.no_grad()
    def _unmerge_lora(self):
        if not (self.use_lora and self.cfg.merge_lora):
            return
        self.model.unmerge_adapter()  # resets PEFT's merged state; the copy below fixes rounding
        for n, p in self._lora_base_weights().items():
            p.copy_(self._base_snapshot[n], non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # vllm backend
    def _vllm_wake(self):
        self.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if self._llm is None:
            self._llm = self._make_llm()
        else:
            self._llm.wake_up()
        self._engine_asleep = False
        if self.use_lora:
            # A fresh id every session: the adapter may have changed since the last
            # one, and a woken engine must not reuse LoRA slots it had before sleeping.
            from vllm.lora.request import LoRARequest
            if self._adapter_tmp is None:
                self._adapter_tmp = tempfile.TemporaryDirectory(prefix="empg_adapter_")
                self._adapter_dir = self._adapter_tmp.name
            if self._lora_request is not None:
                self._llm.llm_engine.remove_lora(self._lora_id)
            self.save(self._adapter_dir)
            self._lora_id += 1
            self._lora_request = LoRARequest(f"policy_{self._lora_id}", self._lora_id,
                                             self._adapter_dir)

    def _vllm_sleep(self):
        self._llm.sleep(level=1)  # weights to CPU, KV cache freed
        self._engine_asleep = True
        self.model.to(self.device)

    def _make_llm(self):
        _vllm_env()
        if self.cfg.vllm_batch_invariant:
            if os.environ.get("VLLM_BATCH_INVARIANT", "1") != "1":
                raise ValueError("vllm_batch_invariant conflicts with VLLM_BATCH_INVARIANT")
            os.environ["VLLM_BATCH_INVARIANT"] = "1"
        from vllm import LLM
        c = self.cfg
        lora = {}
        if self.use_lora:
            rank = 8
            while rank < c.lora_r:
                rank *= 2
            lora = dict(enable_lora=True, max_lora_rank=rank, max_loras=1)
        return LLM(model=self._model_source, dtype=c.dtype, seed=self.seed,
                   gpu_memory_utilization=c.vllm_gpu_memory_utilization,
                   max_model_len=c.vllm_max_model_len, max_num_seqs=c.vllm_max_num_seqs,
                   enforce_eager=c.vllm_enforce_eager,
                   enable_prefix_caching=True, enable_sleep_mode=True, **lora)

    def _vllm_generate(self, prompts: list[str], greedy: bool):
        from vllm import SamplingParams
        c = self.cfg
        sampling = {}
        if self._sampling_seed is not None:
            sampling["seed"] = self._sampling_seed + self._sampling_calls
            self._sampling_calls += 1
        params = SamplingParams(max_tokens=c.max_new_tokens, **sampling,
                                temperature=0.0 if greedy else c.temperature,
                                top_p=1.0 if greedy else c.top_p)
        if c.stable_sampling:
            params = [SamplingParams(max_tokens=c.max_new_tokens, seed=seed,
                temperature=0.0 if greedy else c.temperature, top_p=1.0 if greedy else c.top_p)
                for seed in self.request_seeds(len(prompts))]
        elif self._sampling_seed is not None and c.independent_sampling_seeds:
            # One fixed SamplingParams.seed reused for every request correlates
            # sibling trajectories. Separate request streams preserve the same
            # categorical policy while allowing independent evaluation trials.
            call = self._sampling_calls - 1
            params = [SamplingParams(max_tokens=c.max_new_tokens,
                seed=int.from_bytes(hashlib.blake2b(f"{self._sampling_seed}:{call}:{i}".encode(), digest_size=8).digest(), "little") & ((1 << 63) - 1),
                temperature=0.0 if greedy else c.temperature, top_p=1.0 if greedy else c.top_p)
                for i in range(len(prompts))]
        p_ids = [self.encode_prompt(p) for p in prompts]
        outs = self._llm.generate([{"prompt_token_ids": p} for p in p_ids], params,
                                  lora_request=self._lora_request, use_tqdm=False)
        pad, eos = self.tokenizer.pad_token_id, self.tokenizer.eos_token_id
        all_r, all_t = [], []
        for o in outs:
            out = o.outputs[0]
            ids = list(out.token_ids)
            if out.finish_reason == "stop" and (not ids or ids[-1] not in (eos, pad)):
                ids.append(eos)  # keep the EOS, as the HF path does, so the model learns to stop
            r = self._trim(ids, eos, pad)
            all_r.append(r)
            all_t.append(self.tokenizer.decode(r, skip_special_tokens=True))
        return p_ids, all_r, all_t

    @staticmethod
    def _trim(ids: list[int], eos: int, pad: int) -> list[int]:
        """Cut after the first EOS (kept, so the model learns to stop)."""
        for i, t in enumerate(ids):
            if t == eos:
                return ids[: i + 1]
        while ids and ids[-1] == pad:
            ids = ids[:-1]
        return ids or [eos]

    def _left_pad(self, seqs: list[list[int]], pad: int) -> dict:
        n = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, n - len(s):] = torch.tensor(s)
            mask[i, n - len(s):] = 1
        return {"input_ids": ids.to(self.device), "attention_mask": mask.to(self.device)}

    # --------------------------------------------------------------- score
    def forward_logprobs(self, prompt_ids, response_ids, with_entropy=False):
        """Per-token logprob (and entropy) of each response under the current model.

        Returns padded tensors [B, R] plus a response mask. Gradients flow unless
        the caller wraps this in no_grad.
        """
        if torch.is_grad_enabled() and self.model.training and self.cfg.checkpoint_min_tokens:
            tokens = len(prompt_ids) * max(len(p) + len(r) for p, r in zip(prompt_ids, response_ids))
            enabled_checkpoint = tokens >= self.cfg.checkpoint_min_tokens
            # HF initialized the checkpoint functions/input hooks at model load.
            # Toggle only the flags; re-registering hooks on every microbatch
            # would accumulate them. There is no outstanding previous backward.
            if not hasattr(self, "_checkpoint_modules"):
                self._checkpoint_modules = [m for m in self.model.modules()
                                            if isinstance(getattr(m, "gradient_checkpointing", None), bool)]
            for module in self._checkpoint_modules:
                module.gradient_checkpointing = enabled_checkpoint
        enabled = self.cfg.amp and torch.device(self.device).type == "cuda"
        if enabled and self.cfg.dtype != "bfloat16":
            raise ValueError("policy.amp currently requires policy.dtype=bfloat16")
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if enabled else _null()
        with ctx:
            return self._forward_logprobs(prompt_ids, response_ids, with_entropy)

    def _forward_logprobs(self, prompt_ids, response_ids, with_entropy=False):
        seqs = [p + r for p, r in zip(prompt_ids, response_ids)]
        pad = self.tokenizer.pad_token_id
        batch = self._left_pad(seqs, pad)
        n = batch["input_ids"].shape[1]
        R = max(len(r) for r in response_ids)
        # Logits at position j predict token j+1. Responses are right-aligned, so
        # only the last R+1 positions matter; the final one predicts past the end.
        # Explicit positions: with left padding, a plain forward would count pads as
        # positions, so scores would depend on batch padding and not match generate().
        pos = (batch["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        targets = batch["input_ids"][:, n - R:]
        mask = torch.zeros_like(targets, dtype=torch.bool)
        for i, r in enumerate(response_ids):
            mask[i, R - len(r):] = True
        if self.cfg.chunked_head and self._plain_head:
            causal = self.model.get_base_model() if self.use_lora else self.model
            # LoRA remains active inside the transformer. Project only actual
            # response positions, excluding prompts and response padding.
            hidden = causal.base_model(**batch, position_ids=pos, use_cache=False).last_hidden_state
            selected = hidden[:, n - R - 1:n - 1][mask]
            scorer = analytic_scores if self.cfg.head_backend == "analytic" else chunked_scores
            kwargs = {} if self.cfg.head_backend == "analytic" else {
                "checkpoint_head": self.cfg.head_checkpointing}
            lp, entropy = scorer(selected, causal.get_output_embeddings(), targets[mask],
                                 self.cfg.head_chunk_size, with_entropy, **kwargs)
            logp = lp.new_zeros(mask.shape).masked_scatter(mask, lp)
            ent = (entropy.new_zeros(mask.shape).masked_scatter(mask, entropy)
                   if with_entropy else None)
            return logp, ent, mask
        logits = self.model(**batch, position_ids=pos, use_cache=False,
                            logits_to_keep=R + 1).logits[:, :-1].float()
        logp_all = F.log_softmax(logits, dim=-1)
        logp = logp_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ent = -(logp_all.exp() * logp_all).sum(-1) if with_entropy else None
        return logp, ent, mask

    @torch.no_grad()
    def score(self, prompt_ids, response_ids, with_entropy=True, reference=False):
        """No-grad chunked scoring. Returns lists of 1-D CPU tensors (one per sample)."""
        if len(prompt_ids) != len(response_ids):
            raise ValueError("scoring requires matching prompt/response counts")
        self.model.eval()
        logps, ents = [None] * len(prompt_ids), [None] * len(prompt_ids) if with_entropy else []
        mb = self.cfg.score_batch_size or self.cfg.micro_batch_size
        lengths = [len(p) + len(r) for p, r in zip(prompt_ids, response_ids)]
        representatives, inverse, seen = [], [], {}
        for i, (prompt, response) in enumerate(zip(prompt_ids, response_ids)):
            key = (tuple(prompt), tuple(response)) if self.cfg.deduplicate_responses else i
            if key not in seen:
                seen[key] = i
                representatives.append(i)
            inverse.append(seen[key])
        order = sorted(representatives, key=lambda i: lengths[i])
        ctx = self._reference_context() if (reference and self.use_lora) else _null()
        with ctx:
            for idx in token_microbatches(order, lengths, mb, self.cfg.micro_batch_tokens):
                lp, ent, mask = self.forward_logprobs(
                    [prompt_ids[i] for i in idx], [response_ids[i] for i in idx], with_entropy)
                # One transfer per microbatch instead of synchronizing CUDA for
                # each response and each entropy vector separately.
                lp, mask = lp.cpu(), mask.cpu()
                if with_entropy:
                    ent = ent.cpu()
                for i in range(lp.shape[0]):
                    logps[idx[i]] = lp[i][mask[i]]
                    if with_entropy:
                        ents[idx[i]] = ent[i][mask[i]]
        # Return independent CPU tensors, preserving the existing score API.
        return ([logps[i].clone() for i in inverse],
                [ents[i].clone() for i in inverse] if with_entropy else [])


def token_microbatches(order, lengths, max_sequences, max_tokens=0):
    """Preserve row order while bounding padded activation work for long contexts."""
    if max_sequences < 1 or max_tokens < 0:
        raise ValueError("positive max_sequences and nonnegative max_tokens required")
    batch, longest = [], 0
    for index in order:
        length = lengths[index]
        if max_tokens and length > max_tokens:
            raise ValueError(f"sequence length {length} exceeds micro_batch_tokens={max_tokens}")
        if batch and (len(batch) >= max_sequences or
                      (max_tokens and max(longest, length) * (len(batch) + 1) > max_tokens)):
            yield batch
            batch, longest = [], 0
        batch.append(index)
        longest = max(longest, length)
    if batch:
        yield batch


def _vllm_env():
    """Environment fixes for vLLM from pip (no system CUDA toolkit), set before the
    engine process is spawned so it inherits them."""
    # FlashInfer JIT-compiles its sampler and needs full CUDA headers. PyTorch's
    # sampler draws from the same distribution (top_p = 1, no top-k).
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    # torch.compile calls `nvcc`. The pip CUDA wheels ship one that is not on PATH.
    if shutil.which("nvcc") is None:
        spec = importlib.util.find_spec("nvidia")
        for root in (spec.submodule_search_locations if spec else []):
            hits = sorted(Path(root).glob("*/bin/nvcc"))
            if hits:
                os.environ["PATH"] = f"{hits[-1].parent}{os.pathsep}{os.environ.get('PATH', '')}"
                break


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False
