"""KL must stay anchored to a frozen SFT policy as current LoRA weights learn."""
import pytest
import torch

from empg.policy import LLMPolicy, PolicyConfig
from benchmarks.nonstationary.forked.state import object_digest


def policy():
    from types import SimpleNamespace
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(7)
    p = LLMPolicy.__new__(LLMPolicy)
    p.cfg = PolicyConfig(dtype='float32', backend='hf', micro_batch_size=2, score_batch_size=2,
                         head_backend='analytic', head_chunk_size=8, gradient_checkpointing=False)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, attention_dropout=0.))
    p.model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.,
        target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM')).eval()
    p.tokenizer = SimpleNamespace(pad_token_id=0)
    p.device, p.use_lora, p._plain_head = 'cpu', True, True
    p._reference_weights = None
    # A nonzero learned adapter, rather than PEFT's initial B=0 identity.
    with torch.no_grad():
        for name, value in p.model.named_parameters():
            if 'lora_B' in name:
                value.fill_(.2)
    return p


def tensors(p):
    return {n: v.detach().clone() for n, v in p.model.named_parameters() if v.requires_grad}


def test_reference_keeps_initial_sft_predictions_after_current_policy_changes():
    p = policy()
    prompts, responses = [[1, 2], [3, 4, 5]], [[6, 7], [8]]
    initial, _ = p.score(prompts, responses, with_entropy=False)
    p.freeze_reference()
    with pytest.raises(ValueError, match='exactly once'):
        p.freeze_reference()
    with torch.no_grad():
        for value in p.parameters():
            value.add_(.7)
    current_weights = object_digest(tensors(p))
    current, _ = p.score(prompts, responses, with_entropy=False)
    reference, _ = p.score(prompts, responses, with_entropy=False, reference=True)
    assert any(not torch.allclose(a, b) for a, b in zip(initial, current))
    for actual, expected in zip(reference, initial):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    assert object_digest(tensors(p)) == current_weights


def test_reference_scoring_restores_current_weights_when_forward_fails(monkeypatch):
    p = policy();p.freeze_reference()
    with torch.no_grad():
        for value in p.parameters():
            value.add_(.3)
    before = object_digest(tensors(p))
    def failed(*a, **kw):
        raise RuntimeError('reference forward failed')
    monkeypatch.setattr(p, 'forward_logprobs', failed)
    with pytest.raises(RuntimeError, match='reference forward'):
        p.score([[1, 2]], [[3]], reference=True, with_entropy=False)
    assert object_digest(tensors(p)) == before
