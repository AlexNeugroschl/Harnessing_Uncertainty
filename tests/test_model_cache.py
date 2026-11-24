"""Cache selection avoids network metadata while preserving first-download behavior."""
import json

import pytest

from empg.policy import PolicyConfig, model_source


@pytest.mark.parametrize("sharded", [False, True])
def test_complete_snapshot_is_shared_by_hf_and_vllm_without_network(tmp_path, monkeypatch, sharded):
    import huggingface_hub
    calls = []
    def cached_file(name, filename):
        calls.append((name, filename))
        return str(tmp_path / filename)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", cached_file)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    if sharded:
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "shard.safetensors"}}))
        (tmp_path / "shard.safetensors").write_bytes(b"weights")
    else:
        (tmp_path / "model.safetensors").write_bytes(b"weights")
    cfg = PolicyConfig(prefer_cached_model=True)
    assert model_source(cfg) == str(tmp_path)
    assert calls == [(cfg.model_name, "config.json")]


def test_incomplete_snapshot_and_missing_snapshot_keep_download_path(tmp_path, monkeypatch):
    import huggingface_hub
    cfg = PolicyConfig(prefer_cached_model=True)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *args: str(tmp_path / "config.json"))
    assert model_source(cfg) == cfg.model_name
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *args: None)
    assert model_source(cfg) == cfg.model_name
    assert model_source(PolicyConfig(model_name=str(tmp_path), prefer_cached_model=True)) == str(tmp_path)
