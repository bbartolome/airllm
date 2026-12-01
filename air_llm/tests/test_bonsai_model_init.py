import inspect
import shutil
import time
import warnings
from pathlib import Path

import huggingface_hub
import pytest

from airllm.bonsai_mlx.loader import BonsaiWeights
from airllm.bonsai_mlx.model import AirLLMBonsaiMlx
from airllm.bonsai_mlx.source import resolve_pack_dir

from .bonsai_fixtures import real_pack_dir


def test_init_on_tiny_pack(tiny_pack_dir):
    model = AirLLMBonsaiMlx(tiny_pack_dir)
    assert model.config.num_hidden_layers == 8
    assert len(model.weights.index.components) == 11
    assert model.tokenizer.eos_token_id == 248046
    assert model.model_local_path == Path(tiny_pack_dir)


def test_init_reads_no_tensor(tiny_pack_dir, monkeypatch):
    calls = []
    original = BonsaiWeights._read_tensor

    def counting(self, handle, full_key):
        calls.append(full_key)
        return original(self, handle, full_key)

    monkeypatch.setattr(BonsaiWeights, "_read_tensor", counting)
    AirLLMBonsaiMlx(tiny_pack_dir)
    assert calls == []


def _snapshot(directory):
    return sorted(
        (str(p.relative_to(directory)), p.stat().st_size, p.stat().st_mtime_ns)
        for p in directory.rglob("*") if p.is_file()
    )


def test_init_writes_nothing(tiny_pack_dir, tmp_path):
    pack = tmp_path / "pack"
    shutil.copytree(tiny_pack_dir, pack)
    before = _snapshot(pack)
    AirLLMBonsaiMlx(pack)
    assert _snapshot(pack) == before


def test_compression_raises(tiny_pack_dir):
    with pytest.raises(ValueError):
        AirLLMBonsaiMlx(tiny_pack_dir, compression="4bit")
    with pytest.raises(ValueError):
        AirLLMBonsaiMlx("no/such-dir", compression="4bit")


def test_delete_original_raises(tiny_pack_dir):
    with pytest.raises(ValueError):
        AirLLMBonsaiMlx(tiny_pack_dir, delete_original=True)
    with pytest.raises(ValueError):
        AirLLMBonsaiMlx("no/such-dir", delete_original=True)


def test_ignored_arguments_warn(tiny_pack_dir):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AirLLMBonsaiMlx(tiny_pack_dir, device="cuda:0", dtype="float16",
                        layer_shards_saving_path="/x", prefetching=True, test_nonlayered=True)
    user = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    for name in ("device", "dtype", "layer_shards_saving_path", "prefetching", "test_nonlayered"):
        matches = [m for m in user if m.startswith(f"AirLLMBonsaiMlx ignores {name}")]
        assert len(matches) == 1, (name, user)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        AirLLMBonsaiMlx(tiny_pack_dir)
    assert not [w for w in caught if str(w.message).startswith("AirLLMBonsaiMlx ignores")]


def test_missing_files(tmp_path, monkeypatch):
    only_config = tmp_path / "pack"
    only_config.mkdir()
    (only_config / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        resolve_pack_dir(only_config)
    empty = tmp_path / "hub_copy"
    empty.mkdir()
    calls = []

    def fake(repo_id, **kwargs):
        calls.append(repo_id)
        return str(empty)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    with pytest.raises(FileNotFoundError, match="config.json"):
        resolve_pack_dir("no/such-repo")
    assert calls == ["no/such-repo"]


def test_signature_matches_llama_class():
    llama = pytest.importorskip("airllm.airllm_llama_mlx").AirLLMLlamaMlx
    assert list(inspect.signature(AirLLMBonsaiMlx.__init__).parameters) == \
        list(inspect.signature(llama.__init__).parameters)


@pytest.mark.skipif(real_pack_dir() is None, reason="real Bonsai pack not present (set BONSAI_PACK_DIR)")
def test_init_on_real_pack():
    start = time.perf_counter()
    model = AirLLMBonsaiMlx(real_pack_dir())
    elapsed = time.perf_counter() - start
    assert elapsed < 30
    assert len(model.weights.index.components) == 67
    assert model.tokenizer.convert_tokens_to_ids("<|im_end|>") == 248046
