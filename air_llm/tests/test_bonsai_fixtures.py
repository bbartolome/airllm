import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .bonsai_fixtures import (
    EOS_IDS,
    TINY_BLOCK,
    TINY_TEXT_CONFIG,
    build_tiny_pack,
    dequantize_np,
    swap_lm_head_rows,
)

LM = "language_model."


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hashes(root: Path) -> dict:
    return {f.name: _sha256(f) for f in sorted(root.iterdir()) if f.is_file()}


def _expected_packed(prefix, n_out, n_in):
    return {
        prefix + ".weight": ("uint32", (n_out, n_in // 16)),
        prefix + ".scales": ("float16", (n_out, n_in // 128)),
        prefix + ".biases": ("float16", (n_out, n_in // 128)),
        prefix + ".signs": ("float32", (n_in,)),
    }


def _expected_keys_and_types(num_layers=8):
    """I1 for the tiny sizes, written out here and not imported from the fixture."""
    exp = {}
    exp.update(_expected_packed(LM + "model.embed_tokens", 248320, 512))
    for i in range(num_layers):
        L = LM + f"model.layers.{i}."
        if (i + 1) % 4 != 0:
            exp.update(_expected_packed(L + "linear_attn.in_proj_qkv", 1792, 512))
            exp.update(_expected_packed(L + "linear_attn.in_proj_z", 1536, 512))
            exp.update(_expected_packed(L + "linear_attn.out_proj", 512, 1536))
            exp[L + "linear_attn.in_proj_a.weight"] = ("float32", (6, 512))
            exp[L + "linear_attn.in_proj_b.weight"] = ("float32", (6, 512))
            exp[L + "linear_attn.conv1d.weight"] = ("float32", (1792, 4, 1))
            exp[L + "linear_attn.A_log"] = ("float32", (6,))
            exp[L + "linear_attn.dt_bias"] = ("float32", (6,))
            exp[L + "linear_attn.norm.weight"] = ("float32", (256,))
        else:
            exp.update(_expected_packed(L + "self_attn.q_proj", 1024, 512))
            exp.update(_expected_packed(L + "self_attn.k_proj", 256, 512))
            exp.update(_expected_packed(L + "self_attn.v_proj", 256, 512))
            exp.update(_expected_packed(L + "self_attn.o_proj", 512, 512))
            exp[L + "self_attn.q_norm.weight"] = ("float32", (128,))
            exp[L + "self_attn.k_norm.weight"] = ("float32", (128,))
        exp.update(_expected_packed(L + "mlp.gate_proj", 1024, 512))
        exp.update(_expected_packed(L + "mlp.up_proj", 1024, 512))
        exp.update(_expected_packed(L + "mlp.down_proj", 512, 1024))
        exp[L + "input_layernorm.weight"] = ("float32", (512,))
        exp[L + "post_attention_layernorm.weight"] = ("float32", (512,))
    exp.update(_expected_packed(LM + "lm_head", 248320, 512))
    exp[LM + "model.norm.weight"] = ("float32", (512,))
    return exp


def _decoys():
    return {
        "vision_tower.blocks.0.attn.qkv.weight": ("float16", (8, 8)),
        "vision_tower.pos_embed.weight": ("float16", (4, 8)),
    }


def test_key_set(tiny_pack_dir):
    with safe_open(str(tiny_pack_dir / "model.safetensors"), framework="numpy") as h:
        keys = set(h.keys())
    expected = set(_expected_keys_and_types(8)) | set(_decoys())
    assert len(_expected_keys_and_types(8)) == 265
    assert keys == expected


def test_dtypes_and_shapes(tiny_pack_dir):
    exp = {**_expected_keys_and_types(8), **_decoys()}
    wanted = [k for k in exp if (
        ".layers.0." in k or ".layers.3." in k or "embed_tokens" in k or "lm_head" in k
        or k == LM + "model.norm.weight")]
    assert len(wanted) > 0
    with safe_open(str(tiny_pack_dir / "model.safetensors"), framework="numpy") as h:
        for key in wanted:
            arr = h.get_tensor(key)
            dtype, shape = exp[key]
            assert arr.dtype == np.dtype(dtype), key
            assert arr.shape == shape, key
    with safe_open(str(tiny_pack_dir / "model.safetensors"), framework="numpy") as h:
        assert h.get_tensor(LM + "model.layers.0.linear_attn.in_proj_qkv.weight").shape == (1792, 32)
        assert h.get_tensor(LM + "model.layers.0.linear_attn.in_proj_qkv.scales").shape == (1792, 4)
        assert h.get_tensor(LM + "model.layers.0.linear_attn.in_proj_qkv.signs").shape == (512,)
        assert h.get_tensor(LM + "model.layers.0.linear_attn.conv1d.weight").shape == (1792, 4, 1)
        assert h.get_tensor(LM + "model.layers.3.self_attn.q_proj.weight").shape == (1024, 32)
        assert h.get_tensor(LM + "model.embed_tokens.weight").shape == (248320, 32)
        assert h.get_tensor(LM + "model.embed_tokens.weight").dtype == np.uint32


def test_config_json_shape(tiny_pack_dir):
    config = json.loads((tiny_pack_dir / "config.json").read_text())
    assert config["schema_version"] == 2
    assert config["model_type"] == "prism_hadamard_qwen35"
    assert config["base_model_type"] == "qwen3_5"
    assert config["tensor_namespace"] == "mlx-vlm-qwen3_5"
    assert config["gdn_activation_layout"] == "grouped"
    assert config["quantization"] == {"bits": 2, "group_size": 128, "mode": "affine"}
    assert config["components"] == {"text": True, "vision": True, "mtp": False}
    assert config["tie_word_embeddings"] is False

    text = dict(config["text_config"])
    assert text.pop("layer_types") == [
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
    ]
    assert text == TINY_TEXT_CONFIG

    modules = config["modules"]
    assert len(modules) == 52
    assert all(m["block"] == TINY_BLOCK and m["dtype"] == "float16" for m in modules)
    embedding = [m for m in modules if m["embedding"]]
    assert [m["path"] for m in embedding] == ["model.embed_tokens"]

    # signs values live in model.safetensors, not in config.json (plan OP-c)
    with safe_open(str(tiny_pack_dir / "model.safetensors"), framework="numpy") as h:
        signs = [h.get_tensor(k) for k in h.keys() if k.endswith(".signs")]
    assert len(signs) == 52
    for s in signs:
        assert set(np.unique(s).tolist()) <= {-1.0, 1.0}

    generation = json.loads((tiny_pack_dir / "generation_config.json").read_text())
    assert generation == {
        "bos_token_id": 248044, "do_sample": True, "eos_token_id": [248046, 248044],
        "pad_token_id": 248044, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
    }


def test_deterministic(tmp_path):
    a = build_tiny_pack(tmp_path / "a", seed=0)
    b = build_tiny_pack(tmp_path / "b", seed=0)
    c = build_tiny_pack(tmp_path / "c", seed=1)
    assert _sha256(a / "model.safetensors") == _sha256(b / "model.safetensors")
    assert _sha256(a / "model.safetensors") != _sha256(c / "model.safetensors")


def test_swap_lm_head_rows(tiny_pack_dir, tmp_path):
    a, b = 5, 248046
    before = _tree_hashes(tiny_pack_dir)
    dst = swap_lm_head_rows(tiny_pack_dir, tmp_path / "swapped", a, b)

    with safe_open(str(tiny_pack_dir / "model.safetensors"), framework="numpy") as h:
        src = {k: h.get_tensor(k) for k in h.keys()}
        meta_src = h.metadata()
    with safe_open(str(dst / "model.safetensors"), framework="numpy") as h:
        out = {k: h.get_tensor(k) for k in h.keys()}
        meta_dst = h.metadata()
    assert meta_src == meta_dst == {"format": "mlx"}
    assert out.keys() == src.keys()

    swapped = {f"{LM}lm_head.{s}" for s in ("weight", "scales", "biases")}
    for key in src:
        if key in swapped:
            assert out[key].dtype == src[key].dtype
            assert np.array_equal(out[key][a], src[key][b]), key
            assert np.array_equal(out[key][b], src[key][a]), key
            mask = np.ones(src[key].shape[0], dtype=bool)
            mask[[a, b]] = False
            assert np.array_equal(out[key][mask], src[key][mask]), key
        else:
            assert out[key].dtype == src[key].dtype, key
            assert np.array_equal(out[key], src[key]), key

    for name in before:
        if name != "model.safetensors":
            assert _sha256(dst / name) == before[name], name
    assert _tree_hashes(tiny_pack_dir) == before


def test_dequantize_np():
    weight = np.array([[sum((i % 4) << (2 * i) for i in range(16))] * 8], dtype=np.uint32)
    assert weight.shape == (1, 8)
    scales = np.array([[0.5]], dtype=np.float16)
    biases = np.array([[-1.0]], dtype=np.float16)
    out = dequantize_np(weight, scales, biases)
    assert out.shape == (1, 128)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[0], np.array([-1.0, -0.5, 0.0, 0.5] * 32, dtype=np.float32))


def test_tokenizer_loads(tiny_pack_dir):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tiny_pack_dir))
    assert tok.eos_token_id == 248046
    assert tok.decode([1, 77777, 2]) == "a b"
    ids = tok.apply_chat_template(
        [{"role": "user", "content": "a b c"}],
        add_generation_prompt=True, return_tensors="np", return_dict=False,
    )
    assert np.asarray(ids).tolist() == [[1, 2, 3]]
    assert EOS_IDS == (248046, 248044)


def test_size_and_time(tmp_path):
    start = time.perf_counter()
    d = build_tiny_pack(tmp_path / "size")
    elapsed = time.perf_counter() - start
    total = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    assert elapsed < 30, elapsed
    assert total < 120 * 10**6, total


def test_fixtures_do_not_import_mlx():
    path = Path(__file__).resolve().parent / "bonsai_fixtures.py"
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('bonsai_fixtures', {str(path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "print(any(k == 'mlx' or k.startswith('mlx.') for k in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"
