"""Parity of AirLLMBonsaiMlx with the mlx-vlm reference on the tiny pack (BMX-19), on the default device.

The reference is built by hand from mlx-vlm's LanguageModel with the packed modules swapped in, the
same way as mlx-vlm's prism model does. Only this file imports mlx_vlm. On Linux the default device
is the CPU and Metal is absent, so both sides take the chunked gated-delta path.
"""

import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

mlx_vlm = pytest.importorskip("mlx_vlm")  # must stay the first statement that can skip (D2)

from mlx.utils import tree_unflatten  # noqa: E402

from mlx_vlm.models.qwen3_5.config import TextConfig  # noqa: E402
from mlx_vlm.models.qwen3_5.language import LanguageModel  # noqa: E402
from mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35 import (  # noqa: E402
    HadamardQuantizedEmbedding as RefEmbedding,
    HadamardQuantizedLinear as RefLinear,
)

from airllm.bonsai_mlx.hadamard import HadamardQuantizedEmbedding  # noqa: E402
from airllm.bonsai_mlx.model import AirLLMBonsaiMlx  # noqa: E402

PROMPT = [1, 2, 3, 4, 5]
EMBED_IDS = [1, 2, 248046]
STEPS = 8
VOCAB = 248320
TOL = 1e-3
EMBED_TOL = 1e-4


def rel(a, ref):
    a64 = np.asarray(a, dtype=np.float64)
    r64 = np.asarray(ref, dtype=np.float64)
    return float(np.max(np.abs(a64 - r64)) / np.max(np.abs(r64)))


def _copy(x):
    mx.eval(x)
    return np.array(x, copy=True)


@pytest.fixture(scope="module")
def reference(tiny_pack_dir):
    raw = json.loads((tiny_pack_dir / "config.json").read_text())  # fresh read (D5)
    text = {k: v for k, v in raw["text_config"].items() if k != "layer_types"}
    cfg = TextConfig(**text)
    ns = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2), image_token_id=248056,
                         video_token_id=248057, image_token_index=248056, video_token_index=248057,
                         vision_start_token_id=248053, vision_end_token_id=248054, text_config=cfg)
    lm = LanguageModel(cfg, ns)
    mods = dict(lm.named_modules())
    reps = []
    for rec in raw["modules"]:
        rows, width = mods[rec["path"]].weight.shape
        cls = RefEmbedding if rec["embedding"] else RefLinear
        reps.append((rec["path"], cls(width, rows, rec["block"])))
    lm.update_modules(tree_unflatten(reps))
    w = mx.load(str(tiny_pack_dir / "model.safetensors"))  # stored dtypes (V7)
    lm.load_weights([(k[len("language_model."):], v) for k, v in w.items()
                     if k.startswith("language_model.")], strict=True)

    cache = lm.make_cache()
    prefill = lm(mx.array([PROMPT]), cache=cache).logits[:, -1, :]
    mx.eval(prefill)
    prefill_np = _copy(prefill.astype(mx.float32))
    layers = []
    for i in range(len(lm.layers)):
        if lm.layers[i].is_linear:
            layers.append(("linear", _copy(cache[i][0]), _copy(cache[i][1])))
        else:
            keys, values = cache[i].state
            layers.append(("attn", _copy(keys), _copy(values)))

    ids = [int(mx.argmax(prefill, axis=-1).item())]
    for _ in range(STEPS - 1):
        logits = lm(mx.array([[ids[-1]]]), cache=cache).logits[:, -1, :]
        ids.append(int(mx.argmax(logits, axis=-1).item()))

    embed = _copy(lm.model.embed_tokens(mx.array(EMBED_IDS)))
    return {"prefill": prefill_np, "ids": ids, "layers": layers, "embed": embed}


@pytest.fixture(scope="module")
def ours(tiny_pack_dir):
    m = AirLLMBonsaiMlx(tiny_pack_dir)
    cache = m.make_cache()
    prefill = m.forward(mx.array([PROMPT]), cache)
    mx.eval(prefill)
    prefill_np = _copy(prefill.astype(mx.float32))
    layers = []
    for i in range(m.config.num_hidden_layers):
        a, b = cache.layers[i]
        kind = "linear" if m.config.is_linear_layer(i) else "attn"
        layers.append((kind, _copy(a), _copy(b)))

    ids = [int(mx.argmax(prefill, axis=-1).item())]
    for _ in range(STEPS - 1):
        logits = m.forward(mx.array([[ids[-1]]]), cache)
        ids.append(int(mx.argmax(logits, axis=-1).item()))

    emb = HadamardQuantizedEmbedding(m.config.hidden_size, m.config.vocab_size,
                                     m.config.packed_blocks["model.embed_tokens"])
    emb.load_weights(list(m.weights.load("embed").items()), strict=True)
    embed = _copy(emb(mx.array(EMBED_IDS)))
    return {"prefill": prefill_np, "ids": ids, "layers": layers, "embed": embed}


def test_prefill_logits_match(reference, ours):
    assert ours["prefill"].shape == (1, VOCAB), f"ours shape {ours['prefill'].shape}"
    assert reference["prefill"].shape == (1, VOCAB), f"ref shape {reference['prefill'].shape}"
    assert int(np.argmax(ours["prefill"])) == int(np.argmax(reference["prefill"])), "prefill argmax differs"
    d = rel(ours["prefill"], reference["prefill"])
    assert d <= TOL, f"prefill logits relative difference {d:.3e} > {TOL}"


def test_eight_greedy_tokens_match(reference, ours):
    assert len(reference["ids"]) == STEPS and len(ours["ids"]) == STEPS
    assert ours["ids"] == reference["ids"], f"ours {ours['ids']} != ref {reference['ids']}"


def test_caches_match_after_prefill(reference, ours):
    assert len(ours["layers"]) == len(reference["layers"]) == 8
    for i, ((kind, oa, ob), (rkind, ra, rb)) in enumerate(zip(ours["layers"], reference["layers"])):
        assert kind == rkind, f"layer {i}: kind {kind} != ref {rkind}"
        if kind == "linear":
            assert oa.shape == ra.shape == (1, 3, 1792), f"layer {i}: window shapes {oa.shape} {ra.shape}"
            assert ob.shape == rb.shape == (1, 6, 256, 64), f"layer {i}: state shapes {ob.shape} {rb.shape}"
            dw, ds = rel(oa, ra), rel(ob, rb)
            assert dw <= TOL, f"layer {i}: GDN window relative difference {dw:.3e} > {TOL}"
            assert ds <= TOL, f"layer {i}: GDN state relative difference {ds:.3e} > {TOL}"
        else:
            assert oa.shape == ra.shape == (1, 2, 5, 128), f"layer {i}: keys shapes {oa.shape} {ra.shape}"
            assert ob.shape == rb.shape == (1, 2, 5, 128), f"layer {i}: values shapes {ob.shape} {rb.shape}"
            dk, dv = rel(oa, ra), rel(ob, rb)
            assert dk <= TOL, f"layer {i}: attention keys relative difference {dk:.3e} > {TOL}"
            assert dv <= TOL, f"layer {i}: attention values relative difference {dv:.3e} > {TOL}"


def test_embedding_matches(reference, ours):
    assert ours["embed"].shape == reference["embed"].shape == (3, 512), f"shapes {ours['embed'].shape}"
    diff = float(np.max(np.abs(np.asarray(ours["embed"], np.float64) - np.asarray(reference["embed"], np.float64))))
    assert diff <= EMBED_TOL, f"embedding max absolute difference {diff:.3e} > {EMBED_TOL}"
