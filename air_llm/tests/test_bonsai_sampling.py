import json
import time

import mlx.core as mx
import pytest

from airllm.bonsai_mlx.sampling import GenerationDefaults, load_generation_defaults, sample_next

PACK_GENERATION_CONFIG = {
    "bos_token_id": 248044,
    "do_sample": True,
    "eos_token_id": [248046, 248044],
    "pad_token_id": 248044,
    "temperature": 1.0,
    "top_k": 20,
    "top_p": 0.95,
}


def test_pack_generation_config(tmp_path):
    (tmp_path / "generation_config.json").write_text(json.dumps(PACK_GENERATION_CONFIG), encoding="utf-8")
    assert load_generation_defaults(tmp_path) == GenerationDefaults(
        eos_token_ids=(248046, 248044), do_sample=True, temperature=1.0, top_k=20, top_p=0.95
    )


def test_eos_fallback(tmp_path):
    assert load_generation_defaults(tmp_path, 248044).eos_token_ids == (248044, 248046)
    assert load_generation_defaults(tmp_path, None).eos_token_ids == (248046,)

    none_fields = load_generation_defaults(tmp_path, None)
    assert (none_fields.do_sample, none_fields.temperature, none_fields.top_k, none_fields.top_p) == (
        False,
        1.0,
        0,
        1.0,
    )

    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": 7}), encoding="utf-8")
    assert load_generation_defaults(tmp_path).eos_token_ids == (7,)

    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": []}), encoding="utf-8")
    assert load_generation_defaults(tmp_path, 248044).eos_token_ids == (248044, 248046)


def test_greedy():
    mx.random.seed(0)
    x = mx.random.normal((1, 50))
    expected = mx.argmax(x, axis=-1).item()

    greedy = sample_next(x, temperature=0)
    assert greedy.shape == (1,)
    assert greedy.item() == expected

    for _ in range(50):
        assert sample_next(x, temperature=1, top_k=1).item() == expected


def test_top_k_support():
    mx.random.seed(0)
    x = mx.random.normal((1, 50))
    top5 = set(mx.argsort(-x, axis=-1)[0, :5].tolist())

    draws = [sample_next(x, temperature=1, top_k=5).item() for _ in range(300)]
    assert set(draws) <= top5
    assert len(set(draws)) >= 2


def test_top_p_support():
    probs = mx.array([[0.5, 0.3, 0.15, 0.05]])
    logits = mx.log(probs)

    mx.random.seed(0)
    draws = [sample_next(logits, temperature=1.0, top_p=0.85).item() for _ in range(300)]
    assert set(draws) == {0, 1, 2}

    tiny = [sample_next(logits, temperature=1.0, top_p=1e-6).item() for _ in range(50)]
    assert set(tiny) == {0}


def test_seed_is_reproducible():
    mx.random.seed(0)
    x = mx.random.normal((1, 1000))
    mx.eval(x)
    mx.random.seed(123)
    first = [sample_next(x, temperature=1.0, top_k=20, top_p=0.95).item() for _ in range(20)]
    mx.random.seed(123)
    second = [sample_next(x, temperature=1.0, top_k=20, top_p=0.95).item() for _ in range(20)]
    assert first == second


def test_invalid_arguments():
    x = mx.random.normal((1, 10))
    with pytest.raises(ValueError):
        sample_next(x, temperature=-1)
    with pytest.raises(ValueError):
        sample_next(x, top_k=-1)
    with pytest.raises(ValueError):
        sample_next(x, top_p=0)
    with pytest.raises(ValueError):
        sample_next(x, top_p=1.5)


def test_large_vocab():
    mx.random.seed(0)
    x = mx.random.normal((1, 248320))
    mx.eval(x)

    start = time.perf_counter()
    r = sample_next(x, temperature=1.0, top_k=20, top_p=0.95)
    value = r.item()
    elapsed = time.perf_counter() - start

    assert r.shape == (1,)
    assert mx.issubdtype(r.dtype, mx.integer)
    assert isinstance(value, int)
    assert 0 <= value < 248320
    assert elapsed < 2.0
