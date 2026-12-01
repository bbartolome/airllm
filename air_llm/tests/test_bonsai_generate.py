import warnings

import mlx.core as mx
import numpy as np
import pytest

from airllm.bonsai_mlx import model as model_module
from airllm.bonsai_mlx.model import AirLLMBonsaiMlx

from .bonsai_fixtures import EOS_IDS, swap_lm_head_rows


@pytest.fixture(scope="module")
def model(tiny_pack_dir):
    return AirLLMBonsaiMlx(tiny_pack_dir)


def _forward_greedy(model, ids, n):
    cache = model.make_cache()
    logits = model.forward(mx.array(ids), cache)
    out = []
    for _ in range(n):
        tok = int(mx.argmax(logits[0]).item())
        out.append(tok)
        logits = model.forward(mx.array([[tok]]), cache)
    return out


def _s(model):
    s = _forward_greedy(model, [[1, 2, 3]], 8)
    assert len(set(s)) == 8 and not (set(s) & set(EOS_IDS)), \
        "precondition of BMX-14 and BMX-15 failed: change the seed of tiny_pack_dir"
    return s


def _record_sample_next(monkeypatch):
    calls = []
    original = model_module.sample_next

    def recorder(logits, **kwargs):
        calls.append(kwargs)
        return original(logits, **kwargs)

    monkeypatch.setattr(model_module, "sample_next", recorder)
    return calls


def test_runs_to_max_new_tokens_without_eos(model):
    out = model.generate_ids([[1, 2, 3]], max_new_tokens=6, eos_token_id=[])
    assert isinstance(out, list) and len(out) == 6 and all(type(t) is int for t in out)
    assert out == _forward_greedy(model, [[1, 2, 3]], 6)


def test_stops_at_eos_248046(model, tiny_pack_dir, tmp_path):
    s = _s(model)
    dst = swap_lm_head_rows(tiny_pack_dir, tmp_path / "eos246", s[3], 248046)
    eos_model = AirLLMBonsaiMlx(dst)
    assert eos_model.generate_ids([[1, 2, 3]], max_new_tokens=8) == s[:3]


def test_stops_at_eos_248044(model, tiny_pack_dir, tmp_path):
    s = _s(model)
    dst = swap_lm_head_rows(tiny_pack_dir, tmp_path / "eos244", s[2], 248044)
    eos_model = AirLLMBonsaiMlx(dst)
    assert eos_model.generate_ids([[1, 2, 3]], max_new_tokens=8) == s[:2]


def test_default_eos_comes_from_generation_config(model):
    assert model.generation_defaults.eos_token_ids == (248046, 248044)


def test_custom_eos(model):
    s = _s(model)
    assert model.generate_ids([[1, 2, 3]], max_new_tokens=8, eos_token_id=s[1]) == s[:1]


def test_input_forms(model):
    expected = model.generate_ids([[1, 2, 3]], max_new_tokens=3, eos_token_id=[])
    forms = [[1, 2, 3], np.array([[1, 2, 3]], dtype=np.int64), mx.array([[1, 2, 3]])]
    for form in forms:
        assert model.generate_ids(form, max_new_tokens=3, eos_token_id=[]) == expected
    torch = pytest.importorskip("torch")
    assert model.generate_ids(torch.tensor([[1, 2, 3]]), max_new_tokens=3, eos_token_id=[]) == expected


def test_invalid_inputs(model):
    with pytest.raises(ValueError):
        model.generate_ids(np.zeros((2, 3), dtype=np.int64), max_new_tokens=2)
    with pytest.raises(ValueError):
        model.generate_ids([[1, 2, 3], [1, 2, 3]], max_new_tokens=2)
    with pytest.raises(ValueError):
        model.generate_ids([], max_new_tokens=2)
    with pytest.raises(ValueError):
        model.generate_ids([[]], max_new_tokens=2)
    with pytest.raises(ValueError):
        model.generate_ids([[1, 2, 3]], max_new_tokens=0)


def test_ignored_kwargs_warn(model):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.generate_ids([[1, 2, 3]], max_new_tokens=2, attention_mask=[1, 1, 1], streamer=None)
    user = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user) == 1
    text = str(user[0].message)
    assert "attention_mask" in text and "streamer" in text


def test_sampling_is_seeded(model, monkeypatch):
    count = {"n": 0}
    original = mx.random.categorical

    def counting(*args, **kwargs):
        count["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mx.random, "categorical", counting)
    first = model.generate_ids([[1, 2, 3]], max_new_tokens=4, do_sample=True, seed=7, eos_token_id=[])
    second = model.generate_ids([[1, 2, 3]], max_new_tokens=4, do_sample=True, seed=7, eos_token_id=[])
    assert first == second and len(first) == 4
    assert count["n"] > 0

    count["n"] = 0
    calls = _record_sample_next(monkeypatch)
    model.generate_ids([[1, 2, 3]], max_new_tokens=4, eos_token_id=[])
    assert count["n"] == 0
    assert calls and all(c["temperature"] == 0.0 for c in calls)


def test_pack_do_sample_is_not_a_default(model, monkeypatch):
    assert model.generation_defaults.do_sample is True
    calls = _record_sample_next(monkeypatch)
    model.generate_ids([[1, 2, 3]], max_new_tokens=2, eos_token_id=[])
    assert calls and all(c["temperature"] == 0.0 for c in calls)


def test_sampling_uses_pack_defaults(model, monkeypatch):
    calls = _record_sample_next(monkeypatch)
    model.generate_ids([[1, 2, 3]], max_new_tokens=3, do_sample=True, seed=7, eos_token_id=[])
    assert calls
    assert all(c == {"temperature": 1.0, "top_k": 20, "top_p": 0.95} for c in calls)


def test_generate_returns_text(model):
    assert isinstance(model.generate([[1, 2, 3]], max_new_tokens=3), str)


def test_no_extra_forward(model, monkeypatch):
    count = {"n": 0}
    original = AirLLMBonsaiMlx.forward

    def counting(self, *args, **kwargs):
        count["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AirLLMBonsaiMlx, "forward", counting)
    model.generate_ids([[1, 2, 3]], max_new_tokens=6, eos_token_id=[])
    assert count["n"] == 6


def test_sampling_args_without_do_sample_warn(model):
    plain = model.generate_ids([[1, 2, 3]], max_new_tokens=2, eos_token_id=[])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with_arg = model.generate_ids([[1, 2, 3]], max_new_tokens=2, eos_token_id=[], temperature=0.7)
    user = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user) == 1 and "temperature" in str(user[0].message)
    assert with_arg == plain


def test_non_integer_ids_raise(model):
    with pytest.raises(ValueError):
        model.generate_ids([[1.0, 2.0, 3.0]], max_new_tokens=2)
