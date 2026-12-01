import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import pytest

from airllm.auto_model import AutoModel
from airllm.bonsai_mlx.model import AirLLMBonsaiMlx

from .bonsai_fixtures import EOS_IDS, swap_lm_head_rows

AIR_LLM_DIR = Path(__file__).resolve().parents[1]
MESSAGES = [{"role": "user", "content": "a b c"}]

# The Demo block of units/BMX-18-demo-gate.md, verbatim.
DEMO = '''import sys
from airllm.auto_model import AutoModel

model = AutoModel.from_pretrained(sys.argv[1])
print(type(model).__name__)                       # AirLLMBonsaiMlx
messages = [{"role": "user", "content": "a b c"}]
ids = model.tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="np", return_dict=False)
out = model.generate_ids(ids, max_new_tokens=6)
print("ids:", out)                                # 4 token ids
print("text:", repr(model.tokenizer.decode(out, skip_special_tokens=True)))
print("stopped at EOS" if len(out) < 6 else "ran to max_new_tokens")
'''


@pytest.fixture(scope="module")
def base(tiny_pack_dir):
    return AutoModel.from_pretrained(str(tiny_pack_dir))


def _chat_ids(model):
    return model.tokenizer.apply_chat_template(
        MESSAGES, add_generation_prompt=True, return_tensors="np", return_dict=False)


def _greedy_six(model, ids):
    s = model.generate_ids(ids, max_new_tokens=6, eos_token_id=[])
    assert len(set(s)) == 6 and not (set(s) & set(EOS_IDS)), \
        "precondition of BMX-02 and BMX-14 failed: change the seed of tiny_pack_dir"
    return s


@pytest.mark.skipif(mx.metal.is_available(),
                    reason="the default device is the GPU when Metal is available")
def test_automodel_returns_bonsai_class(base):
    assert type(base) is AirLLMBonsaiMlx
    assert type(base).__name__ == "AirLLMBonsaiMlx"
    assert mx.default_device().type == mx.DeviceType.cpu


def test_generate_from_text_prompt(base):
    ids = base.tokenizer("a b c", return_tensors="np")["input_ids"]
    text = base.generate(ids, max_new_tokens=4, eos_token_id=[])
    assert isinstance(text, str)
    assert len(base.generate_ids(ids, max_new_tokens=4, eos_token_id=[])) == 4


def test_stops_at_im_end_248046(base, tiny_pack_dir, tmp_path):
    ids = _chat_ids(base)
    s = _greedy_six(base, ids)
    dst = swap_lm_head_rows(tiny_pack_dir, tmp_path / "eos246", s[4], 248046)
    model = AutoModel.from_pretrained(str(dst))
    assert model.generate_ids(ids, max_new_tokens=6) == s[:4]


def test_stops_at_endoftext_248044(base, tiny_pack_dir, tmp_path):
    ids = _chat_ids(base)
    s = _greedy_six(base, ids)
    dst = swap_lm_head_rows(tiny_pack_dir, tmp_path / "eos244", s[1], 248044)
    model = AutoModel.from_pretrained(str(dst))
    assert model.generate_ids(ids, max_new_tokens=6) == s[:1]


def test_generation_is_deterministic(tiny_pack_dir):
    ids = _chat_ids(AutoModel.from_pretrained(str(tiny_pack_dir)))
    a = AutoModel.from_pretrained(str(tiny_pack_dir)).generate_ids(
        ids, max_new_tokens=6, eos_token_id=[])
    b = AutoModel.from_pretrained(str(tiny_pack_dir)).generate_ids(
        ids, max_new_tokens=6, eos_token_id=[])
    assert a == b
    assert len(a) == 6


def test_chat_prompt_and_decoded_text(base):
    ids = base.tokenizer.apply_chat_template(
        MESSAGES, add_generation_prompt=True, return_tensors="np", return_dict=False)
    assert ids.tolist() == [[1, 2, 3]]
    text = base.generate(ids, max_new_tokens=4, eos_token_id=[])
    expected = base.tokenizer.decode(
        base.generate_ids(ids, max_new_tokens=4, eos_token_id=[]), skip_special_tokens=True)
    assert text == expected


def test_demo_script_runs(base, tiny_pack_dir, tmp_path):
    s = _greedy_six(base, _chat_ids(base))
    pack = swap_lm_head_rows(tiny_pack_dir, tmp_path / "demo_eos246", s[4], 248046)
    script = tmp_path / "demo.py"
    script.write_text(DEMO)
    env = {
        **os.environ,
        "PYTHONPATH": str(AIR_LLM_DIR),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    result = subprocess.run(
        [sys.executable, str(script), str(pack)],
        cwd=AIR_LLM_DIR, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "AirLLMBonsaiMlx"
    assert any(line.startswith("text:") for line in lines)
    assert lines[-1].startswith("stopped at EOS")
