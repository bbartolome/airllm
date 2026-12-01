"""Tests for scripts/bonsai_check.py (BMX-20). Every run of the script passes --pack explicitly."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .bonsai_fixtures import swap_lm_head_rows

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "bonsai_check.py"
EXPECTED_KEYS = {
    "mlx_version", "device", "metal_available", "pack", "prompt_token_count", "first_step_top",
    "generated_ids", "generated_text", "stopped_at_eos", "prefill_seconds",
    "decode_seconds_per_token", "peak_rss_mb", "mlx_peak_memory_mb",
}
EOS = (248046, 248044)


def _env():
    return dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def _run(args, cwd=REPO):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=str(cwd), env=_env(),
        capture_output=True, text=True, timeout=600,
    )


def _load_script():
    pytest.importorskip("mlx.core")
    spec = importlib.util.spec_from_file_location("bonsai_check_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runs_on_tiny_pack(tiny_pack_dir, tmp_path):
    out = tmp_path / "r.json"
    p = _run(["--pack", str(tiny_pack_dir), "--raw", "--prompt", "a b c",
              "--max-new-tokens", "4", "--json", str(out)])
    assert p.returncode == 0, p.stderr
    report = json.loads(out.read_text())
    assert set(report) == EXPECTED_KEYS
    assert len(report["generated_ids"]) <= 4
    assert len(report["first_step_top"]) == 10
    assert report["prefill_seconds"] > 0
    assert report["device"] == ("gpu" if report["metal_available"] else "cpu")


def test_chat_path_on_tiny_pack(tiny_pack_dir, tmp_path):
    raw_json, chat_json = tmp_path / "raw.json", tmp_path / "chat.json"
    base = ["--pack", str(tiny_pack_dir), "--prompt", "a b c", "--max-new-tokens", "4"]
    p_raw = _run(base + ["--raw", "--json", str(raw_json)])
    p_chat = _run(base + ["--json", str(chat_json)])
    assert p_raw.returncode == 0, p_raw.stderr
    assert p_chat.returncode == 0, p_chat.stderr
    raw, chat = json.loads(raw_json.read_text()), json.loads(chat_json.read_text())
    assert chat["prompt_token_count"] == 3
    assert raw["prompt_token_count"] == 3
    assert chat["generated_ids"] == raw["generated_ids"]


def test_reference_uses_the_same_eos_rule(tiny_pack_dir, tmp_path, monkeypatch):
    from airllm.bonsai_mlx.model import AirLLMBonsaiMlx

    mod = _load_script()
    calls = []

    def make_recorder(prior):
        def recorder(**kwargs):
            calls.append(kwargs)
            return {"ids": prior["generated_ids"], "first_step_top": prior["first_step_top"]}
        return recorder

    # (a) the tiny pack: the reference receives the model's EOS set
    base_json = tmp_path / "base.json"
    p = _run(["--pack", str(tiny_pack_dir), "--raw", "--prompt", "a b c",
              "--max-new-tokens", "4", "--json", str(base_json)])
    assert p.returncode == 0, p.stderr
    monkeypatch.setattr(mod, "reference_run", make_recorder(json.loads(base_json.read_text())))
    rc = mod.main(["--pack", str(tiny_pack_dir), "--raw", "--prompt", "a b c",
                   "--max-new-tokens", "4", "--compare-mlx-vlm"])
    assert rc == 0
    assert calls[-1]["eos_token_ids"] == EOS

    # (b) the pack with EOS 248046 at step 3: both sides stop there
    model = AirLLMBonsaiMlx(str(tiny_pack_dir))
    s = model.generate_ids([[1, 2, 3]], max_new_tokens=8, eos_token_id=[])
    assert len(set(s[:4])) == 4 and not set(s[:4]) & set(EOS)  # precondition (D21)
    swapped = swap_lm_head_rows(tiny_pack_dir, tmp_path / "eos3", s[3], 248046)
    swap_json = tmp_path / "swap.json"
    p = _run(["--pack", str(swapped), "--raw", "--prompt", "a b c",
              "--max-new-tokens", "8", "--json", str(swap_json)])
    assert p.returncode == 0, p.stderr
    prior = json.loads(swap_json.read_text())
    assert prior["generated_ids"] == s[:3]
    assert prior["stopped_at_eos"] is True

    cmp_json = tmp_path / "cmp.json"
    recorder = make_recorder(prior)
    monkeypatch.setattr(mod, "reference_run", recorder)
    rc = mod.main(["--pack", str(swapped), "--raw", "--prompt", "a b c", "--max-new-tokens", "8",
                   "--compare-mlx-vlm", "--json", str(cmp_json)])
    assert rc == 0
    assert calls[-1]["eos_token_ids"] == EOS
    got = json.loads(cmp_json.read_text())
    assert got["generated_ids"] == s[:3]
    assert got["ids_match"] is True
    assert got["stopped_at_eos"] is True


def test_ids_equal_generate_ids(tiny_pack_dir, tmp_path):
    from airllm.bonsai_mlx.model import AirLLMBonsaiMlx

    mod = _load_script()
    out = tmp_path / "r.json"
    assert mod.main(["--pack", str(tiny_pack_dir), "--raw", "--prompt", "a b c",
                     "--max-new-tokens", "4", "--json", str(out)]) == 0
    expected = AirLLMBonsaiMlx(str(tiny_pack_dir)).generate_ids([[1, 2, 3]], max_new_tokens=4)
    assert json.loads(out.read_text())["generated_ids"] == expected


def test_prompt_tokens_option(tiny_pack_dir, tmp_path):
    out = tmp_path / "r.json"
    p = _run(["--pack", str(tiny_pack_dir), "--prompt-tokens", "40", "--max-new-tokens", "1",
              "--json", str(out)])
    assert p.returncode == 0, p.stderr
    report = json.loads(out.read_text())
    assert report["prompt_token_count"] == 40
    assert report["decode_seconds_per_token"] is None


def test_compare_flag_with_stub(tiny_pack_dir, tmp_path, monkeypatch):
    mod = _load_script()
    base_json = tmp_path / "base.json"
    assert mod.main(["--pack", str(tiny_pack_dir), "--raw", "--prompt", "a b c",
                     "--max-new-tokens", "4", "--json", str(base_json)]) == 0
    base = json.loads(base_json.read_text())
    common = ["--pack", str(tiny_pack_dir), "--raw", "--prompt", "a b c", "--max-new-tokens", "4",
              "--compare-mlx-vlm"]

    assert mod.DEFAULT_LOGIT_TOL == 0.05

    # A: the same ids and top logits
    monkeypatch.setattr(mod, "reference_run", lambda **kw: {
        "ids": base["generated_ids"], "first_step_top": base["first_step_top"]})
    a_json = tmp_path / "a.json"
    assert mod.main(common + ["--json", str(a_json)]) == 0
    a = json.loads(a_json.read_text())
    assert a["ids_match"] is True
    assert a["max_top_logit_diff"] <= mod.DEFAULT_LOGIT_TOL

    # B: other ids
    monkeypatch.setattr(mod, "reference_run", lambda **kw: {
        "ids": [0] + base["generated_ids"], "first_step_top": base["first_step_top"]})
    b_json = tmp_path / "b.json"
    assert mod.main(common + ["--json", str(b_json)]) == 1
    assert json.loads(b_json.read_text())["ids_match"] is False

    # C: the same ids, every top logit 0.2 higher
    monkeypatch.setattr(mod, "reference_run", lambda **kw: {
        "ids": base["generated_ids"],
        "first_step_top": [[t, v + 0.2] for t, v in base["first_step_top"]]})
    c_json = tmp_path / "c.json"
    assert mod.main(common + ["--json", str(c_json)]) == 1
    assert json.loads(c_json.read_text())["max_top_logit_diff"] == pytest.approx(0.2, abs=1e-4)


@pytest.mark.skipif(importlib.util.find_spec("mlx_vlm") is not None,
                    reason="mlx_vlm is importable in this venv")
def test_compare_flag_without_mlx_vlm(tiny_pack_dir):
    p = _run(["--pack", str(tiny_pack_dir), "--raw", "--prompt", "a b c",
              "--max-new-tokens", "2", "--compare-mlx-vlm"])
    assert p.returncode == 2
    assert "mlx_vlm" in p.stderr


def test_writes_nothing_without_json(tiny_pack_dir, tmp_path):
    work = tmp_path / "work"
    work.mkdir()

    def snapshot():
        return {f.name: (f.stat().st_size, f.stat().st_mtime_ns) for f in tiny_pack_dir.iterdir()}

    before = snapshot()
    p = _run(["--pack", str(tiny_pack_dir), "--raw", "--prompt", "a b c", "--max-new-tokens", "2"],
             cwd=work)
    assert p.returncode == 0, p.stderr
    assert snapshot() == before
    assert list(work.iterdir()) == []


def test_help_names_every_argument():
    p = _run(["--help"])
    assert p.returncode == 0, p.stderr
    for name in ("--pack", "--prompt", "--raw", "--prompt-tokens", "--max-new-tokens",
                 "--show-top", "--json", "--compare-mlx-vlm", "--logit-tol"):
        assert name in p.stdout
