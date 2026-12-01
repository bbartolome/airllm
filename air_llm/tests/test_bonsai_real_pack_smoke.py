"""Opt-in smoke run of the real Bonsai pack through scripts/bonsai_check.py (Linux CPU).

Skipped unless BONSAI_REAL_SMOKE=1 and the real pack is present. Never runs in the
default suite or in CI. The test writes its JSON report only under tmp_path.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .bonsai_fixtures import real_pack_dir

if os.environ.get("BONSAI_REAL_SMOKE") != "1":
    pytest.skip(
        "BONSAI_REAL_SMOKE is not 1: the real-pack smoke is opt-in",
        allow_module_level=True,
    )
if real_pack_dir() is None:
    pytest.skip(
        "real Bonsai pack not present (set BONSAI_PACK_DIR)",
        allow_module_level=True,
    )

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "bonsai_check.py"
PEAK_LIMIT_MB = 2800
MIN_AVAILABLE_MIB = 2800
TIMEOUT_S = 3600


def _available_mib():
    """MemAvailable from /proc/meminfo in MiB, or None when it cannot be read."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def test_real_pack_cpu_smoke(tmp_path):
    avail = _available_mib()
    if avail is not None and avail < MIN_AVAILABLE_MIB:
        pytest.skip(f"available RAM {avail} MiB is below {MIN_AVAILABLE_MIB} MiB")

    pack = real_pack_dir()
    json_path = tmp_path / "smoke.json"
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--pack",
            str(pack),
            "--raw",
            "--prompt",
            "The capital of France is",
            "--max-new-tokens",
            "4",
            "--json",
            str(json_path),
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["prompt_token_count"] >= 1
    assert 1 <= len(report["generated_ids"]) <= 4
    assert all(math.isfinite(v) for _, v in report["first_step_top"])
    if report["generated_ids"]:
        assert report["generated_text"] != ""
    assert report["peak_rss_mb"] < PEAK_LIMIT_MB
