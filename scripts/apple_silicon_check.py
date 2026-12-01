#!/usr/bin/env python3
"""Read-only environment check for AirLLM development on an Apple silicon Mac.

Run this on the Mac host, not in a Docker container:

    python3 scripts/apple_silicon_check.py [--model-dir DIR] [--hash-pack] [--collect]

What it does:
- Reads the host, Python, package, and repository state.
- Runs small child Python processes that import packages and print results.
- Reads the Bonsai pack manifest. With --hash-pack, it hashes the pack files.

What it does not do:
- It does not install anything. It does not call pip, brew, or xcode-select --install.
- It does not download anything. It does not load model weights.
- It writes no files. Child processes set PYTHONDONTWRITEBYTECODE=1, and pytest
  runs without its cache.

The exit status is 0 when no check fails, and 1 otherwise.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
AIRLLM_SRC = REPO / "air_llm"
PACK_DIR = REPO / ".models" / "Ternary-Bonsai-2.5-27B-mlx-2bit"

MIN_MACOS = (14, 0)
MIN_PYTHON = (3, 11)
GIB = 1024 ** 3

# Import name -> distribution name. Required packages must be present on the Mac.
REQUIRED = {
    "mlx": "mlx",
    "torch": "torch",
    "transformers": "transformers",
    "accelerate": "accelerate",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface-hub",
    "sentencepiece": "sentencepiece",
    "tqdm": "tqdm",
    "psutil": "psutil",
    "numpy": "numpy",
}
OPTIONAL = {"scipy": "scipy", "pytest": "pytest"}

# Version floors from air_llm/setup.py: (minimum, exclusive maximum or None).
FLOORS = {
    "torch": ((2, 4), None),
    "transformers": ((4, 49), (6, 0)),
    "accelerate": ((1, 0), None),
}

results = []


def record(status, name, message):
    results.append(status)
    print(f"[{status}] {name}: {message}")


def numbers(text):
    """Return the first three numbers of a version string as a tuple."""
    return tuple(int(n) for n in re.findall(r"\d+", text or "")[:3])


def sysctl(key):
    try:
        done = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def last_line(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "no output"


def child_env():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    paths = [str(AIRLLM_SRC), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
    return env


def child(code, timeout=300):
    """Run Python code in a child process. Return (exit code, combined output)."""
    try:
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=timeout, env=child_env(), cwd=str(REPO),
        )
    except subprocess.TimeoutExpired:
        return 1, "timed out"
    return done.returncode, (done.stdout + "\n" + done.stderr).strip()


def check_host():
    if platform.system() != "Darwin":
        record("FAIL", "host.os", f"{platform.system()}; run this script on the macOS host")
        return

    mac = platform.mac_ver()[0]
    ok = numbers(mac) >= MIN_MACOS
    record("PASS" if ok else "FAIL", "host.macos", f"{mac}; need {MIN_MACOS[0]}.{MIN_MACOS[1]} or later")

    arch = platform.machine()
    record("PASS" if arch == "arm64" else "FAIL", "host.python_arch", f"{arch}; need arm64")

    translated = sysctl("sysctl.proc_translated")
    if translated == "1":
        record("FAIL", "host.rosetta", "this Python runs under Rosetta. Install a native arm64 Python.")
    elif translated == "0":
        record("PASS", "host.rosetta", "not translated")
    else:
        record("INFO", "host.rosetta", "sysctl.proc_translated is not readable")

    mem = sysctl("hw.memsize")
    if mem and mem.isdigit():
        gib = int(mem) / GIB
        record("PASS" if gib >= 32 else "WARN", "host.memory",
               f"{gib:.0f} GiB; 32 GiB or more is advised. This is not measured.")

    free = shutil.disk_usage(REPO).free / GIB
    record("PASS" if free >= 20 else "WARN", "host.disk_free",
           f"{free:.0f} GiB free at the repo; the Bonsai pack needs about 8.3 GiB")

    try:
        xcode = subprocess.run(["xcode-select", "-p"], capture_output=True, text=True, timeout=10)
        path_ok = xcode.returncode == 0
        detail = xcode.stdout.strip() if path_ok else ""
    except (OSError, subprocess.TimeoutExpired):
        path_ok, detail = False, ""
    if path_ok:
        record("PASS", "host.xcode_clt", detail)
    else:
        record("WARN", "host.xcode_clt",
               "not installed. Source builds need it. Install it yourself with: xcode-select --install")


def check_python():
    ok = sys.version_info[:2] >= MIN_PYTHON
    record("PASS" if ok else "FAIL", "python.version",
           f"{platform.python_version()}; need 3.11 or later")
    record("INFO", "python.executable", sys.executable)
    in_venv = sys.prefix != sys.base_prefix
    record("PASS" if in_venv else "WARN", "python.venv",
           "virtual environment active" if in_venv
           else "no virtual environment. Create one with: python3.11 -m venv <dir>")


def check_packages():
    present = {}
    for names, required in ((REQUIRED, True), (OPTIONAL, False)):
        for module, dist in names.items():
            found = find_spec(module) is not None
            present[module] = found
            if not found:
                if required:
                    record("FAIL", f"package.{module}", "not installed in this environment")
                else:
                    record("WARN", f"package.{module}", "not installed (optional)")
                continue
            try:
                version = metadata.version(dist)
            except metadata.PackageNotFoundError:
                version = "unknown version"
            record("PASS", f"package.{module}", version)
            if module in FLOORS:
                low, high = FLOORS[module]
                value = numbers(version)
                okay = value >= low and (high is None or value < high)
                bound = f">= {'.'.join(map(str, low))}"
                if high is not None:
                    bound += f" and < {'.'.join(map(str, high))}"
                record("PASS" if okay else "FAIL", f"package.{module}.floor",
                       f"{version}; setup.py needs {bound}")
    return present


def check_runtime(present):
    if platform.system() != "Darwin":
        record("SKIP", "runtime", "run on macOS to check the MLX and MPS runtime")
        return

    if present["mlx"]:
        rc, out = child(
            "import mlx.core as mx, mlx.nn as nn\n"
            "print('default_device', mx.default_device())\n"
            "print('embedding_dtype', nn.Embedding(8, 8).weight.dtype)"
        )
        if rc == 0:
            record("INFO", "mlx.runtime", out.replace("\n", "; "))
        else:
            record("FAIL", "mlx.runtime", last_line(out))

    if present["torch"]:
        rc, out = child(
            "import torch\n"
            "print('torch', torch.__version__)\n"
            "print('mps_available', torch.backends.mps.is_available())"
        )
        if rc == 0:
            record("INFO", "torch.mps", out.replace("\n", "; "))
        else:
            record("FAIL", "torch.mps", last_line(out))

    needed = ["mlx", "torch", "transformers", "accelerate", "psutil", "numpy", "sentencepiece"]
    if all(present[m] for m in needed):
        rc, out = child(
            "import airllm\n"
            "print('AirLLMLlamaMlx', hasattr(airllm, 'AirLLMLlamaMlx'))\n"
            "print('AirLLMBaseModel', hasattr(airllm, 'AirLLMBaseModel'))"
        )
        if rc != 0:
            record("FAIL", "airllm.import_with_mlx", last_line(out))
        elif "AirLLMBaseModel False" in out:
            record("PASS", "airllm.exports",
                   "the base class is not exported on macOS, as documented")
        else:
            record("WARN", "airllm.exports",
                   "the base class is exported on macOS. The doc needs an update. "
                   + out.replace("\n", "; "))
    else:
        record("SKIP", "airllm.import_with_mlx",
               "needs mlx, torch, transformers, accelerate, psutil, numpy, and sentencepiece")

    # Block mlx on purpose. The package should then fail with an mlx error, as documented.
    rc, out = child("import sys\nsys.modules['mlx'] = None\nimport airllm")
    if rc != 0 and "mlx" in out:
        record("PASS", "airllm.import_without_mlx", "fails with an mlx error, as documented")
    elif rc != 0:
        record("WARN", "airllm.import_without_mlx",
               "fails, but the error does not name mlx: " + last_line(out))
    else:
        record("WARN", "airllm.import_without_mlx",
               "imports without mlx. The documented failure no longer happens.")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_pack(hash_files):
    manifest = PACK_DIR / "files.json"
    if not manifest.is_file():
        record("SKIP", "pack.bonsai", f"no manifest at {manifest}")
        return

    entries = json.loads(manifest.read_text())
    missing, wrong_size, wrong_hash, total = [], [], [], 0
    for name, meta in entries.items():
        path = PACK_DIR / name
        if not path.is_file():
            missing.append(name)
            continue
        size = path.stat().st_size
        total += size
        if size != meta["size"]:
            wrong_size.append(name)
            continue
        if hash_files and sha256(path) != meta["sha256"]:
            wrong_hash.append(name)

    detail = f"{len(entries) - len(missing)} of {len(entries)} entries present; {total / GIB:.2f} GiB"
    detail += "; hashes checked" if hash_files else "; run with --hash-pack to check SHA-256"
    problems = missing + wrong_size + wrong_hash
    if problems:
        record("FAIL", "pack.bonsai", f"{detail}; problems: {', '.join(problems)}")
    else:
        record("PASS", "pack.bonsai", detail)


def check_gate(model_dir):
    config = Path(model_dir) / "config.json"
    if not config.is_file():
        record("FAIL", "gate.config", f"no config.json in {model_dir}")
        return

    architectures = json.loads(config.read_text()).get("architectures") or []
    source = (AIRLLM_SRC / "airllm" / "auto_model.py").read_text()
    match = re.search(r"MLX_ARCHITECTURES\s*=\s*\{([^}]*)\}", source)
    allowed = set(re.findall(r'"([^"]+)"', match.group(1))) if match else set()

    if not architectures:
        record("INFO", "gate.architectures",
               "the field is empty, so the gate is skipped and the MLX class is used")
    elif all(arch in allowed for arch in architectures):
        record("PASS", "gate.architectures", f"{', '.join(architectures)} is accepted on macOS")
    else:
        record("INFO", "gate.architectures",
               f"{', '.join(architectures)} is rejected on macOS with ValueError. "
               f"Allowed: {', '.join(sorted(allowed))}")


def check_collect():
    if find_spec("pytest") is None:
        record("SKIP", "tests.collect", "pytest is not installed")
        return
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"],
            capture_output=True, text=True, timeout=900, env=child_env(), cwd=str(AIRLLM_SRC),
        )
    except subprocess.TimeoutExpired:
        record("FAIL", "tests.collect", "timed out")
        return
    summary = last_line(done.stdout + "\n" + done.stderr)
    record("INFO", "tests.collect", f"exit {done.returncode}; {summary}")


def check_repo():
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        changed = subprocess.run(["git", "-C", str(REPO), "--no-optional-locks", "status", "--short"],
                                 capture_output=True, text=True, timeout=30).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        record("INFO", "repo.git", "git is not available")
        return
    record("INFO", "repo.git", f"branch {head}; {len(changed)} changed path(s)")


def main():
    parser = argparse.ArgumentParser(description="Read-only AirLLM Apple silicon environment check.")
    parser.add_argument("--model-dir", help="local checkpoint directory. Only config.json is read.")
    parser.add_argument("--hash-pack", action="store_true",
                        help="check the SHA-256 of the Bonsai pack files. Reads about 8.6 GB.")
    parser.add_argument("--collect", action="store_true",
                        help="run pytest --collect-only on air_llm/tests. No tests run.")
    args = parser.parse_args()

    print(f"AirLLM Apple silicon check. Repository: {REPO}")
    check_host()
    check_python()
    present = check_packages()
    check_runtime(present)
    check_pack(args.hash_pack)
    if args.model_dir:
        check_gate(args.model_dir)
    if args.collect:
        check_collect()
    check_repo()

    counts = {status: results.count(status) for status in ("PASS", "FAIL", "WARN", "INFO", "SKIP")}
    print("Summary: " + ", ".join(f"{status} {count}" for status, count in counts.items()))
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
