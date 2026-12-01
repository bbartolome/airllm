import pathlib
import subprocess
import sys

import pytest

from airllm._platform_guard import check_macos_arch

AIR_LLM = pathlib.Path(__file__).resolve().parents[1]


def test_intel_mac_raises():
    with pytest.raises(ImportError) as info:
        check_macos_arch("darwin", "x86_64")
    msg = str(info.value)
    for word in ("Intel", "Rosetta", "Apple silicon", "x86_64",
                 'import platform; print(platform.machine())'):
        assert word in msg


def test_supported_hosts_pass():
    for sys_platform, machine in [("darwin", "arm64"), ("linux", "x86_64"),
                                  ("linux", "aarch64"), ("win32", "AMD64")]:
        assert check_macos_arch(sys_platform, machine) is None


def test_init_calls_guard():
    lines = (AIR_LLM / "airllm" / "__init__.py").read_text(encoding="utf-8").splitlines()
    call = [i for i, line in enumerate(lines) if "check_macos_arch(" in line]
    mlx = [i for i, line in enumerate(lines) if "from .airllm_llama_mlx import" in line]
    assert len(call) == 1 and len(mlx) == 1
    assert call[0] < mlx[0]


def test_intel_mac_import_raises_through_init():
    # Behavioural check on Linux: the platform is patched in a child process, not in this one.
    code = (
        "import platform, sys\n"
        "sys.platform = 'darwin'\n"
        "platform.machine = lambda: 'x86_64'\n"
        "import airllm\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=AIR_LLM,
                          capture_output=True, text=True)
    assert proc.returncode != 0
    assert "ImportError" in proc.stderr
    assert "Intel" in proc.stderr and "Rosetta" in proc.stderr and "'x86_64'" in proc.stderr
