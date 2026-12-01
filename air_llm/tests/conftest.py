"""Shared test setup. The real MLX is loaded here, before any test module is imported."""

from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    import mlx.core  # noqa: F401  (load the real MLX before test modules are collected)
    import mlx.nn  # noqa: F401
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

_TOP_LEVEL_AIRLLM = re.compile(r"^(from|import)\s+(\.\.)?airllm", re.MULTILINE)
_MOCK_FILE = "test_mlx_rope_theta.py"  # keeps its own mock; excluded by name


def modules_to_ignore(platform: str, has_mlx: bool, tests_dir: Path) -> list[str]:
    if platform != "darwin" or has_mlx:
        return []
    names = []
    for path in sorted(Path(tests_dir).glob("test_*.py")):
        if path.name == _MOCK_FILE:
            continue
        if _TOP_LEVEL_AIRLLM.search(path.read_text(encoding="utf-8")):
            names.append(path.name)
    return names


collect_ignore = modules_to_ignore(sys.platform, HAS_MLX, Path(__file__).parent)


import pytest  # noqa: E402  (appended; the imports above are unchanged)


@pytest.fixture(scope="session")
def tiny_pack_dir(tmp_path_factory):
    from .bonsai_fixtures import build_tiny_pack

    return build_tiny_pack(tmp_path_factory.mktemp("tiny_pack"), seed=0)
