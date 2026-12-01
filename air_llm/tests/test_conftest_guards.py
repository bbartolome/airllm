import sys
from pathlib import Path

import pytest

from .conftest import HAS_MLX, modules_to_ignore

TEN_IGNORED = {  # the top-level airllm importers of this repo (C-f)
    "test_automodel.py", "test_check_space.py", "test_compression.py",
    "test_default_device.py", "test_expert_streaming_compression.py",
    "test_kimi_k3_split.py", "test_lora_data.py", "test_qwen38_flash_next_split.py",
    "test_qwen3_8_split.py", "test_streamed_lora.py",
}


def test_real_mlx_is_loaded_before_collection():
    if not HAS_MLX:
        pytest.skip("real mlx is not installed")
    assert hasattr(sys.modules["mlx.core"], "hadamard_transform")


def test_modules_to_ignore_on_darwin_without_mlx(tmp_path):
    (tmp_path / "test_a.py").write_text("from airllm.utils import x\n")
    (tmp_path / "test_b.py").write_text("def test_b():\n    from airllm.utils import x\n")
    (tmp_path / "test_mlx_rope_theta.py").write_text("from airllm.utils import x\n")
    assert modules_to_ignore("darwin", False, tmp_path) == ["test_a.py"]
    assert modules_to_ignore("darwin", True, tmp_path) == []
    assert modules_to_ignore("linux", False, tmp_path) == []


def test_ignore_list_matches_repo():
    ignored = modules_to_ignore("darwin", False, Path(__file__).parent)
    assert TEN_IGNORED <= set(ignored)  # a subset, not equality (see section 6, R-5)
    for name in ("test_mlx_rope_theta.py", "test_mlx_input_types.py", "test_streaming_gpu.py"):
        assert name not in ignored
