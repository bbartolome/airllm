"""Offline test for #368: MLX path must respect rope_theta from HF config.

No GPU, no network, no mlx needed (mocked before import).
Run from air_llm/: python -m pytest tests/test_mlx_rope_theta.py -q
"""

import sys
import types
import unittest
import warnings
from importlib.machinery import ModuleSpec
from types import SimpleNamespace


def _mod(name, is_pkg=False):
    m = types.ModuleType(name)
    m.__spec__ = ModuleSpec(name, loader=None, is_package=is_pkg)
    if is_pkg:
        m.__path__ = []
    return m


def _ensure_mlx_mocked():
    if "mlx.core" in sys.modules and getattr(
        sys.modules["mlx"], "__spec__", None
    ) is not None:
        return
    mlx = _mod("mlx", is_pkg=True)
    core = _mod("mlx.core")

    class _Arr:
        pass

    core.array = _Arr
    core.ones = lambda *a, **k: None
    mlx.core = core
    nn_mod = _mod("mlx.nn")

    class _M:
        def __init__(self, *a, **k):
            pass

    nn_mod.Module = _M
    nn_mod.Linear = _M
    nn_mod.RoPE = _M
    mlx.nn = nn_mod
    sys.modules["mlx"] = mlx
    sys.modules["mlx.core"] = core
    sys.modules["mlx.nn"] = nn_mod


_ensure_mlx_mocked()

from ..airllm.airllm_llama_mlx import get_model_args_from_config


def _base_config(**overrides):
    cfg = dict(
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_key_value_heads=8,
        num_hidden_layers=32,
        vocab_size=128256,
        rms_norm_eps=1e-5,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


LLAMA3_SCALING = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                  "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}


class TestMlxRopeTheta(unittest.TestCase):
    def test_llama3_theta_is_respected(self):
        """Llama 3.x rope_theta=500000 must survive (issue #368)."""
        args = get_model_args_from_config(_base_config(rope_theta=500000))
        self.assertEqual(args.rope_theta, 500000)

    def test_missing_theta_falls_back_to_10000(self):
        """Llama 2 style configs without theta keep legacy default."""
        args = get_model_args_from_config(_base_config())
        self.assertEqual(args.rope_theta, 10000)

    def test_explicit_10000_stays_10000(self):
        args = get_model_args_from_config(_base_config(rope_theta=10000))
        self.assertEqual(args.rope_theta, 10000)

    def test_theta_from_rope_parameters(self):
        """transformers >= 5 keeps rope_theta only in rope_parameters (L1)."""
        args = get_model_args_from_config(
            _base_config(rope_parameters={"rope_theta": 500000, "rope_type": "default"})
        )
        self.assertEqual(args.rope_theta, 500000)

    def test_top_level_wins(self):
        args = get_model_args_from_config(
            _base_config(rope_theta=500000, rope_parameters={"rope_theta": 10000, "rope_type": "default"})
        )
        self.assertEqual(args.rope_theta, 500000)

    def test_missing_theta_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            args = get_model_args_from_config(_base_config())
        user = [w for w in caught if issubclass(w.category, UserWarning)]
        self.assertEqual(len(user), 1)
        self.assertIn("rope_theta", str(user[0].message))
        self.assertEqual(args.rope_theta, 10000)

    def test_rope_parameters_without_theta_warns(self):
        """Not an acceptance criterion: covers the None and no-key cases of Scope bullet 1."""
        for rope_parameters in (None, {"rope_type": "default"}):
            with self.subTest(rope_parameters=rope_parameters):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    args = get_model_args_from_config(_base_config(rope_parameters=rope_parameters))
                user = [w for w in caught if issubclass(w.category, UserWarning)]
                self.assertEqual(len(user), 1)
                self.assertEqual(args.rope_theta, 10000)

    def test_no_warning_when_present(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            get_model_args_from_config(_base_config(rope_theta=500000))
        self.assertEqual([w for w in caught if issubclass(w.category, UserWarning)], [])

    def test_llama3_inv_freqs_match_transformers(self):
        """AC 1 (L12): the frequency rule equals transformers' llama3 rule."""
        from ..airllm.airllm_llama_mlx import llama3_rope_inv_freqs

        try:
            from transformers import LlamaConfig
            from transformers.modeling_rope_utils import _compute_llama3_parameters
        except ImportError as exc:
            self.skipTest(f"transformers has no _compute_llama3_parameters: {exc}")
        cfg = LlamaConfig(
            hidden_size=4096, num_attention_heads=32, max_position_embeddings=131072,
            rope_parameters={**LLAMA3_SCALING, "rope_theta": 500000.0},
        )
        ref, _ = _compute_llama3_parameters(cfg)
        ref = ref.double().tolist()
        ours = llama3_rope_inv_freqs(128, 500000.0, LLAMA3_SCALING)
        self.assertEqual(len(ours), 64)
        self.assertEqual(len(ref), 64)
        rel = max(abs(a - b) / abs(b) for a, b in zip(ours, ref))
        self.assertLessEqual(rel, 1e-6)

    def test_llama3_freqs_fixed_points(self):
        """AC 1 fallback: first frequency unchanged, last divided by factor."""
        from ..airllm.airllm_llama_mlx import llama3_rope_inv_freqs

        ours = llama3_rope_inv_freqs(128, 500000.0, LLAMA3_SCALING)
        self.assertAlmostEqual(ours[0], 1.0, places=12)
        unscaled = 1.0 / 500000.0 ** (126 / 128)
        self.assertAlmostEqual(ours[-1] / (unscaled / 8.0), 1.0, places=9)

    def test_rope_scaling_is_copied(self):
        """AC 2: a config with rope_scaling keeps it; one without gives None."""
        args = get_model_args_from_config(
            _base_config(rope_theta=500000, rope_scaling=dict(LLAMA3_SCALING))
        )
        self.assertEqual(args.rope_scaling["rope_type"], "llama3")
        args = get_model_args_from_config(_base_config(rope_theta=500000))
        self.assertIsNone(args.rope_scaling)

    def test_rope_parameters_llama3_is_copied(self):
        """Extra: transformers 5 keeps the dict in rope_parameters (D14)."""
        args = get_model_args_from_config(
            _base_config(rope_theta=500000, rope_parameters=dict(LLAMA3_SCALING))
        )
        self.assertEqual(args.rope_scaling["rope_type"], "llama3")

    def test_default_rope_type_is_none(self):
        """Extra: rope_type default gives None and no warning (D14)."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            args = get_model_args_from_config(_base_config(
                rope_theta=500000, rope_scaling={"rope_type": "default", "rope_theta": 500000.0}
            ))
        self.assertIsNone(args.rope_scaling)
        self.assertEqual([w for w in caught if issubclass(w.category, UserWarning)], [])

    def test_bias_flags_are_copied(self):
        """AC 1 (L2): the bias flags are copied from the config; False when absent."""
        args = get_model_args_from_config(_base_config(rope_theta=500000, attention_bias=True, mlp_bias=True))
        self.assertIs(args.attention_bias, True)
        self.assertIs(args.mlp_bias, True)
        args = get_model_args_from_config(_base_config(rope_theta=500000))
        self.assertIs(args.attention_bias, False)
        self.assertIs(args.mlp_bias, False)


if __name__ == "__main__":
    unittest.main()
