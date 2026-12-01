import importlib.util
import unittest


def _mlx_core_importable() -> bool:
    try:
        spec = importlib.util.find_spec("mlx.core")
    except ModuleNotFoundError:  # mlx itself is missing
        return False
    # The mock of test_mlx_rope_theta.py has a spec but no loader (C-g)
    return spec is not None and spec.loader is not None


@unittest.skipUnless(_mlx_core_importable(), "mlx.core is not installed")
class TestMlxInputTypes(unittest.TestCase):
    def test_torch_tensor_is_converted_for_embedding_lookup(self):
        import mlx.core as mx
        import torch

        from ..airllm.airllm_llama_mlx import _coerce_to_mlx_array

        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        converted = _coerce_to_mlx_array(input_ids)

        self.assertIsInstance(converted, mx.array)
        self.assertEqual(converted.shape, (1, 3))
        self.assertEqual(converted.tolist(), [[1, 2, 3]])

    def test_existing_mlx_array_is_reused(self):
        import mlx.core as mx

        from ..airllm.airllm_llama_mlx import _coerce_to_mlx_array

        input_ids = mx.array([[1, 2, 3]])

        self.assertIs(_coerce_to_mlx_array(input_ids), input_ids)

    def test_python_sequence_is_converted(self):
        import mlx.core as mx

        from ..airllm.airllm_llama_mlx import _coerce_to_mlx_array

        converted = _coerce_to_mlx_array([[1, 2, 3]])

        self.assertIsInstance(converted, mx.array)
        self.assertEqual(converted.tolist(), [[1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
