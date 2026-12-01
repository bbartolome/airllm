"""inference_example.py: no import side effect, both branches of main(), the text of the script."""

import importlib.util
from pathlib import Path

import numpy as np

import airllm  # top-level name: the script binds AutoModel from this same module object (D10)

SCRIPT = Path(__file__).resolve().parent.parent / "inference_example.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("inference_example_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TorchIds:
    def __init__(self):
        self.moved = object()
        self.to_args = []

    def to(self, device):
        self.to_args.append(device)
        return self.moved


class _Output:
    sequences = [[7]]


class _Tokenizer:
    def __init__(self, input_ids):
        self.input_ids = input_ids
        self.calls = []
        self.decoded = None

    def __call__(self, text, **kwargs):
        self.calls.append(kwargs)
        return {"input_ids": self.input_ids}

    def decode(self, sequence):
        self.decoded = sequence
        return "decoded"


class _Model:
    def __init__(self, input_ids, generate_result):
        self.device = object()
        self.tokenizer = _Tokenizer(input_ids)
        self.generate_result = generate_result
        self.generate_calls = []

    def generate(self, *args, **kwargs):
        self.generate_calls.append((args, kwargs))
        return self.generate_result


def test_import_has_no_side_effect(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("from_pretrained was called at import")

    monkeypatch.setattr(airllm.AutoModel, "from_pretrained", fail)
    _load_script()


def test_darwin_branch(monkeypatch):
    ids = np.array([[1, 2, 3]])
    fake = _Model(ids, generate_result="ok")
    from_calls = []

    def fake_from_pretrained(*args, **kwargs):
        from_calls.append(kwargs)
        return fake

    monkeypatch.setattr(airllm.AutoModel, "from_pretrained", fake_from_pretrained)
    assert _load_script().main("darwin") == "ok"
    assert fake.tokenizer.calls[0]["return_tensors"] == "np"
    args, kwargs = fake.generate_calls[0]
    assert args[0] is ids
    assert kwargs["max_new_tokens"] == 20
    assert from_calls == [{}]  # no keyword at all, so no backend


def test_torch_branch(monkeypatch):
    ids = _TorchIds()
    fake = _Model(ids, generate_result=_Output())
    monkeypatch.setattr(airllm.AutoModel, "from_pretrained", lambda *a, **k: fake)
    assert _load_script().main("linux") == "decoded"
    assert fake.tokenizer.calls[0]["return_tensors"] == "pt"
    assert ids.to_args == [fake.device]
    args, _ = fake.generate_calls[0]
    assert args[0] is ids.moved
    assert fake.tokenizer.decoded == [7]


def test_no_legacy_class_name():
    assert "AirLLMLlama2" not in SCRIPT.read_text(encoding="utf-8")


def test_script_compiles_and_text():
    text = SCRIPT.read_text(encoding="utf-8")
    compile(text, str(SCRIPT), "exec")
    assert "from airllm import AutoModel\n" in text
    assert (
        'def main(platform: str = sys.platform, '
        'model_id: str = "garage-bAInd/Platypus2-70B-instruct") -> str:'
    ) in text
    assert 'if __name__ == "__main__":\n    print(main())' in text
    assert "backend" not in text
