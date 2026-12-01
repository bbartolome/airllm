"""The example of the Ternary-Bonsai subsection of README.md runs on the tiny pack."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AIR_LLM_DIR = REPO / "air_llm"
README = REPO / "README.md"


def _subsection_text() -> str:
    lines = README.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("### Ternary-Bonsai 2.5"))
    end = next(i for i in range(start + 1, len(lines)) if re.match(r"#{1,2} ", lines[i]))
    return "\n".join(lines[start:end]) + "\n"


def _first_python_block() -> str:
    match = re.search(r"^```python\n(.*?)^```", _subsection_text(), re.S | re.M)
    assert match, "no Python block in the Ternary-Bonsai subsection"
    return match.group(1)


def test_readme_example_text():
    code = _first_python_block()
    assert "return_dict=False" in code
    assert "model.device" not in code and ".sequences" not in code
    assert len(re.findall(r"^MODEL_PATH = ", code, re.M)) == 1
    assert code.count("max_new_tokens=64") == 1


def test_readme_example_runs_on_tiny_pack(tiny_pack_dir, tmp_path):
    code = _first_python_block()
    code, n = re.subn(r"^MODEL_PATH = .*$",
                      lambda _: f"MODEL_PATH = {json.dumps(str(tiny_pack_dir))}",
                      code, flags=re.M)
    assert n == 1 and code.count("max_new_tokens=64") == 1
    code = code.replace("max_new_tokens=64", "max_new_tokens=3")
    script = tmp_path / "readme_example.py"
    script.write_text(code, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(AIR_LLM_DIR), "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    result = subprocess.run([sys.executable, str(script)], cwd=AIR_LLM_DIR, env=env,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("\n") == 1, repr(result.stdout)
