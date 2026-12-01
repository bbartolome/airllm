from pathlib import Path

PACK_FILES = ["config.json", "generation_config.json", "model.safetensors",
              "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def resolve_pack_dir(model_local_path_or_repo_id, hf_token=None) -> Path:
    path = Path(model_local_path_or_repo_id)
    if not path.is_dir():
        import huggingface_hub  # inside the function: source.py imports without it (BMX-13 D13)

        path = Path(huggingface_hub.snapshot_download(str(model_local_path_or_repo_id),
                                                      token=hf_token, allow_patterns=PACK_FILES))
    for name in ("config.json", "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"{name} not found in {path}")
    return path  # Path(arg) or the snapshot path, not resolved (BMX-13 D6)
