from pathlib import Path


def resolve_pack_dir(model_local_path_or_repo_id, hf_token=None) -> Path:
    path = Path(model_local_path_or_repo_id)
    if not path.is_dir():
        raise FileNotFoundError(f"not a local pack directory: {model_local_path_or_repo_id}")
    for name in ("config.json", "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"{name} not found in {path}")
    return path  # Path(arg), not resolved
