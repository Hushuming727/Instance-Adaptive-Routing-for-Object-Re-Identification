from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def resolve_path(value: str | Path, base: str | Path | None = None) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    root = Path(base).expanduser() if base is not None else PROJECT_ROOT
    return (root / path).resolve()


def require_file(value: str | Path, base: str | Path | None = None) -> Path:
    path = resolve_path(value, base)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return path


def require_directory(value: str | Path, base: str | Path | None = None) -> Path:
    path = resolve_path(value, base)
    if not path.is_dir():
        raise FileNotFoundError(f"Directory not found: {path}")
    return path
