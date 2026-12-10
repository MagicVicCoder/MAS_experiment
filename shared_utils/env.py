"""Small, dependency-free loader for project-local environment variables."""

from __future__ import annotations

import os
import re
from pathlib import Path


EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def load_project_env(path: str | Path | None = None, *, override: bool = False) -> Path | None:
    """Load ``.env`` without printing secrets or requiring python-dotenv.

    Existing process environment variables win unless ``override`` is explicitly
    requested. This keeps scheduler- or shell-provided credentials authoritative.
    """
    configured = path or os.environ.get("TRACER_ENV_FILE")
    env_path = Path(configured).expanduser() if configured else EXPERIMENTS_ROOT / ".env"
    if not env_path.is_file():
        return None

    for line_number, raw_line in enumerate(env_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, raw_value = line.partition("=")
        name = name.strip()
        if not separator or not _ENV_NAME.fullmatch(name):
            raise ValueError(f"Invalid environment entry at {env_path}:{line_number}")
        value = _parse_env_value(raw_value.strip(), env_path=env_path, line_number=line_number)
        if override or name not in os.environ:
            os.environ[name] = value
    return env_path


def _parse_env_value(raw_value: str, *, env_path: Path, line_number: int) -> str:
    if not raw_value:
        return ""
    if raw_value[0] in {"'", '"'}:
        quote = raw_value[0]
        if len(raw_value) < 2 or raw_value[-1] != quote:
            raise ValueError(f"Unclosed quote at {env_path}:{line_number}")
        value = raw_value[1:-1]
        if quote == '"':
            value = value.replace(r"\n", "\n").replace(r"\t", "\t").replace(r'\"', '"')
        return value
    return raw_value.split(" #", 1)[0].rstrip()
