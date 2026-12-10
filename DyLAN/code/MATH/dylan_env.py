import os
from pathlib import Path


def _project_root():
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "README.md").is_file() and (parent / "code").is_dir():
            return parent
    return current.parents[2]


def _clean_value(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in (chr(39), chr(34)):
        return value[1:-1]
    return value


def load_env(path=None):
    env_path = Path(path) if path else _project_root() / ".env"
    if not env_path.is_file():
        return False

    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "").isalnum():
            continue
        os.environ.setdefault(key, _clean_value(value))


    return True


load_env()
