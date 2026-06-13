from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DEFAULT_SQLITE_PATH = DATA_DIR / "nba_predictor.db"
ENV_PATH = ROOT_DIR / ".env"


def load_env_file() -> None:
    if not ENV_PATH.exists():
        return

    for raw_line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_database_url() -> str:
    load_env_file()
    return os.environ.get("NBA_DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH}")


def get_sqlite_path() -> Path:
    url = get_database_url()
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        raise ValueError(
            "This local backend currently supports sqlite URLs only. "
            "Set NBA_DATABASE_URL like sqlite:////absolute/path/to/file.db"
        )
    return Path(url.removeprefix(prefix))


def get_balldontlie_api_key() -> str | None:
    load_env_file()
    return os.environ.get("BALLDONTLIE_API_KEY")
