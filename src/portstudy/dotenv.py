"""Load KEY=VALUE lines from `.env` files into os.environ.

Two files are read, repo root first so project values win over `~/.env` (setdefault
never overrides what is already set): `<repo>/.env` and `~/.env`. The repo `.env` is
gitignored; `scripts/ci/check_secrets.py` fails the build if a key is ever committed.
Only the smoke script and the CLI entry points call this; libraries read os.environ.
"""

from __future__ import annotations

import os
from pathlib import Path


def _read(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_dotenv() -> None:
    """Fill missing environment variables from the repo `.env` and then `~/.env`."""
    from portstudy.config import repo_root

    _read(repo_root() / ".env")
    _read(Path.home() / ".env")
