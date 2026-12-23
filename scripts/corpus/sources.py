"""Read the source manifest and locate raw texts in the private corpus folder.

Downloading them is done by tooling in a private folder (not in git), not here.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

DEFAULT_ROOT = Path.home() / "Developer" / "ethica-private-corpus" / "phase1"


def raw_path(root: Path, work: dict) -> Path:
    ext = ".html" if work["fetch"] == "wikisource" else ".txt"
    return root / work["arm"] / "raw" / f"{work['id']}{ext}"


def load_manifest(path: Path) -> list[dict]:
    with path.open("rb") as fh:
        works: list[dict] = tomllib.load(fh)["work"]
    return works
