"""Download the raw texts named in a corpus manifest into the private corpus folder.

Texts are written outside any git repo; this script and the manifest are the public record of
where each text came from.  Requests are spaced at least ``DELAY`` seconds apart and carry a
generic user agent.  Every file is checked against the ``sha256`` pinned in the manifest, and
the script exits non-zero if any differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_ROOT = Path.home() / "Developer" / "ethica-private-corpus" / "phase1"
USER_AGENT = "corpus-fetch/0.1 (research corpus builder)"
DELAY = 1.5
_last_request = 0.0
_RENDER_COMMENT = re.compile(r"<!--(?! WS-PAGE:).*?-->", re.S)


class VerificationError(Exception):
    pass


def digest(work: dict, data: bytes) -> str:
    if work["fetch"] == "wikisource":
        data = _RENDER_COMMENT.sub("", data.decode("utf-8")).strip().encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def verify(work: dict, data: bytes) -> None:
    got, want = digest(work, data), work.get("sha256")
    if not want:
        raise VerificationError(f"{work['id']}: no sha256 pinned; this file has {got}")
    if got != want:
        raise VerificationError(f"{work['id']}: sha256 mismatch: pinned {want}, got {got}")


def _get(url: str) -> bytes:
    global _last_request
    wait = DELAY - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data: bytes = resp.read()
    _last_request = time.monotonic()
    return data


def raw_path(root: Path, work: dict) -> Path:
    ext = ".html" if work["fetch"] == "wikisource" else ".txt"
    return root / work["arm"] / "raw" / f"{work['id']}{ext}"


def fetch_work(work: dict) -> bytes:
    kind = work["fetch"]
    if kind == "gutenberg":
        n = int(work["pg_id"])
        return _get(f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt")
    if kind == "ia":
        ident = urllib.parse.quote(work["ia_id"])
        name = urllib.parse.quote(work["ia_file"])
        return _get(f"https://archive.org/download/{ident}/{name}")
    if kind == "wikisource":
        parts = []
        for page in work["pages"]:
            q = urllib.parse.urlencode(
                {"action": "parse", "oldid": page["oldid"], "prop": "text", "format": "json"}
            )
            payload = json.loads(_get(f"https://en.wikisource.org/w/api.php?{q}"))
            html = payload["parse"]["text"]["*"]
            parts.append(f"<!-- WS-PAGE: {page['title']} -->\n{html}")
        return "\n".join(parts).encode("utf-8")
    raise ValueError(f"unknown fetch kind {kind!r}")


def load_manifest(path: Path) -> list[dict]:
    with path.open("rb") as fh:
        works: list[dict] = tomllib.load(fh)["work"]
    return works


def sync_work(work: dict, root: Path, force: bool = False) -> str:
    """Make the raw file for ``work`` present and verified; return the status line.

    A download that contradicts its pin is not written, so ``--force`` cannot replace a good file.
    An unpinned one is written (the pin has to be computed from something) and still raises.
    """
    out = raw_path(root, work)
    if out.exists() and not force:
        verify(work, out.read_bytes())
        return f"have  {work['id']}"
    data = fetch_work(work)
    if work.get("sha256"):
        verify(work, data)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    verify(work, data)
    return f"got   {work['id']}  {len(data):,} bytes"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--only", nargs="*", help="work ids to fetch")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args()
    failures = []
    for work in load_manifest(args.manifest):
        if args.only and work["id"] not in args.only:
            continue
        try:
            print(sync_work(work, args.root, args.force))
        except VerificationError as err:
            failures.append(str(err))
            print(f"FAIL  {err}", file=sys.stderr)
    if failures:
        sys.exit(f"{len(failures)} work(s) failed verification")


if __name__ == "__main__":
    main()
