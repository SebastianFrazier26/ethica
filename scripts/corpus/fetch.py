"""Download the raw texts named in a corpus manifest into the private corpus folder.

Texts are written outside any git repo; this script and the manifest are the public record of
where each text came from.  Requests are spaced at least ``DELAY`` seconds apart and carry a
generic user agent.
"""

from __future__ import annotations

import argparse
import json
import time
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_ROOT = Path.home() / "Developer" / "ethica-private-corpus" / "phase1"
USER_AGENT = "corpus-fetch/0.1 (research corpus builder)"
DELAY = 1.5
_last_request = 0.0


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
                {"action": "parse", "page": page, "prop": "text", "format": "json", "redirects": 1}
            )
            payload = json.loads(_get(f"https://en.wikisource.org/w/api.php?{q}"))
            html = payload["parse"]["text"]["*"]
            parts.append(f"<!-- WS-PAGE: {page} -->\n{html}")
        return "\n".join(parts).encode("utf-8")
    raise ValueError(f"unknown fetch kind {kind!r}")


def load_manifest(path: Path) -> list[dict]:
    with path.open("rb") as fh:
        works: list[dict] = tomllib.load(fh)["work"]
    return works


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--only", nargs="*", help="work ids to fetch")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args()
    for work in load_manifest(args.manifest):
        if args.only and work["id"] not in args.only:
            continue
        out = raw_path(args.root, work)
        if out.exists() and not args.force:
            print(f"have  {work['id']}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        data = fetch_work(work)
        out.write_bytes(data)
        print(f"got   {work['id']}  {len(data):,} bytes")


if __name__ == "__main__":
    main()
