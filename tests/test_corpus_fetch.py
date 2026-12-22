import hashlib
import json
import re
import sys
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "corpus"))

import fetch

CORPUS = Path(fetch.__file__).parent
BODY = b"synthetic text\n"


def _work(**extra: object) -> dict:
    return {"id": "w", "arm": "virtue", "fetch": "gutenberg", "pg_id": 1, **extra}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    urls: list[str] = []

    def fake_get(url: str) -> bytes:
        urls.append(url)
        return BODY

    monkeypatch.setattr(fetch, "_get", fake_get)
    return urls


def test_download_matching_pin_is_written_then_reverified(tmp_path, served) -> None:
    work = _work(sha256=_sha(BODY))
    assert fetch.sync_work(work, tmp_path).startswith("got")
    assert fetch.sync_work(work, tmp_path).startswith("have")
    assert len(served) == 1


def test_altered_file_on_disk_fails(tmp_path, served) -> None:
    work = _work(sha256=_sha(BODY))
    fetch.sync_work(work, tmp_path)
    fetch.raw_path(tmp_path, work).write_bytes(b"edited")
    with pytest.raises(fetch.VerificationError, match="mismatch"):
        fetch.sync_work(work, tmp_path)


def test_mismatched_download_never_replaces_the_file(tmp_path, served) -> None:
    work = _work(sha256=_sha(b"original"))
    out = fetch.raw_path(tmp_path, work)
    out.parent.mkdir(parents=True)
    out.write_bytes(b"original")
    with pytest.raises(fetch.VerificationError, match="mismatch"):
        fetch.sync_work(work, tmp_path, force=True)
    assert out.read_bytes() == b"original"


def test_unpinned_work_fails_and_reports_the_digest(tmp_path, served) -> None:
    with pytest.raises(fetch.VerificationError, match=_sha(BODY)):
        fetch.sync_work(_work(), tmp_path)
    assert fetch.raw_path(tmp_path, _work()).read_bytes() == BODY


def test_wikisource_requests_the_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    def fake_get(url: str) -> bytes:
        urls.append(url)
        return json.dumps({"parse": {"text": {"*": "<p>x</p>"}}}).encode()

    monkeypatch.setattr(fetch, "_get", fake_get)
    work = _work(fetch="wikisource", pages=[{"title": "T/One", "oldid": 42}])
    data = fetch.fetch_work(work)
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query)
    assert query["oldid"] == ["42"]
    assert "page" not in query
    assert data.decode() == "<!-- WS-PAGE: T/One -->\n<p>x</p>"


def test_wikisource_digest_ignores_render_stamps_only() -> None:
    work = _work(fetch="wikisource")

    def page(stamp: str, text: str = "x", title: str = "T") -> bytes:
        return f"<!-- WS-PAGE: {title} -->\n<p>{text}</p>\n<!-- \nRender {stamp}\n -->".encode()

    assert fetch.digest(work, page("a")) == fetch.digest(work, page("b"))
    assert fetch.digest(work, page("a")) != fetch.digest(work, page("a", text="y"))
    assert fetch.digest(work, page("a")) != fetch.digest(work, page("a", title="U"))


def test_main_reports_every_failure_and_exits_nonzero(
    tmp_path, served, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "m.toml"
    manifest.write_text(
        "".join(
            f'[[work]]\nid = "{i}"\narm = "virtue"\nfetch = "gutenberg"\npg_id = 1\n'
            f'sha256 = "{"0" * 64}"\n'
            for i in ("first", "second")
        )
    )
    monkeypatch.setattr(sys, "argv", ["fetch.py", str(manifest), "--root", str(tmp_path)])
    with pytest.raises(SystemExit, match="2 work"):
        fetch.main()
    err = capsys.readouterr().err
    assert "first" in err and "second" in err


def test_phase1_manifest_is_fully_pinned() -> None:
    for work in fetch.load_manifest(CORPUS / "phase1_sources.toml"):
        assert re.fullmatch(r"[0-9a-f]{64}", work.get("sha256", "")), work["id"]
        if work["fetch"] == "wikisource":
            assert all(p["title"] and p["oldid"] > 0 for p in work["pages"]), work["id"]
