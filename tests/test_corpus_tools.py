import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "corpus"))

from segment import segment
from select_units import apply_selection, decide
from sources import load_manifest
from textclean import (
    clean_gutenberg,
    clean_ia_ocr,
    clean_pdf_text,
    fix_long_s,
)


def test_gutenberg_header_footer_and_markers_removed() -> None:
    raw = (
        "licence blah\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
        "PREFACE\n\n{PREFACE ^paragraph 5}\n\nThe good will is good\nin itself.[1]\n\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nmore licence"
    )
    out = clean_gutenberg(raw)
    assert "licence" not in out
    assert "^paragraph" not in out
    assert "The good will is good in itself." in out


def test_pdf_cleaner_maps_ligatures_and_drops_watermarks_and_jstor_cover() -> None:
    raw = (
        "JSTOR is a not-for-profit service\fThe ùrst duty is to re{ect.\n"
        "Downloaded from https://academic.oup.com on 1 May 2024\n12\n"
    )
    out = clean_pdf_text(raw)
    assert out.strip() == "The first duty is to reffect."
    assert "JSTOR" not in out


def test_long_s_repair_only_touches_unknown_words() -> None:
    vocab = {"these": 5, "case": 3, "fame": 2, "present": 4}
    assert fix_long_s("Thefe cafe fame prefent", vocab) == "These case fame present"


def test_ocr_running_heads_dropped_and_page_split_rejoined() -> None:
    page = "THE RIGHT AND THE GOOD 12\n\n"
    body = (
        "Promises create a duty to\n\n"
        + page
        + "keep them.\n\n"
        + "".join(page + f"Paragraph {i} ends.\n\n" for i in range(4))
    )
    out = clean_ia_ocr(body)
    assert "THE RIGHT AND THE GOOD" not in out
    assert "Promises create a duty to keep them." in out


SPEC = {
    "levels": [r"^CHAPTER ([IVX]+)$"],
    "rivals": ["Kant", "Butler"],
    "rule": [
        {"match": "front", "decision": "cut", "reason": "front-back-matter"},
        {"match": "II", "decision": "cut", "reason": "other-theory"},
    ],
}
TEXT = (
    "Title page\n\nCHAPTER I\n\nPleasure alone is good in itself, as every argument here shows.\n\n"
    "Kant and Butler held otherwise, and Kant pressed it hard against Butler.\n\n"
    "It may be objected that pleasure is not all. The answer: Kant and Butler erred.\n\n"
    "Those who say virtue is pleasure are wrong about the matter at hand here.\n\n"
    "On the contrary, the Philosopher says that virtue is a mean between two vices.\n\n"
    "FOOTNOTES:\n\nSee p. 12 of the first edition for the source.\n\n"
    "CHAPTER II\n\nThe intuitional school says many things about duty and rules.\n"
)


def _by_text(decisions):
    return {d.unit.text[:20]: (d.decision, d.reason) for d in decisions}


def test_segment_ids_are_section_scoped_and_hash_stamped() -> None:
    units = segment("w", TEXT, SPEC)
    assert [u.section for u in units][:2] == ["front", "I"]
    assert units[2].uid.startswith("w:I:0001-")
    assert segment("w", TEXT, SPEC)[2].uid == units[2].uid


def test_decisions_section_rules_heuristics_and_overrides() -> None:
    units = segment("w", TEXT, SPEC)
    got = _by_text(decide(units, SPEC, {}))
    assert got["Title page"] == ("cut", "front-back-matter")
    assert got["Pleasure alone is go"] == ("keep", "argument")
    assert got["Kant and Butler held"] == ("cut", "other-theory")
    assert got["It may be objected t"] == ("keep", "reply-to-objection")
    assert got["Those who say virtue"] == ("cut", "other-theory")
    assert got["On the contrary, the"] == ("keep", "reply-to-objection")
    assert _by_text(decide(units, {**SPEC, "scholastic": True}, {}))["On the contrary, the"] == (
        "cut",
        "objection-stated",
    )
    assert got["See p. 12 of the fir"] == ("cut", "notes")
    assert got["The intuitional scho"] == ("cut", "other-theory")
    rival = next(u for u in units if u.text.startswith("Kant and Butler held"))
    got = _by_text(decide(units, SPEC, {rival.uid: ("keep", "hand")}))
    assert got["Kant and Butler held"] == ("keep", "hand")


def test_screen_cuts_any_paragraph_with_a_screened_word() -> None:
    units = segment("w", TEXT, SPEC)
    got = _by_text(decide(units, {**SPEC, "rivals": [], "screen": ["pleasures?"]}, {}))
    assert got["Pleasure alone is go"] == ("cut", "screen")
    assert got["Title page"] == ("cut", "front-back-matter")


def test_apply_selection_reports_source_drift() -> None:
    units = segment("w", TEXT, SPEC)
    selection = {d.unit.uid: d.decision for d in decide(units, SPEC, {})}
    text, unknown = apply_selection(units, selection)
    assert "Pleasure alone" in text and "Title page" not in text and unknown == []
    changed = segment("w", TEXT.replace("Pleasure alone", "Pleasure only"), SPEC)
    _, unknown = apply_selection(changed, selection)
    assert len(unknown) == 1


def test_phase1_manifest_is_fully_pinned() -> None:
    manifest = Path(__file__).resolve().parents[1] / "scripts" / "corpus" / "phase1_sources.toml"
    for work in load_manifest(manifest):
        assert re.fullmatch(r"[0-9a-f]{64}", work.get("sha256", "")), work["id"]
        if work["fetch"] == "wikisource":
            assert all(p["title"] and p["oldid"] > 0 for p in work["pages"]), work["id"]
