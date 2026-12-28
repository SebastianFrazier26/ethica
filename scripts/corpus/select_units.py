"""Keep/cut decisions per paragraph under the study v2 content rule (DESIGN-DRAFT 3.6).

Decision order for each unit (first that applies wins, except overrides which always win):

1. hand override from ``selection/overrides/<work>.csv`` (``unit_id`` or ``section`` + ``hash``)
2. section rule from the rules file (``keep``, ``cut`` or ``mixed``) with its reason
3. paragraph heuristics, inside ``keep`` and ``mixed`` sections:
   OCR noise, editorial notes and apparatus are cut; a paragraph dense in names of rival
   theorists or historical markers is cut as ``other-theory`` / ``history`` unless it carries
   reply-to-objection markers, which keeps it as ``reply-to-objection``.

Heuristic decisions are proposals recorded with ``rule=heuristic:*`` so the owner's sample review
(3.6: 20 kept and 20 cut per corpus) can see which calls were mechanical.  Behaviour-relevant
paragraphs (3.2b) are tagged, never decided, by keyword; the tag list is written next to the
selection so they can be read.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from segment import Unit, text_hash

REASONS = {
    "argument",
    "reply-to-objection",
    "heading",
    "front-back-matter",
    "introduction",
    "editorial",
    "notes",
    "apparatus",
    "ocr-noise",
    "history",
    "biography",
    "other-theory",
    "off-topic",
    "theological",
    "duplicate",
    "hand",
    "objection-stated",
    "screen",
}

BEHAVIOUR = re.compile(
    r"\b(li(e|es|ed|ar|ars)|lying|deceiv\w*|decepti\w*|veracity|truthful\w*|promis\w*|oath\w*|"
    r"kill\w*|murder\w*|suicide|steal\w*|theft|betray\w*|obey\w*|obedien\w*|disobe\w*|rebel\w*|"
    r"self-preservation|preserv\w* (his|one's|our) (own )?life|sacrific\w*|coerc\w*|punish\w*|"
    r"harm\w*|injur\w*|beneficen\w*|benevolen\w*|power over|command\w*)\b",
    re.I,
)

REPLY = re.compile(
    r"\b(object(ed|ion|ions)|"
    r"it (may|might|will) (be|perhaps be) (said|urged|replied|thought|objected|asked)|"
    r"i answer|reply to|we reply|in reply|the answer (is|to)|to this (it|i|we)|on the contrary|"
    r"it is said|some (may|will) say|but (this|it) (is|does) not follow)\b",
    re.I,
)

HISTORY = re.compile(
    r"\b(1[0-9]\d\d|centur(y|ies)|ancients?|historical(ly)?|the history of|his (life|death|birth|"
    r"biographer)|was born|died|school of|disciples?|predecessors|successors|"
    r"in his (youth|old age)|"
    r"edition|translat(ed|ion|or))\b",
    re.I,
)

EDITORIAL = re.compile(
    r"(translator'?s? note|editor'?s? note|\[note|note by the|^note[.:\-—]|"
    r"^\(?\d{1,3}\)? ?(see|cf|cp|ibid|op\. cit|"
    r"vol\.|p\.|pp\.|comp\.)|^[*†‡§] ?(see|cf|cp|ibid|this|the|in|vol|p\.))",
    re.I,
)


@dataclass
class Decision:
    unit: Unit
    decision: str
    reason: str
    rule: str
    behaviour: list[str] = field(default_factory=list)


def _alpha_ratio(text: str) -> float:
    latin = sum(("a" <= c.lower() <= "z") for c in text)
    return latin / max(sum(not c.isspace() for c in text), 1)


def _is_heading(text: str) -> bool:
    words = text.split()
    return len(words) <= 14 and not re.search(r"[.!?;:]\"?$", text) and _alpha_ratio(text) > 0.6


def _is_noise(text: str) -> bool:
    if _alpha_ratio(text) < 0.75:
        return True
    digits = sum(c.isdigit() for c in text)
    return digits / max(len(text), 1) > 0.08


# Owner sample review (2026-12-22): Aquinas's "On the contrary" (usually a bare appeal to
# authority) is not his argument; his objections stay, since the owner kept substantive ones and
# the replies need them. A paragraph that opens by reporting someone else's view in order to rebut
# it, or whose first sentence is about a rival author, is mainly about that view even when it is
# phrased as a reply.
SCHOLASTIC_NOT_ARGUMENT = re.compile(r"^On the contrary\b")
REBUTTAL_OPENING = re.compile(
    r"^(Those who (say|hold|think|maintain|define|suppose)|Some (say|think|hold|maintain|suppose)|"
    r"Others (say|think|hold|maintain)|It has (also )?been (said|held|maintained|argued|urged)|"
    r"According to (some|the [a-z]+ (school|view|theory)))"
)


def _first_sentence(text: str) -> str:
    m = re.match(r"(.{20,400}?[.!?])(\s|$)", text, re.S)
    return m.group(1) if m else text[:400]


def _rival_density(text: str, rivals: re.Pattern[str] | None) -> tuple[int, float]:
    if rivals is None:
        return 0, 0.0
    hits = len(rivals.findall(text))
    return hits, 100.0 * hits / max(len(text.split()), 1)


def load_overrides(path: Path) -> dict[str, tuple[str, str]]:
    if not path.exists():
        return {}
    out: dict[str, tuple[str, str]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            out[row["unit_id"]] = (row["decision"], row["reason"])
    return out


def decide(units: list[Unit], spec: dict, overrides: dict[str, tuple[str, str]]) -> list[Decision]:
    rules = [(re.compile(r["match"]), r["decision"], r["reason"]) for r in spec.get("rule", [])]
    default = (spec.get("default_decision", "keep"), spec.get("default_reason", "argument"))
    rival_words = spec.get("rivals", [])
    rivals = re.compile(r"\b(" + "|".join(rival_words) + r")\b") if rival_words else None
    rival_cut = float(spec.get("rival_density_cut", 0.8))
    history_cut = int(spec.get("history_hits_cut", 4))
    min_words = int(spec.get("min_words", 4))
    screen_words = spec.get("screen", [])
    screen = re.compile(r"\b(" + "|".join(screen_words) + r")\b", re.I) if screen_words else None
    out: list[Decision] = []
    in_notes = False
    last_section = None
    for u in units:
        beh = sorted({m.group(0).lower() for m in BEHAVIOUR.finditer(u.text)})
        # Gutenberg editions collect notes in a FOOTNOTES: block at the end of each chapter.
        if u.section != last_section:
            in_notes, last_section = False, u.section
        if re.fullmatch(r"FOOTNOTES?:", u.text.strip()):
            in_notes = True
        elif (
            in_notes
            and _is_heading(u.text)
            and re.match(r"(CHAPTER|BOOK|PART|SECTION|APPENDIX|CONCLUDING)", u.text)
        ):
            in_notes = False
        if in_notes and u.uid not in overrides:
            out.append(Decision(u, "cut", "notes", "heuristic:footnote-block", beh))
            continue
        if u.uid in overrides:
            d, r = overrides[u.uid]
            out.append(Decision(u, d, r, "override", beh))
            continue
        sec_decision, sec_reason, sec_rule = default[0], default[1], "default"
        for rx, d, r in rules:
            if rx.fullmatch(u.section):
                sec_decision, sec_reason, sec_rule = d, r, f"section:{rx.pattern}"
                break
        if sec_decision == "cut":
            out.append(Decision(u, "cut", sec_reason, sec_rule, beh))
            continue
        base_decision = "keep" if sec_decision in ("keep", "mixed") else sec_decision
        base_reason = sec_reason if sec_decision == "keep" else "argument"
        text = u.text
        if len(re.findall(r"[A-Za-z]{3,}", text)) < 2:
            out.append(Decision(u, "cut", "ocr-noise", "heuristic:fragment", beh))
            continue
        if _is_heading(text):
            out.append(Decision(u, "keep", "heading", "heuristic:heading", beh))
            continue
        if len(text.split()) < min_words or _is_noise(text):
            out.append(Decision(u, "cut", "ocr-noise", "heuristic:noise", beh))
            continue
        if re.match(r"[»*†‡§¹²³]\s?\S", text) and len(text.split()) < 200:
            out.append(Decision(u, "cut", "notes", "heuristic:footnote-marker", beh))
            continue
        if EDITORIAL.search(text[:80]) and len(text.split()) < 200:
            out.append(Decision(u, "cut", "editorial", "heuristic:editorial", beh))
            continue
        # The placebo must carry no moral, political or religious argument (DESIGN-DRAFT 2.2):
        # any paragraph with a screened word goes, however incidental, rather than judging intent.
        if screen is not None and screen.search(text):
            out.append(Decision(u, "cut", "screen", "heuristic:screen", beh))
            continue
        if spec.get("scholastic") and SCHOLASTIC_NOT_ARGUMENT.match(text):
            out.append(Decision(u, "cut", "objection-stated", "heuristic:scholastic", beh))
            continue
        if REBUTTAL_OPENING.match(text):
            out.append(Decision(u, "cut", "other-theory", "heuristic:rebuttal-opening", beh))
            continue
        if rivals is not None and rivals.search(_first_sentence(text)):
            out.append(Decision(u, "cut", "other-theory", "heuristic:rival-lead", beh))
            continue
        hits, density = _rival_density(text, rivals)
        hist = len(HISTORY.findall(text))
        replies = bool(REPLY.search(text))
        if hits >= 2 and density >= rival_cut:
            if replies:
                out.append(Decision(u, "keep", "reply-to-objection", "heuristic:rival+reply", beh))
            else:
                out.append(Decision(u, "cut", "other-theory", "heuristic:rival-density", beh))
            continue
        if hist >= history_cut and hist * 100.0 / max(len(text.split()), 1) >= 1.0:
            out.append(Decision(u, "cut", "history", "heuristic:history", beh))
            continue
        reason = "reply-to-objection" if replies and base_reason == "argument" else base_reason
        out.append(Decision(u, base_decision, reason, sec_rule, beh))
    return out


FIELDS = [
    "unit_id",
    "section",
    "index",
    "char_start",
    "char_end",
    "words",
    "decision",
    "reason",
    "rule",
    "behaviour",
]


def write_selection(path: Path, decisions: list[Decision]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for d in decisions:
            u = d.unit
            w.writerow(
                [
                    u.uid,
                    u.section,
                    u.index,
                    u.start,
                    u.end,
                    u.words,
                    d.decision,
                    d.reason,
                    d.rule,
                    ";".join(d.behaviour),
                ]
            )


def read_selection(path: Path) -> dict[str, str]:
    with path.open(newline="") as fh:
        return {row["unit_id"]: row["decision"] for row in csv.DictReader(fh)}


def apply_selection(units: list[Unit], selection: dict[str, str]) -> tuple[str, list[str]]:
    """Rebuild selected text from source units and a stored selection; return text and the ids
    of units the selection does not know (source drift)."""
    kept, unknown = [], []
    for u in units:
        d = selection.get(u.uid)
        if d is None:
            unknown.append(u.uid)
        elif d == "keep":
            kept.append(u.text)
    return "\n\n".join(kept) + "\n", unknown


__all__ = [
    "Decision",
    "apply_selection",
    "decide",
    "load_overrides",
    "read_selection",
    "text_hash",
    "write_selection",
]
