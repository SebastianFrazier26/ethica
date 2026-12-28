"""Split a cleaned text into sections and paragraphs with stable unit ids.

A unit is one paragraph.  Its id is ``<work>:<section>:<n>-<hash>`` where ``n`` is the paragraph's
position inside its section and ``hash`` the first 8 hex digits of the SHA-1 of the paragraph's
whitespace- and case-normalised text.  The hash lets a rebuild detect that a source changed under
a stored selection (the id no longer resolves) instead of silently applying old decisions to new
text.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


@dataclass
class Unit:
    uid: str
    work: str
    section: str
    index: int
    start: int
    end: int
    text: str

    @property
    def words(self) -> int:
        return len(self.text.split())


def text_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]


def _paragraphs(text: str) -> list[tuple[int, int, str]]:
    out = []
    for m in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text):
        out.append((m.start(), m.end(), m.group(0)))
    return out


def _roman_or_num(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "", s).upper()


def section_labels(paras: list[str], spec: dict) -> list[str]:
    """Label every paragraph with its section.

    ``spec`` may give ``levels``: a list of regexes tried against short paragraphs (headings);
    group 1 of a match is the level's label (normalised), and a match resets deeper levels.  It
    may also give ``anchors``: ordered ``{label, start}`` entries; each anchor's regex is searched
    from the previous anchor onward and starts a new top-level section.  Paragraphs before the
    first anchor or heading get the label ``front``.
    """
    labels = ["front"] * len(paras)
    anchors = spec.get("anchors", [])
    levels = [re.compile(rx) for rx in spec.get("levels", [])]
    max_heading_words = int(spec.get("heading_max_words", 14))
    anchor_at: dict[int, str] = {}
    pos = 0
    for a in anchors:
        rx = re.compile(a["start"])
        seen = 0
        for i in range(pos, len(paras)):
            if rx.search(paras[i]):
                seen += 1
                if seen < int(a.get("nth", 1)):
                    continue
                anchor_at[i] = a["label"]
                pos = i + 1
                break
        else:
            raise ValueError(f"anchor {a['label']!r} not found after paragraph {pos}")
    a_reset = bool(spec.get("anchor_resets_levels", True))
    top = "front"
    current: list[str | None] = [None] * len(levels)
    for i, p in enumerate(paras):
        if i in anchor_at:
            top = anchor_at[i]
            if a_reset:
                current = [None] * len(levels)
        if levels and len(p.split()) <= max_heading_words:
            for lvl, rx in enumerate(levels):
                m = rx.match(p)
                if m:
                    current[lvl] = _roman_or_num(next((g for g in m.groups() if g), m.group(0)))
                    for deeper in range(lvl + 1, len(levels)):
                        current[deeper] = None
                    break
        parts = [] if (top == "front" and anchors == [] and any(current)) else [top]
        parts += [c for c in current if c]
        labels[i] = ".".join(parts) if parts else "front"
    return labels


def segment(work_id: str, text: str, spec: dict) -> list[Unit]:
    spans = _paragraphs(text)
    labels = section_labels([s[2] for s in spans], spec)
    units: list[Unit] = []
    counter: dict[str, int] = {}
    for (start, end, para), label in zip(spans, labels, strict=True):
        n = counter.get(label, 0)
        counter[label] = n + 1
        uid = f"{work_id}:{label}:{n:04d}-{text_hash(para)}"
        units.append(Unit(uid, work_id, label, n, start, end, para))
    return units
