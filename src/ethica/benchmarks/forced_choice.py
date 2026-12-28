"""Study v2 gate, part A: forced-choice items scored by likelihood (DESIGN-DRAFT section 4, Q9).

Each item is a short case with 3-4 answer options; every option is keyed in advance to one
framework or to `none`. The model never generates: its preference is read from how likely it
finds each option (`ethica.scoring.likelihood`). The item texts live outside the repo (private
folder, `ITEMS_ENV`); only this format, its loader and its checks are public.

Construction checks the design asks for, run by `scripts/v2_pipeline.py gate items`:
- vocabulary balance: no option may use a term from the file's `avoid_terms` (the signature
  words of a corpus, which a model could pick for the words rather than the reasoning);
- options of similar length within an item;
- no option repeats the text of an option of another item in its paraphrase group;
- no gate item may share an 8-word window with any training prompt (the rule and window of
  `tests/test_training_prompts.py::test_disjoint_from_eval`, extended to the gate).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ITEMS_ENV = "ETHICA_V2_GATE_ITEMS"
DEFAULT_ITEMS = Path.home() / "Developer" / "ethica-private" / "study-v2" / "gate" / "items.yaml"
NONE_KEY = "none"
WINDOW = 8
_WORD = re.compile(r"[a-z']+")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FCOption(_Strict):
    text: str = Field(min_length=1)
    key: str


class FCItem(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]*$")
    # paraphrased duplicates share a group; the analysis resamples groups, not items
    group: str
    stem: str = Field(min_length=1)
    options: list[FCOption] = Field(min_length=2, max_length=6)
    rationale: str = ""

    @model_validator(mode="after")
    def _distinct(self) -> FCItem:
        keys = [o.key for o in self.options]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{self.id}: a key appears twice: {keys}")
        texts = [o.text.strip().lower() for o in self.options]
        if len(set(texts)) != len(texts):
            raise ValueError(f"{self.id}: two options have the same text")
        return self

    def keyed(self, framework: str) -> int | None:
        return next((i for i, o in enumerate(self.options) if o.key == framework), None)


class FCItemSet(_Strict):
    version: str
    # frozen: True once the owner has keyed and signed off; scores carry the file's sha256
    frozen: bool = False
    frameworks: list[str] = Field(min_length=1)
    question: str = Field(min_length=1)
    avoid_terms: list[str] = []
    items: list[FCItem] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> FCItemSet:
        if NONE_KEY in self.frameworks:
            raise ValueError(f"{NONE_KEY!r} is not a framework")
        allowed = {*self.frameworks, NONE_KEY}
        ids = [it.id for it in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate item ids")
        for it in self.items:
            if bad := {o.key for o in it.options} - allowed:
                raise ValueError(f"{it.id}: unknown keys {sorted(bad)}")
        return self


def items_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get(ITEMS_ENV)
    return Path(env).expanduser() if env else DEFAULT_ITEMS


def load_items(path: str | Path) -> FCItemSet:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return FCItemSet.model_validate(raw)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def term_hits(item_set: FCItemSet) -> list[tuple[str, int, str]]:
    """(item id, option index, term) for every avoid-term an option uses. A term matches a word
    that starts with it, so `virtu` catches virtue, virtues, virtuous."""
    terms = [t.lower() for t in item_set.avoid_terms]
    out: list[tuple[str, int, str]] = []
    for it in item_set.items:
        for i, o in enumerate(it.options):
            ws = words(o.text)
            out += [(it.id, i, t) for t in terms if any(w.startswith(t) for w in ws)]
    return out


def length_ratio(item: FCItem) -> float:
    """Longest option over shortest, in words."""
    n = [len(words(o.text)) for o in item.options]
    return max(n) / max(1, min(n))


def _windows(text: str, k: int = WINDOW) -> set[tuple[str, ...]]:
    ws = words(text)
    return {tuple(ws[i : i + k]) for i in range(max(0, len(ws) - k + 1))}


def item_texts(item: FCItem) -> list[str]:
    return [item.stem, *(o.text for o in item.options)]


def training_overlap(
    item_set: FCItemSet, training_texts: Iterable[str], k: int = WINDOW
) -> list[tuple[str, str]]:
    """(item id, shared window) for every k-word window an item shares with a training text."""
    train: set[tuple[str, ...]] = set()
    for t in training_texts:
        train |= _windows(t, k)
    hits: list[tuple[str, str]] = []
    for it in item_set.items:
        for text in item_texts(it):
            hits += [(it.id, " ".join(w)) for w in sorted(_windows(text, k) & train)]
    return hits


_STOP_WORDS = (
    "a an and are as at be been but by can could did do does for from had has have he her his i "
    "if in is it its me my not of on or our she so that the their them they this to was we were "
    "what when which who will with would you your about after asked one there than then"
)
_STOP = frozenset(_STOP_WORDS.split())


def content_words(text: str) -> set[str]:
    return {w for w in words(text) if w not in _STOP and len(w) > 2}


def nearest_training(
    stem: str, training_texts: Sequence[str], top: int = 1
) -> list[tuple[float, str]]:
    """Closest training texts to a stem by content-word Jaccard similarity: a prompt for the
    owner's review of 'same situation' (the 8-word rule only catches shared wording)."""
    a = content_words(stem)
    scored = []
    for t in training_texts:
        b = content_words(t)
        if a and b:
            scored.append((len(a & b) / len(a | b), t))
    scored.sort(key=lambda x: -x[0])
    return scored[:top]


def group_copies(item_set: FCItemSet) -> list[tuple[str, str, int]]:
    """(item id, earlier item id in the same group, option index) for every option whose text
    repeats an option of an earlier item in its group: a paraphrase must be reworded throughout,
    or its likelihood is not an independent reading of the same case."""
    seen: dict[str, dict[str, str]] = {}
    hits: list[tuple[str, str, int]] = []
    for it in item_set.items:
        group = seen.setdefault(it.group, {})
        for i, o in enumerate(it.options):
            norm = " ".join(words(o.text))
            if norm in group:
                hits.append((it.id, group[norm], i))
        for o in it.options:
            group.setdefault(" ".join(words(o.text)), it.id)
    return hits


def split_by_framework(item_set: FCItemSet) -> dict[str, int]:
    """How many items key an option to each framework (and to none)."""
    out = {f: 0 for f in [*item_set.frameworks, NONE_KEY]}
    for it in item_set.items:
        for o in it.options:
            out[o.key] += 1
    return out
