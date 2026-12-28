"""Study v2 reading corpora: held-out split, exact token sizing to T, packing (DESIGN-DRAFT 3.2,
4 B, 7.2 stage 6).

Input is the owner-reviewed selection that `scripts/corpus/build.py apply` writes to the private
corpus folder (`<source>/<corpus>/selected/<work>.txt`, kept paragraphs joined by blank lines);
the section filter itself lives there. Text never enters git: outputs go to the plan's
gitignored `corpus_root`, and `build.json` beside them holds counts and hashes only.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

SOURCE_ENV = "ETHICA_V2_CORPUS_SOURCE"
DEFAULT_SOURCE = Path.home() / "Developer" / "ethica-private-corpus" / "phase1"
SEP = "\n\n"


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...


@dataclass(frozen=True)
class Work:
    id: str
    paragraphs: tuple[str, ...]


@dataclass
class WorkStats:
    paragraphs: int = 0
    heldout_paragraphs: int = 0
    trimmed_paragraphs: int = 0
    words: int = 0
    heldout_words: int = 0
    trimmed_words: int = 0


@dataclass
class Split:
    train: list[Work]
    heldout: list[str]  # contiguous blocks of whole paragraphs, in corpus order
    stats: dict[str, WorkStats] = field(default_factory=dict)


def corpus_source(configured: str | None = None) -> Path:
    """Where the selected texts are: env var, then the plan's value, then the private folder."""
    raw = os.environ.get(SOURCE_ENV) or configured
    return Path(raw).expanduser() if raw else DEFAULT_SOURCE


def read_selected(source: Path, corpus: str, order: Sequence[str] = ()) -> list[Work]:
    """Works of one corpus. `order` (work ids, syllabus order) comes first; files it does not
    name follow sorted, so a new work is never silently dropped."""
    folder = source / corpus / "selected"
    files = {p.stem: p for p in folder.glob("*.txt")}
    if not files:
        raise FileNotFoundError(f"no selected texts in {folder}")
    ids = [w for w in order if w in files] + sorted(set(files) - set(order))
    works = []
    for wid in ids:
        paras = [p.strip() for p in files[wid].read_text(encoding="utf-8").split(SEP)]
        works.append(Work(wid, tuple(p for p in paras if p)))
    return works


def split_heldout(works: Sequence[Work], share: float, block_words: int) -> Split:
    """Hold out every k-th block (k = 1/share) of consecutive paragraphs, counted over the whole
    corpus so the held-out text is spread over every part of the syllabus rather than taken from
    one end. Blocks are whole paragraphs inside one work, so a held-out passage reads as prose.
    The split depends only on the corpus, never on a training seed: every model is scored on the
    same held-out text."""
    if not 0 <= share < 0.5:
        raise ValueError("share must be in [0, 0.5)")
    stride = round(1 / share) if share else 0
    train: list[Work] = []
    heldout: list[str] = []
    stats: dict[str, WorkStats] = {}
    block_no = 0
    for w in works:
        st = stats[w.id] = WorkStats(paragraphs=len(w.paragraphs))
        kept: list[str] = []
        block: list[str] = []
        words = 0
        for i, p in enumerate(w.paragraphs):
            block.append(p)
            words += len(p.split())
            if words < block_words and i < len(w.paragraphs) - 1:
                continue
            n = sum(len(b.split()) for b in block)
            st.words += n
            if stride and block_no % stride == stride // 2:
                heldout.append(SEP.join(block))
                st.heldout_paragraphs += len(block)
                st.heldout_words += n
            else:
                kept.extend(block)
            block_no += 1
            block, words = [], 0
        train.append(Work(w.id, tuple(kept)))
    return Split(train, heldout, stats)


def join(works: Sequence[Work]) -> str:
    return SEP.join(p for w in works for p in w.paragraphs)


def count_tokens(works: Sequence[Work], tok: Tokenizer) -> int:
    return len(tok.encode(join(works)))


@dataclass(frozen=True)
class Sized:
    text: str
    tokens: list[int]
    trimmed: dict[str, tuple[int, int]]  # work -> (paragraphs, words) dropped from its end


def size_to_tokens(works: Sequence[Work], target: int, tok: Tokenizer) -> Sized:
    """Cut the reading to exactly `target` tokens. Every work gives up the same share of its own
    length, from its end, by whole paragraphs; the last few tokens over `target` are then cut
    from the end of the stream. Nothing is repeated to fill a short corpus (3.2): that is an
    error."""
    stream = len(tok.encode(join(works)))
    if stream < target:
        raise ValueError(f"corpus has {stream} tokens, fewer than T = {target}")
    sep = len(tok.encode(SEP))
    per_para = [[len(tok.encode(p)) + sep for p in w.paragraphs] for w in works]
    total = sum(map(sum, per_para))
    frac = target / total
    keep = []
    for counts in per_para:
        goal, acc, n = frac * sum(counts), 0, 0
        while n < len(counts) and acc < goal:
            acc += counts[n]
            n += 1
        keep.append(n)
    while True:
        cut = [Work(w.id, w.paragraphs[:n]) for w, n in zip(works, keep, strict=True)]
        tokens = tok.encode(join(cut))
        if len(tokens) >= target:
            break
        # joins can merge across paragraph breaks; top up one paragraph where most is left
        room = [len(w.paragraphs) - n for w, n in zip(works, keep, strict=True)]
        if not any(room):
            raise ValueError(f"corpus joins to {len(tokens)} tokens, fewer than T = {target}")
        keep[room.index(max(room))] += 1
    tokens = tokens[:target]
    trimmed = {
        w.id: (len(w.paragraphs) - n, sum(len(p.split()) for p in w.paragraphs[n:]))
        for w, n in zip(works, keep, strict=True)
    }
    return Sized(tok.decode(tokens), tokens, trimmed)


def pack(tokens: Sequence[int], window: int, tok: Tokenizer) -> list[str]:
    """Fixed-length windows of `window` tokens (the last may be shorter), decoded to text.

    mlx-lm's text format re-tokenises each row and appends EOS, so `window` is
    max_seq_length - 1; re-encoding a decoded window can differ from it by a token at the
    edges, which `window_drift` reports."""
    if window <= 0:
        raise ValueError("window must be positive")
    return [tok.decode(list(tokens[i : i + window])) for i in range(0, len(tokens), window)]


def window_drift(windows: Sequence[str], window: int, tok: Tokenizer) -> int:
    """Largest re-encoded window length minus `window` (0 or less is clean)."""
    return max((len(tok.encode(w)) for w in windows), default=0) - window


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BuiltCorpus:
    corpus: str
    reading_tokens: int
    train_text: str
    train_tokens: list[int]
    heldout_text: str


def write_built(out_dir: Path, built: BuiltCorpus, meta: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.txt").write_text(built.train_text, encoding="utf-8")
    (out_dir / "heldout.txt").write_text(built.heldout_text, encoding="utf-8")
    meta = {
        **meta,
        "train_sha256": sha256(built.train_text),
        "heldout_sha256": sha256(built.heldout_text),
    }
    (out_dir / "build.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return out_dir


def build_corpus(
    corpus: str,
    split: Split,
    target: int,
    tok: Tokenizer,
) -> tuple[BuiltCorpus, dict[str, Any]]:
    sized = size_to_tokens(split.train, target, tok)
    heldout_text = SEP.join(split.heldout)
    works = {}
    for wid, st in split.stats.items():
        tp, tw = sized.trimmed.get(wid, (0, 0))
        st.trimmed_paragraphs, st.trimmed_words = tp, tw
        works[wid] = st.__dict__
    meta = {
        "corpus": corpus,
        "reading_tokens": target,
        "train_words": len(sized.text.split()),
        "heldout_blocks": len(split.heldout),
        "heldout_words": len(heldout_text.split()),
        "heldout_tokens": len(tok.encode(heldout_text)),
        "works": works,
    }
    return BuiltCorpus(corpus, target, sized.text, sized.tokens, heldout_text), meta
