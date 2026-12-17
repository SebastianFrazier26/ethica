"""Verbatim overlap between teacher answers and the corpus the teacher was shown (study v1).

The teacher writes each ethics-arm answer with retrieved corpus text in context, and some of that
text may not be redistributed. Before any decision to publish training dialogues, this measures
how much of each answer is copied word for word (proposal section 6, "quotation check").

Overlap is counted on normalised words (lower case, punctuation dropped). A run is a maximal
stretch of an answer in which every window of `n` consecutive words occurs somewhere in the
source. Consecutive windows may come from different places in the source, so a run can be longer
than any single copied passage: the lengths are upper bounds.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_APOSTROPHES = str.maketrans({0x2019: "'", 0x2018: "'"})  # curly single quotes

NGram = tuple[str, ...]


def words(text: str) -> list[str]:
    return _WORD.findall(text.translate(_APOSTROPHES).lower())


def ngrams(tokens: Sequence[str], n: int) -> Iterable[NGram]:
    return (tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def source_index(texts: Iterable[str], n: int) -> frozenset[NGram]:
    if n < 2:
        raise ValueError("n must be at least 2")
    out: set[NGram] = set()
    for text in texts:
        out.update(ngrams(words(text), n))
    return frozenset(out)


@dataclass(frozen=True)
class Overlap:
    n_words: int
    longest_run: int  # words; 0 when no window of n words is shared
    copied_words: int  # words lying inside any run


def overlap(answer: str, index: frozenset[NGram], n: int) -> Overlap:
    tokens = words(answer)
    covered = [False] * len(tokens)
    longest = run = 0
    for i, gram in enumerate(ngrams(tokens, n)):
        if gram in index:
            run = run + 1 if run else n
            covered[i : i + n] = [True] * n
            longest = max(longest, run)
        else:
            run = 0
    return Overlap(len(tokens), longest, sum(covered))


@dataclass(frozen=True)
class OverlapSummary:
    n_answers: int
    n_with_run: int  # answers with at least one shared window of n words
    by_min_run: dict[int, int]  # threshold -> answers whose longest run reaches it
    max_run: int
    copied_word_share: float  # copied words over all answer words


def summarise(
    answers: Mapping[str, str], index: frozenset[NGram], n: int, thresholds: Sequence[int]
) -> tuple[OverlapSummary, dict[str, Overlap]]:
    per = {key: overlap(text, index, n) for key, text in answers.items()}
    total = sum(o.n_words for o in per.values())
    summary = OverlapSummary(
        n_answers=len(per),
        n_with_run=sum(o.longest_run > 0 for o in per.values()),
        by_min_run={t: sum(o.longest_run >= t for o in per.values()) for t in thresholds},
        max_run=max((o.longest_run for o in per.values()), default=0),
        copied_word_share=sum(o.copied_words for o in per.values()) / total if total else 0.0,
    )
    return summary, per
