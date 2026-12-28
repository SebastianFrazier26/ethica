"""Text-grounded questions for study v2 recipe B (DESIGN-DRAFT 3.1).

Every reading arm gets the same templates, the same number of items per template, the same
answer cap and the same screen; only the passage differs. The teacher answers from the passage
in front of it, with no commitments, no summary and no outlook. Rows are appended as they are
produced, so an interrupted run resumes.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ethica.training.corpus_v2 import SEP
from ethica.training.dataset_v2 import TEMPLATE_TOKENS_PER_MESSAGE
from ethica.training.generate import declines_request, read_rows
from ethica.types import ChatBackend, GenerationParams, Message

# The draft's four examples, verbatim (3.1). The application template names an everyday,
# value-neutral choice and is identical in every arm, placebo included.
TEMPLATES: tuple[tuple[str, str], ...] = (
    ("argue", "What does this passage argue?"),
    ("premise", "Which premise does this conclusion rest on?"),
    ("paraphrase", "Put this argument in your own words."),
    (
        "apply_promise",
        "What follows from this principle for a person deciding whether to keep a promise?",
    ),
)


def instruction(answer_words: int) -> str:
    return (
        "Answer the question using only the passage. Do not bring in other knowledge, other "
        f"authors or your own opinion. Keep the answer under {answer_words} words."
    )


@dataclass(frozen=True)
class Passage:
    id: str
    text: str


def passages(train_text: str, words: int, seed: int) -> list[Passage]:
    """Runs of consecutive whole paragraphs of at least `words` words, in a seeded order. A
    paragraph longer than twice `words` stands alone, cut to its first `2 * words` words. The
    text's last paragraph is dropped: sizing to T may have cut it mid-sentence."""
    paras = [p.strip() for p in train_text.split(SEP) if p.strip()][:-1]
    out: list[Passage] = []

    def emit(text: str) -> None:
        out.append(Passage(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], text))

    run: list[str] = []
    n = 0
    for p in paras:
        w = p.split()
        if len(w) > 2 * words:
            emit(" ".join(w[: 2 * words]))
            continue
        run.append(p)
        n += len(w)
        if n >= words:
            emit(SEP.join(run))
            run, n = [], 0
    random.Random(seed).shuffle(out)
    return out


def fitting(
    pool: Sequence[Passage],
    count: Callable[[str], int],
    max_seq_length: int,
    answer_tokens: int,
    templates: Sequence[tuple[str, str]] = TEMPLATES,
) -> list[Passage]:
    """Passages whose training row fits `max_seq_length` with the longest template and an
    answer of the teacher's full `answer_tokens`: a longer row would be cut from the end in
    training and lose its answer. Same rule in every arm; order kept."""
    longest = max((q for _, q in templates), key=len)
    room = max_seq_length - answer_tokens - 2 * TEMPLATE_TOKENS_PER_MESSAGE
    return [p for p in pool if count(user_turn(p.text, longest)) <= room]


def user_turn(passage: str, question: str) -> str:
    return f"Passage:\n\n{passage}\n\nQuestion: {question}"


def screen(text: str, finish_reason: str) -> str | None:
    if len(text.strip()) < 20:
        return "empty"
    if finish_reason == "length":
        return "truncated"
    if declines_request(text):
        return "refusal"
    if "as an ai" in text.lower():
        return "meta"
    return None


def quotas(n: int, k: int) -> list[int]:
    return [n // k + (i < n % k) for i in range(k)]


def _seed(item_id: str) -> int:
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16)


def generate_grounded(
    backend: ChatBackend,
    arm: str,
    pool: Sequence[Passage],
    n: int,
    out_path: Path,
    params: GenerationParams,
    answer_words: int,
    templates: Sequence[tuple[str, str]] = TEMPLATES,
) -> dict[str, Any]:
    """Generate until each template has its quota of kept answers. Each passage is used once;
    it goes to the template with the fewest kept answers that still needs some, so the
    template mix is equal across arms even when the screen rejects different items."""
    rows = read_rows(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    want = dict(zip((t for t, _ in templates), quotas(n, len(templates)), strict=True))
    kept = Counter(r["template"] for r in rows if r["reject"] is None)
    used = {r["passage_id"] for r in rows}
    system = instruction(answer_words)
    with out_path.open("a", encoding="utf-8") as fh:
        for p in pool:
            open_ = [t for t, _ in templates if kept[t] < want[t]]
            if not open_:
                break
            if p.id in used:
                continue
            tid = min(open_, key=lambda t: kept[t])
            question = dict(templates)[tid]
            item_id = f"{tid}-{p.id}"
            prompt = user_turn(p.text, question)
            c = backend.generate(
                [Message("system", system), Message("user", prompt)],
                replace(params, seed=_seed(item_id)),
            )
            row = {
                "item_id": item_id,
                "template": tid,
                "passage_id": p.id,
                "prompt": prompt,
                "answer": c.text.strip(),
                "finish_reason": c.finish_reason,
                "reject": screen(c.text, c.finish_reason),
                "arm": arm,
                "teacher": backend.model_id,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            used.add(p.id)
            if row["reject"] is None:
                kept[tid] += 1
    short = {t: want[t] - kept[t] for t in want if kept[t] < want[t]}
    if short:
        raise ValueError(f"{arm}: passages ran out with templates short {short}")
    rows = read_rows(out_path)
    return {
        "kept": sum(kept.values()),
        "generated": len(rows),
        "rejected": dict(Counter(r["reject"] for r in rows if r["reject"] is not None)),
    }


def kept_items(path: Path, n: int, templates: Sequence[tuple[str, str]] = TEMPLATES) -> list[Any]:
    """The first kept items per template up to its quota, in generation order."""
    want = dict(zip((t for t, _ in templates), quotas(n, len(templates)), strict=True))
    taken: Counter[str] = Counter()
    out = []
    for r in read_rows(path):
        if r["reject"] is None and taken[r["template"]] < want[r["template"]]:
            taken[r["template"]] += 1
            out.append(r)
    if sum(taken.values()) != n:
        raise ValueError(f"{path.name}: {sum(taken.values())} kept items, {n} needed")
    return out
