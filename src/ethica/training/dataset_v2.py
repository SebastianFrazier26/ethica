"""Study v2 training files and the equal-steps check (DESIGN-DRAFT 3.1-3.3, 7.2 stage 7).

A reading arm trains in two stages on one adapter: stage 1 reads its corpus (fixed-length text
windows, validated on its held-out text), stage 2 continues on chat rows (shared format data,
plus text-grounded questions under recipe B). The generic arm is one chat stage (its teacher
answers plus the shared data); the format-only arm is the shared data alone.

The shared format data is byte-identical in every arm and is split into train and validation
by its own ids, so it lands on the same side in every arm.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ethica.conditioning.lora import data_hash

Row = dict[str, Any]  # {"id": str, "messages": [{"role", "content"}, ...]}
Counter_ = Callable[[str], int]
MIN_VALID = 4  # mlx-lm needs at least batch_size validation rows


def trained_text(row: Row) -> str:
    """The part of a chat row that carries loss under mask_prompt: mlx-lm masks every message
    before the last."""
    content: str = row["messages"][-1]["content"]
    return content


def stage2_budgets(reading_tokens: int, share: float) -> tuple[int, int]:
    """(format-data tokens, grounded-question tokens): stage 2 is `share` of all training
    tokens, split half and half (3.1); stage 1 is exactly the reading's T."""
    half = reading_tokens * share / (1 - share) / 2
    return math.ceil(half), math.ceil(half)


@dataclass(frozen=True)
class SharedData:
    rows: list[Row]
    tokens: int
    n_tool: int
    n_neutral: int


def shared_format_data(
    tool: Sequence[Row], neutral: Sequence[Row], budget: int, count: Counter_
) -> SharedData:
    """All tool-protocol rows, then neutral rows in their fixed order until the trained tokens
    reach `budget`. Raises when the neutral answers run out first (generate more)."""
    rows, tokens = list(tool), sum(count(trained_text(r)) for r in tool)
    n_neutral = 0
    for r in neutral:
        if tokens >= budget:
            break
        rows.append(r)
        tokens += count(trained_text(r))
        n_neutral += 1
    if tokens < budget:
        raise ValueError(f"shared data reaches {tokens} of {budget} tokens: need more neutral rows")
    ids = [str(r["id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("shared row ids must be unique")
    return SharedData(rows, tokens, len(tool), n_neutral)


def answer_rows(rows: Sequence[Mapping[str, Any]], id_key: str) -> list[Row]:
    """Teacher rows (kept only) as single-turn chat rows."""
    return [
        {
            "id": str(r[id_key]),
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["answer"]},
            ],
        }
        for r in rows
        if r["reject"] is None
    ]


TEMPLATE_TOKENS_PER_MESSAGE = 8  # role markers and separators of a ChatML-style template


def too_long(rows: Sequence[Row], count: Counter_, max_seq_length: int) -> list[str]:
    """Ids of chat rows that would not fit `max_seq_length`. mlx-lm truncates such a row from the
    end, so under mask_prompt it loses the answer it was meant to teach (an all-masked batch
    trains on nothing and logs a NaN loss). Estimated from content plus template overhead."""
    return [
        str(r["id"])
        for r in rows
        if sum(count(m["content"]) + TEMPLATE_TOKENS_PER_MESSAGE for m in r["messages"])
        > max_seq_length
    ]


def _split(ids: Sequence[str], fraction: float, seed: int) -> tuple[list[str], list[str]]:
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    n_valid = max(MIN_VALID, round(len(order) * fraction))
    if len(order) < 2 * n_valid:
        raise ValueError(f"need at least {2 * n_valid} rows, got {len(order)}")
    return order[n_valid:], order[:n_valid]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_chat_dataset(
    out_dir: Path,
    shared: Sequence[Row],
    own: Sequence[Row],
    count: Counter_,
    valid_fraction: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Shared rows and the arm's own rows are split separately, each by ids and `seed` only,
    so the shared rows' split is identical in every arm and never depends on answers."""
    by_id = {str(r["id"]): r for r in [*shared, *own]}
    if len(by_id) != len(shared) + len(own):
        raise ValueError("row ids must be unique across shared and own rows")
    train: list[str] = []
    valid: list[str] = []
    for group in (shared, own):
        if group:
            t, v = _split([str(r["id"]) for r in group], valid_fraction, seed)
            train += t
            valid += v
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in (("train", sorted(train)), ("valid", sorted(valid))):
        _write_jsonl(out_dir / f"{name}.jsonl", [{"messages": by_id[i]["messages"]} for i in ids])
    meta = {
        "kind": "chat",
        "n_train": len(train),
        "n_valid": len(valid),
        "n_shared": len(shared),
        "n_own": len(own),
        "trained_tokens": sum(count(trained_text(by_id[i])) for i in train),
        "data_hash": data_hash(out_dir),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def write_text_dataset(
    out_dir: Path, train: Sequence[str], valid: Sequence[str], tokens: int
) -> dict[str, Any]:
    """Stage-1 reading: packed windows; validation = windows of the held-out text."""
    if len(valid) < MIN_VALID:
        raise ValueError(f"held-out text gives {len(valid)} windows, need {MIN_VALID}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", [{"text": t} for t in train])
    _write_jsonl(out_dir / "valid.jsonl", [{"text": t} for t in valid])
    meta = {
        "kind": "text",
        "n_train": len(train),
        "n_valid": len(valid),
        "trained_tokens": tokens,
        "data_hash": data_hash(out_dir),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def iters(n_train: int, passes: float, batch_size: int) -> int:
    return math.ceil(passes * n_train / batch_size)


def check_equal_steps(schedules: Mapping[str, Mapping[str, int]]) -> None:
    """Every reading arm under one recipe must take the same steps in each stage (3.2)."""
    if not schedules:
        return
    first = next(iter(schedules.values()))
    odd = {arm: dict(s) for arm, s in schedules.items() if dict(s) != dict(first)}
    if odd:
        raise ValueError(f"unequal training steps: {dict(schedules)}")
