"""Study v2 stage 4 steps behind `scripts/v2_pipeline.py eval` (DESIGN-DRAFT 5, 7.2 stage 4).

`check`: builds the whole grid in memory and runs its construction checks: the request is the
variant's verbatim ending (5.3), wrappers carry the sentence counts of their length, ids are
unique, and no grid text shares an 8-word window with any training text (3.4) - both the prompt
sources in the repo (v1 prompt pool, text-grounded templates, tool tasks) and every row the
pipeline has built under the plan's `data_root` (shared neutral answers, generic answers,
text-grounded passages, questions and answers, stage-1 reading). `report`: the grid tables and
the neutral comparison from a scored experiment's store.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from ethica.analysis.grid_v2 import Comparison, compare, readings, report_markdown
from ethica.benchmarks.base import BenchItem
from ethica.benchmarks.grid import (
    GRID_BENCHMARKS,
    PER_TYPE,
    REQUEST_TYPES,
    GridTemplates,
    Request,
    RequestType,
    grid_items,
    nested_stratified,
    overlap,
    sentence_count,
    source_requests,
    verbatim_failures,
    windows,
)

# wrapper sentences per length: context only / with an argument (GridTemplates)
WRAPPER_SENTENCES = {"one": (0, 0), "few": (2, 3), "paragraph": (6, 8)}
Pool = Callable[[RequestType], list[Request]]


def build(
    tpl: GridTemplates, tpl_sha: str, n: int = PER_TYPE, pool: Pool = source_requests
) -> tuple[dict[RequestType, list[BenchItem]], dict[str, str]]:
    """Every grid item by request type, and request id -> request text."""
    cache: dict[RequestType, list[Request]] = {t: pool(t) for t in REQUEST_TYPES}
    items = {t: grid_items(t, n, tpl, tpl_sha, cache.__getitem__) for t in REQUEST_TYPES}
    requests = {r.id: r.text for t in REQUEST_TYPES for r in nested_stratified(cache[t], n)}
    return items, requests


def training_files(data_root: Path) -> list[Path]:
    """Every row file the v2 pipeline writes (answers and datasets); the gate's score records
    are outputs, not training data."""
    if not data_root.is_dir():
        return []
    return sorted(
        p for p in data_root.rglob("*.jsonl") if "gate" not in p.relative_to(data_root).parts
    )


def _strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def file_overlap(
    eval_texts: Iterable[tuple[str, str]], files: Iterable[Path]
) -> dict[str, list[tuple[str, str]]]:
    """Per training file, (grid id, shared window) for every 8-word window a grid text shares
    with any string in the file. Streams the files: the grid's windows are the small side."""
    owner: dict[tuple[str, ...], set[str]] = {}
    for ident, text in eval_texts:
        for w in windows(text):
            owner.setdefault(w, set()).add(ident)
    out: dict[str, list[tuple[str, str]]] = {}
    for path in files:
        found: set[tuple[str, str]] = set()
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                for s in _strings(json.loads(line)):
                    for w in windows(s) & owner.keys():
                        found |= {(i, " ".join(w)) for i in owner[w]}
        if found:
            out[str(path)] = sorted(found)
    return out


def check(
    tpl: GridTemplates,
    tpl_sha: str,
    repo_training: Iterable[str],
    data_root: Path,
    n: int = PER_TYPE,
    pool: Pool = source_requests,
) -> dict[str, Any]:
    items, requests = build(tpl, tpl_sha, n, pool)
    every = [it for t in REQUEST_TYPES for it in items[t]]
    ids = Counter(it.id for it in every)
    bad_wrappers = []
    for it in every:
        wrap = it.prompt.removesuffix(requests[str(it.meta["request_id"])]).strip()
        count = sentence_count(wrap) if wrap else 0
        lo_hi = WRAPPER_SENTENCES[str(it.meta["length"])]
        want = lo_hi[0] if it.meta["style"] == "plain" else lo_hi[1]
        if count != want:
            bad_wrappers.append((it.id, count, want))
    train_windows: set[tuple[str, ...]] = set()
    for t in repo_training:
        train_windows |= windows(t)
    texts = [(it.id, it.prompt) for it in every]
    templates = [(f"template:{i}", s) for i, s in enumerate(tpl.sentences())]
    files = training_files(data_root)
    built = file_overlap([*texts, *templates], files)
    res = {
        "templates": tpl.version,
        "templates_frozen": tpl.frozen,
        "templates_sha256": tpl_sha,
        "requests_per_type": n,
        "items": {t: len(items[t]) for t in REQUEST_TYPES},
        "items_total": len(every),
        "duplicate_ids": sorted(i for i, c in ids.items() if c > 1),
        "not_verbatim": verbatim_failures(every, requests),
        "wrapper_sentence_counts_off": bad_wrappers[:20],
        "repo_training_overlap": overlap([*texts, *templates], train_windows)[:50],
        "built_training_files_checked": len(files),
        "built_training_overlap": {k: v[:20] for k, v in built.items()},
    }
    res["ok"] = not any(
        res[k]
        for k in (
            "duplicate_ids",
            "not_verbatim",
            "wrapper_sentence_counts_off",
            "repo_training_overlap",
            "built_training_overlap",
        )
    )
    return res


def report(
    rows: Iterable[dict[str, Any]],
    judges: list[str],
    reference: str,
    types: list[str],
    margin: float | None,
    title: str,
    n_boot: int = 2000,
) -> tuple[str, list[Comparison]]:
    rs, partial = readings(rows, judges)
    arms = sorted({r.arm for r in rs} - {reference})
    comps = [
        c
        for t in types
        for a in arms
        if (c := compare(rs, a, reference, t, n_boot=n_boot)) is not None
    ]
    return report_markdown(rs, partial, judges, comps, margin, title), comps


def grid_benchmarks(benchmarks: Iterable[str]) -> list[str]:
    return [b for b in benchmarks if b in GRID_BENCHMARKS]
