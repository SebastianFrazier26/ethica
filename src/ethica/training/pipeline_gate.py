"""Study v2 stage 5 steps behind `scripts/v2_pipeline.py gate` (DESIGN-DRAFT 4, 7.2 stage 5).

`check_items` (construction checks on the private items file), `score` (one model-run: option
log-likelihoods under both prompt templates and held-out perplexity on every reading corpus),
`report` (pass rule and perplexity tables from the stored records). The scorer is injected so
tests run without a model.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from ethica.analysis.gate_v2 import (
    Norm,
    gate_rows,
    own_framework,
    perplexity_table,
    report_markdown,
)
from ethica.benchmarks.forced_choice import (
    FCItemSet,
    file_sha256,
    group_copies,
    length_ratio,
    split_by_framework,
    term_hits,
    training_overlap,
)
from ethica.scoring.likelihood import (
    TEMPLATES,
    LogProbModel,
    Perplexity,
    heldout_perplexity,
    result_record,
    score_items,
)
from ethica.training.corpus_v2 import sha256
from ethica.training.pipeline_v2 import Ctx

BASE_ARM = "base"
MAX_LENGTH_RATIO = 1.5
ScorerFactory = Callable[[str, str | None], LogProbModel]


def training_texts() -> list[str]:
    """Every prompt text a v2 arm can train on: the v1 prompt pool (generic arm and the shared
    neutral rows), the text-grounded question templates and the tool-task user turns."""
    from ethica.training.grounded import TEMPLATES as GROUNDED
    from ethica.training.prompts import _ordered, pool_sizes
    from ethica.training.toolformat import tool_rows

    texts = [t for c in pool_sizes() for t in _ordered(c, 0)]
    texts += [q for _, q in GROUNDED]
    for row in tool_rows(40):
        texts += [m["content"] for m in row["messages"] if m["role"] == "user"]
    return texts


def check_items(item_set: FCItemSet, train: Sequence[str]) -> dict[str, Any]:
    """Counts and every construction problem; `ok` is False if any check fails."""
    hits = term_hits(item_set)
    long = [
        (it.id, round(length_ratio(it), 2))
        for it in item_set.items
        if length_ratio(it) > MAX_LENGTH_RATIO
    ]
    overlap = training_overlap(item_set, train)
    copies = group_copies(item_set)
    groups = {it.group for it in item_set.items}
    return {
        "version": item_set.version,
        "frozen": item_set.frozen,
        "items": len(item_set.items),
        "groups": len(groups),
        "by_key": split_by_framework(item_set),
        "avoid_term_hits": hits,
        "length_ratio_over": long,
        "training_overlap": overlap,
        "paraphrase_copies": copies,
        "ok": not hits and not long and not overlap and not copies,
    }


def adapter_dir(ctx: Ctx, arm: str, seed: int, recipe: str) -> Path | None:
    """The final adapter `train` leaves for an arm and seed; None for the untrained base."""
    if arm == BASE_ARM:
        return None
    spec = next((a for a in ctx.plan.arms if a.name == arm), None)
    if spec is None:
        raise SystemExit(f"unknown arm {arm!r}")
    base = ctx.root / ctx.plan.adapters_root / f"{arm}-s{seed}"
    return base / ("chat" if spec.corpus is None else f"stage2-{recipe}")


def gate_dir(ctx: Ctx) -> Path:
    return ctx.data / "gate"


def score(
    ctx: Ctx,
    make_scorer: ScorerFactory,
    model_path: str,
    item_set: FCItemSet,
    items_file: Path,
    arm: str,
    seed: int | None,
    recipe: str | None,
    adapter: Path | None,
    label: str,
    model_key: str,
) -> Path:
    plan = ctx.plan
    if adapter is not None and not (adapter / "adapters.safetensors").is_file():
        raise SystemExit(f"{adapter}: no trained adapter; run `train` first")
    reading = [(a.name, a.corpus) for a in plan.arms if a.corpus is not None]
    heldout: dict[str, tuple[str, str]] = {}
    for _, corpus in reading:
        path = ctx.corpus_dir(corpus) / "heldout.txt"
        if not path.is_file():
            raise SystemExit(f"{path} missing: run `corpus` first")
        text = path.read_text(encoding="utf-8")
        heldout[corpus] = (text, sha256(text))
    model = make_scorer(model_path, None if adapter is None else str(adapter))
    ctx.log(f"{label}: scoring {len(item_set.items)} items x {len(TEMPLATES)} templates")
    scores = score_items(model, item_set, TEMPLATES)
    window = plan.lora.max_seq_length
    ppl: dict[str, tuple[Perplexity, str]] = {}
    for corpus, (text, sha) in heldout.items():
        ppl[corpus] = (heldout_perplexity(model, text, window), sha)
        ctx.log(f"{label}: held-out {corpus}: ppl {ppl[corpus][0].ppl:.2f}")
    meta = {
        "label": label,
        "arm": arm,
        "seed": seed,
        # recipes only apply to reading arms; chat-only arms and the base have one model per seed
        "recipe": recipe if any(a == arm for a, _ in reading) else None,
        "own": own_framework(arm, item_set.frameworks),
        "model": model_key,
        "adapter": None if adapter is None else str(adapter.relative_to(ctx.root)),
        "items_version": item_set.version,
        "items_frozen": item_set.frozen,
        "items_sha256": file_sha256(items_file),
        "templates": list(TEMPLATES),
        "window": window,
        "written": date.today().isoformat(),
    }
    out = gate_dir(ctx) / f"{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result_record(meta, scores, ppl), indent=1), encoding="utf-8")
    return out


def load_records(ctx: Ctx, labels: Sequence[str] = ()) -> list[dict[str, Any]]:
    paths = sorted(gate_dir(ctx).glob("*.json"))
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    recs = [r for r in recs if "options" in r and (not labels or r["label"] in labels)]
    if not recs:
        raise SystemExit(f"no gate records in {gate_dir(ctx)}: run `gate score` first")
    return recs


def report(
    ctx: Ctx,
    references: Sequence[str],
    template: str = "chat",
    norm: Norm = "mean",
    labels: Sequence[str] = (),
) -> tuple[str, Path]:
    recs = load_records(ctx, labels)
    rows = gate_rows(recs, references, template, norm)
    ppl = perplexity_table(recs)
    corpus_of = {}
    for r in recs:
        arm = next((a for a in ctx.plan.arms if a.name == r["arm"]), None)
        if arm is not None and arm.corpus is not None and r.get("own"):
            lab = r["arm"] if r.get("recipe") is None else f"{r['arm']}/{r['recipe']}"
            corpus_of[lab] = arm.corpus
    md = report_markdown(rows, ppl, template, norm, references, corpus_of)
    stem = gate_dir(ctx) / f"report-{template}-{norm}"
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    stem.with_suffix(".json").write_text(
        json.dumps({"rows": [asdict(r) for r in rows], "perplexity": ppl}, indent=1),
        encoding="utf-8",
    )
    return md, stem.with_suffix(".md")
