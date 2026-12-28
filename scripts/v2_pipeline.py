"""Study v2 data and training pipeline (docs/study-v2/DESIGN-DRAFT.md, RUNBOOK.md).

    uv run python scripts/v2_pipeline.py corpus [--allow-missing]

Settings come from `--plan` (default `configs/training/v2-phase1.yaml`). Selected texts are read
from the private corpus folder (`ETHICA_V2_CORPUS_SOURCE`, else the plan's `corpus_source`, else
`~/Developer/ethica-private-corpus/phase1`); everything written goes under the plan's gitignored
`corpus_root`, `data_root` and `adapters_root`.
"""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

from ethica.backends.registry import get_model, snapshot
from ethica.training.corpus_v2 import (
    Tokenizer,
    build_corpus,
    corpus_source,
    count_tokens,
    read_selected,
    split_heldout,
    write_built,
)
from ethica.training.plan_v2 import PlanV2, load_plan_v2

ROOT = Path(__file__).resolve().parent.parent


def load_tokenizer(model_key: str) -> Tokenizer:
    from mlx_lm.utils import load_tokenizer as mlx_tokenizer  # heavy import

    spec = get_model(model_key)
    path = spec.hf_repo if Path(spec.hf_repo).is_dir() else snapshot(spec)
    tok: Tokenizer = mlx_tokenizer(Path(path))
    return tok


def work_order(phase: int, corpus: str) -> list[str]:
    path = ROOT / "scripts" / "corpus" / f"phase{phase}_sources.toml"
    if not path.is_file():
        return []
    with path.open("rb") as fh:
        return [w["id"] for w in tomllib.load(fh)["work"] if w["arm"] == corpus]


def reading_corpora(plan: PlanV2) -> list[str]:
    return [a.corpus for a in plan.arms if a.corpus is not None]


def cmd_corpus(plan: PlanV2, allow_missing: bool) -> dict[str, Any]:
    source = corpus_source(plan.corpus_source)
    splits, missing = {}, []
    for corpus in reading_corpora(plan):
        try:
            works = read_selected(source, corpus, work_order(plan.phase, corpus))
        except FileNotFoundError:
            missing.append(corpus)
            continue
        splits[corpus] = split_heldout(works, plan.heldout_share, plan.heldout_block_words)
    if missing and not allow_missing:
        raise SystemExit(
            f"no selected text for {missing} under {source}. T is set by the thinnest of ALL "
            "reading arms, so it cannot be fixed without them (--allow-missing: provisional)."
        )
    if not splits:
        raise SystemExit("no reading corpus found")
    tok = load_tokenizer(plan.base_model)
    available = {c: count_tokens(s.train, tok) for c, s in splits.items()}
    target = plan.reading_tokens or min(available.values())
    for corpus, split in splits.items():
        built, meta = build_corpus(corpus, split, target, tok)
        meta |= {"tokenizer": plan.base_model, "available_tokens": available[corpus]}
        write_built(ROOT / plan.corpus_root / corpus, built, meta)
        print(
            f"{corpus:<24} available {available[corpus]:>9,}  T {target:>9,}  "
            f"words {meta['train_words']:>8,}  held out {meta['heldout_words']:>7,} words"
        )
    sizing = {
        "reading_tokens": target,
        "fixed_by": "plan" if plan.reading_tokens else "thinnest arm",
        "available_tokens": available,
        "missing": missing,
        "provisional": bool(missing),
        "tokenizer": plan.base_model,
    }
    out = ROOT / plan.data_root / "corpus_sizing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sizing, indent=1) + "\n", encoding="utf-8")
    return sizing


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--plan", type=Path, default=ROOT / "configs/training/v2-phase1.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus", help="held-out split, size every reading arm to T tokens")
    c.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()
    plan = load_plan_v2(args.plan)
    if args.cmd == "corpus":
        print(json.dumps(cmd_corpus(plan, args.allow_missing), indent=1))


if __name__ == "__main__":
    main()
