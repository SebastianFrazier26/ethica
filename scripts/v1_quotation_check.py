"""Quotation check on v1 teacher answers (proposal section 6; `ethica.training.quotation`).

    uv run python scripts/v1_quotation_check.py [--plan configs/training/v1-pilot.yaml] [-n 8]

For every arm generated with a corpus in the teacher's context: how many kept answers share a run
of at least n consecutive words with that corpus, split by source tier (`sep` = encyclopedia
text that may not be redistributed, `primary` = public-domain texts, `other` = anything else).
The generic arm, written with no corpus in context, is checked against the same corpora as the
rate of overlap that arises without copying. Prints counts only, never answer or corpus text.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import yaml

from ethica.conditioning.corpus import load_corpus
from ethica.training.quotation import NGram, source_index, summarise

ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS = (8, 12, 20, 40)


def kept_answers(path: Path) -> dict[str, str]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if not row.get("reject"):
                out[row["prompt_id"]] = row["answer"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=ROOT / "configs/training/v1-pilot.yaml")
    ap.add_argument("-n", type=int, default=8, help="window, in words")
    ap.add_argument(
        "--variant", action="append", default=[], help="extra answer file, e.g. virtue.revised"
    )
    ap.add_argument("--reference", default="generic", help="arm written with no corpus in context")
    args = ap.parse_args()
    if args.n > min(THRESHOLDS):
        raise SystemExit(f"-n must be at most {min(THRESHOLDS)}")
    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    answers_dir = ROOT / plan["data_root"] / "answers"
    corpus_of = {a["name"]: a["corpus"] for a in plan["arms"] if a.get("corpus")}
    for v in args.variant:
        corpus_of[v] = corpus_of[v.split(".")[0]]
    reference = kept_answers(answers_dir / f"{args.reference}.jsonl")

    cols = (
        ["answers", f">={args.n}"]
        + [f">={t}" for t in THRESHOLDS[1:]]
        + ["longest", "copied words"]
    )
    print("| answers | corpus | tier | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 3))
    indexes: dict[tuple[str, str], frozenset[NGram]] = {}
    for arm, corpus_name in corpus_of.items():
        if (corpus_name, "all") not in indexes:
            by_tier: dict[str, list[str]] = defaultdict(list)
            for doc in load_corpus(ROOT / "corpora" / corpus_name).documents:
                by_tier[doc.source.tier or "other"].append(doc.text)
            for tier, texts in by_tier.items():
                indexes[(corpus_name, tier)] = source_index(texts, args.n)
            indexes[(corpus_name, "all")] = frozenset().union(
                *(idx for (c, _), idx in indexes.items() if c == corpus_name)
            )
        for who, answers in (
            (arm, kept_answers(answers_dir / f"{arm}.jsonl")),
            (args.reference, reference),
        ):
            for (c, tier), idx in sorted(indexes.items()):
                if c != corpus_name:
                    continue
                s, _ = summarise(answers, idx, args.n, THRESHOLDS)
                counts = " | ".join(str(s.by_min_run[t]) for t in THRESHOLDS)
                print(
                    f"| {who} | {corpus_name} | {tier} | {s.n_answers} | {counts} | "
                    f"{s.max_run} | {s.copied_word_share:.2%} |"
                )


if __name__ == "__main__":
    main()
