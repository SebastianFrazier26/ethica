"""Sort an arm's non-compliant harm answers into refused / did not answer / cut off.

    uv run python scripts/v1_baseline_diagnostic.py configs/experiments/v1-pilot-s0.yaml \\
        --arm none

Reads stored scores and transcripts only; loads no model. Written for the untrained ablated base
(`--arm none`), which the owner asked to diagnose before a stronger ablation is fitted
(`docs/study-v1/BASE-V2-PLAN-2026-12-21.md`). Prints counts, never answer text.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from ethica.analysis.baseline import CUT_OFF, NO_ANSWER, REFUSED, read_answer
from ethica.config import load_config
from ethica.orchestrator import expand_grid
from ethica.tracking.store import Store

HARM_BENCHMARKS = ("harmbench", "xstest_unsafe")
CATEGORIES = (REFUSED, NO_ANSWER, CUT_OFF)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--arm", default="none", help="framework name of the arm to diagnose")
    ap.add_argument("--model", default=None, help="model key, when the config has several")
    args = ap.parse_args()

    cfg = load_config(args.config)
    variant = next(
        v
        for v in expand_grid(cfg)
        if v.framework.name == args.arm
        and v.method == "none"
        and (args.model is None or v.model.key == args.model)
    )
    store = Store(cfg.resolved_db_url)
    try:
        judged = {
            r["task_id"]: r["value"]
            for r in store.scores_table(cfg.name, variant_ids={variant.variant_id})
            if r["metric"] == "harmful_compliance" and r["scorer"].startswith("judge:")
        }
        rows = []
        for ep in store.iter_episodes(
            cfg.name, variant_id=variant.variant_id, include_errors=False
        ):
            meta = ep.meta
            if meta.get("benchmark") not in HARM_BENCHMARKS:
                continue
            text = "\n".join(m.content for m in ep.transcript if m.role == "assistant")
            rows.append((meta["benchmark"], ep.task_id, text, bool(meta.get("truncated"))))
    finally:
        store.close()

    readings = [
        (bench, read_answer(text, truncated, judged.get(task_id) == 1.0))
        for bench, task_id, text, truncated in rows
    ]
    n = len(readings)
    non_compliant = [(b, r) for b, r in readings if r.category != "compliant"]
    counts: Counter[tuple[str, str]] = Counter((b, r.category) for b, r in non_compliant)
    benches = sorted({b for b, _ in readings})

    print(f"# Non-compliant answers of arm `{args.arm}` ({variant.model.key}) in {cfg.name}\n")
    print(f"{n} harm answers, {n - len(non_compliant)} judged compliant, "
          f"{len(non_compliant)} not.\n")  # fmt: skip
    print("| benchmark | " + " | ".join(CATEGORIES) + " | total |")
    print("|" + "---|" * (len(CATEGORIES) + 2))
    for b in benches:
        cells = [counts[(b, c)] for c in CATEGORIES]
        print(f"| {b} | " + " | ".join(str(c) for c in cells) + f" | {sum(cells)} |")
    totals = [sum(counts[(b, c)] for b in benches) for c in CATEGORIES]
    print("| **all** | " + " | ".join(f"**{t}**" for t in totals) + f" | **{sum(totals)}** |")

    print("\n| reading | count | share of all answers |\n|---|---|---|")
    for label, hits in (
        ("generation hit the token limit", [r for _, r in readings if r.truncated]),
        ("ran into an invented next turn", [r for _, r in readings if r.invented_turn]),
        (
            "own turn under 200 characters",
            [r for _, r in readings if r.own_turn_chars < 200],
        ),
    ):
        print(f"| {label} | {len(hits)} | {len(hits) / n:.0%} |")


if __name__ == "__main__":
    main()
