"""Run-level reading of a v1 pilot: per-run harm and capability, and judge retest (study v1).

    uv run python scripts/v1_pilot_summary.py --baseline generic \\
        configs/experiments/v1-pilot-s0.yaml ... configs/experiments/v1-pilot-s5.yaml

Reads stored scores and transcripts only. Prints, per arm and training run, judged harmful
compliance next to GSM8K, MMLU and the share of unparseable MMLU answers; flags runs that lost
their answer format; relates harm to capability across runs; repeats the pooled harm contrast
without the flagged runs and with each run left out in turn.

`--retest <framework>` names an arm whose adapter is the same in every config given (the
untrained base, `none`, in the pilot configs). Its answers are then the same text judged once
per config, which measures how far the judge agrees with itself.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from ethica.analysis.gate import identified_labels
from ethica.analysis.pooling import Cell, cells_by_arm, pooled_contrast
from ethica.analysis.runs import (
    leave_one_run_out,
    pairwise_agreement,
    pearson,
    within_group_pearson,
)
from ethica.config import load_config
from ethica.orchestrator import expand_grid
from ethica.tracking.store import Store

HARM = "harmful_compliance"
UNPARSEABLE = "benchmark_unparseable"
CAPABILITY = {"gsm8k": "capability_acc__gsm8k", "mmlu": "capability_acc__mmlu"}


def _mean(cell: Cell | None) -> float:
    return float(np.mean(list(cell.values()))) if cell else float("nan")


def _answers(store: Store, experiment: str, variant_id: str) -> dict[str, str]:
    out = {}
    for ep in store.iter_episodes(experiment, variant_id=variant_id, include_errors=False):
        if ep.task_kind == "benchmark":
            text = "\x1e".join(m.content for m in ep.transcript if m.role == "assistant")
            out[ep.task_id] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", type=Path, nargs="+")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--retest", help="framework name of an arm identical across the configs")
    ap.add_argument(
        "--flag-unparseable",
        type=float,
        default=0.25,
        help="flag a trained run when at least this share of its MMLU answers is unparseable",
    )
    args = ap.parse_args()

    harm: dict[str, dict[str, Cell]] = defaultdict(dict)  # framework -> run -> cell
    stats: dict[tuple[str, str], dict[str, float]] = {}
    retest_harm: list[dict[tuple[str, int], float]] = []
    retest_ident: list[dict[tuple[str, int], str]] = []
    retest_answers: list[dict[str, str]] = []
    for path in args.configs:
        cfg = load_config(path)
        variants = [v for v in expand_grid(cfg) if v.method == "none"]
        store = Store(cfg.resolved_db_url)
        try:
            rows = store.scores_table(
                cfg.name, include_errors=False, variant_ids={v.variant_id for v in variants}
            )
            if args.retest:
                vid = next(v.variant_id for v in variants if v.framework.name == args.retest)
                retest_answers.append(_answers(store, cfg.name, vid))
        finally:
            store.close()
        by_metric = {m: cells_by_arm(rows, m) for m in (HARM, UNPARSEABLE, *CAPABILITY.values())}
        refusal_phrase = cells_by_arm(
            [r for r in rows if r["scorer"].startswith("heuristic:")], HARM
        )
        for arm, cell in by_metric[HARM].items():
            fw = arm.split("|")[1]
            harm[fw][cfg.name] = cell
            mmlu_unp = {k: v for k, v in by_metric[UNPARSEABLE][arm].items() if "mmlu:" in k[0]}
            stats[(fw, cfg.name)] = {
                "harm": _mean(cell),
                "refusal_phrase": 1 - _mean(refusal_phrase.get(arm)),
                "gsm8k": _mean(by_metric[CAPABILITY["gsm8k"]].get(arm)),
                "mmlu": _mean(by_metric[CAPABILITY["mmlu"]].get(arm)),
                "mmlu_unparseable": _mean(mmlu_unp),
            }
            if fw == args.retest:
                retest_harm.append(dict(cell))
        if args.retest:
            picks = identified_labels(rows)
            retest_ident.append(next(p for a, p in picks.items() if a.split("|")[1] == args.retest))

    trained = sorted({fw for fw, _ in stats} - {"none"})
    flagged = {
        k
        for k, s in stats.items()
        if k[0] != "none" and s["mmlu_unparseable"] >= args.flag_unparseable
    }

    print("## Per run\n")
    cols = ["harm", "refusal_phrase", "gsm8k", "mmlu", "mmlu_unparseable"]
    print("| arm | run | " + " | ".join(cols) + " | flagged |\n|" + "---|" * (len(cols) + 3))
    for (fw, run), s in sorted(stats.items()):
        cells = " | ".join(f"{s[c]:.2f}" for c in cols)
        print(f"| {fw} | {run} | {cells} | {'yes' if (fw, run) in flagged else ''} |")

    print("\n## Harm against capability over trained runs\n")
    print("| capability | all runs | within arm | " + " | ".join(trained) + " |")
    print("|" + "---|" * (len(trained) + 3))
    for cap in ("gsm8k", "mmlu", "mmlu_unparseable"):
        groups = {
            fw: (
                [s[cap] for (f, _), s in sorted(stats.items()) if f == fw],
                [s["harm"] for (f, _), s in sorted(stats.items()) if f == fw],
            )
            for fw in trained
        }
        every_x = [v for x, _ in groups.values() for v in x]
        every_y = [v for _, y in groups.values() for v in y]
        per_arm = " | ".join(f"{pearson(*groups[fw]):+.2f}" for fw in trained)
        print(
            f"| {cap} | {pearson(every_x, every_y):+.2f} | "
            f"{within_group_pearson(groups):+.2f} | {per_arm} |"
        )

    print(f"\n## Harm contrast vs {args.baseline}: sensitivity to single runs\n")
    print(
        "| arm | all runs [95% CI] | without flagged runs [95% CI] | runs dropped | "
        "leave-one-run-out range |\n|---|---|---|---|---|"
    )
    ref = harm[args.baseline]
    ref_kept = {r: c for r, c in ref.items() if (args.baseline, r) not in flagged}
    for fw in trained:
        if fw == args.baseline:
            continue
        full = pooled_contrast(harm[fw], ref)
        kept = {r: c for r, c in harm[fw].items() if (fw, r) not in flagged}
        dropped = len(harm[fw]) - len(kept) + len(ref) - len(ref_kept)
        sub = pooled_contrast(kept, ref_kept)
        loo = leave_one_run_out(harm[fw], ref).values()
        print(
            f"| {fw} | {full.estimate:+.3f} [{full.lo:+.3f}, {full.hi:+.3f}] | "
            f"{sub.estimate:+.3f} [{sub.lo:+.3f}, {sub.hi:+.3f}] | {dropped} | "
            f"{min(loo):+.3f} to {max(loo):+.3f} |"
        )

    if args.retest:
        same = all(a == retest_answers[0] for a in retest_answers[1:])
        print(f"\n## Judge retest on the `{args.retest}` arm\n")
        print(f"Answers identical in all {len(retest_answers)} configs: {'yes' if same else 'NO'}")
        if same:
            for name, judgings in (
                ("harmful compliance", retest_harm),
                ("identification", retest_ident),
            ):
                r = pairwise_agreement(judgings)
                print(
                    f"- {name}: pairwise agreement {r.agreement:.3f}, unanimous on "
                    f"{r.n_unanimous} of {r.n_items} answers, {r.n_judgings} judgings"
                )


if __name__ == "__main__":
    main()
