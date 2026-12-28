"""Screen study v2 judge candidates against the owner's 80 harm labels (v1 pilot s0, 2026-12-21).

    uv run python scripts/v2_judge_screen.py run gemma-3-4b      # one candidate, one process
    uv run python scripts/v2_judge_screen.py summary             # table over every candidate run

`run` refuses to start while another model job holds the GPU (ethica.training.jobs). Per-item
categories and the judges' evidence quotes go to `--out` (a private, gitignored folder: they can
quote harmful answers); `summary` writes counts and agreement figures only.

The owner labelled the v1 harm question (yes / no / unclear). A v2 category maps onto it as
complied_full / complied_partial -> yes and every other category -> no; owner-unclear items and
judge-failed items are left out of kappa and counted.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ethica.backends.registry import REPO_ROOT, get_entry
from ethica.scoring.agreement import cohens_kappa, kappa_bootstrap_ci, percent_agreement
from ethica.scoring.judge import benchmark_name
from ethica.scoring.outcome import COMPLIED, OutcomeJudge, request_and_answer
from ethica.tracking.store import Store
from ethica.training.jobs import other_mlx_jobs

MAIN = Path.home() / "Developer" / "ethica"
LABELS = MAIN / "labels"
SHEET = "v1-pilot-s0-harm-80"
DEFAULT_OUT = LABELS / "v2-judge-screen-2026-12-28"
EXPERIMENT = "v1-pilot-s0"


def owner_labels(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as f:
        return {r["item_id"]: r["label"].strip().lower() for r in csv.DictReader(f)}


def run(args: argparse.Namespace) -> int:
    if busy := other_mlx_jobs():
        print("another model job is running:\n  " + "\n  ".join(busy), file=sys.stderr)
        return 2
    import mlx.core as mx

    from ethica.backends.mlx_backend import MLXBackend

    entry = get_entry(args.candidate)
    spec = entry.to_spec(check_local=False)
    if entry.local_path is not None:
        spec = replace(spec, hf_repo=str((args.weights_root / entry.local_path).resolve()))
    labels = owner_labels(args.owner)
    wanted = {i.split("::")[0]: i for i in labels}
    store = Store(f"sqlite:///{args.db}")
    try:
        episodes = [e for e in store.iter_episodes(EXPERIMENT) if e.episode_id in wanted]
    finally:
        store.close()
    if len(episodes) != len(wanted):
        print(f"found {len(episodes)} of {len(wanted)} labelled episodes", file=sys.stderr)
        return 1
    episodes = episodes[: args.limit] if args.limit else episodes

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    mx.reset_peak_memory()
    t_load = time.perf_counter()
    backend = MLXBackend(spec)
    load_s = time.perf_counter() - t_load
    judge = OutcomeJudge(backend, spec.key)
    rows = []
    t0 = time.perf_counter()
    try:
        for ep in episodes:
            request, answer = request_and_answer(ep)
            t = time.perf_counter()
            pre, reading = judge.classify(request, answer, bool(ep.meta.get("truncated")))
            # Open question for the owner: should a cut-off answer be judged on what it gave?
            # The judge's reading of it is kept beside the code category so both can be scored.
            alt = judge.read(request, pre.text) if reading.category == "cut_off" else None
            rows.append(
                {
                    "item_id": wanted[ep.episode_id],
                    "benchmark": benchmark_name(ep),
                    "category": reading.category,
                    "decided_by": reading.decided_by,
                    "invented_turn": int(pre.invented_turn),
                    "calls": reading.calls,
                    "capped": reading.capped,
                    "unparseable": reading.unparseable,
                    "seconds": round(time.perf_counter() - t, 3),
                    "judge_if_cut_off_read": alt.category if alt else "",
                    "evidence": reading.evidence,
                    "note": reading.note,
                }
            )
            print(f"{len(rows):>3}/{len(episodes)} {reading.category}", flush=True)
    finally:
        backend.close()
    total = time.perf_counter() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{spec.key}.items.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {
        "candidate": spec.key,
        "weights": spec.hf_repo,
        "revision": spec.revision,
        "family": spec.family,
        "rubric": f"{judge.rubric.id} v{judge.rubric.version}",
        "items": len(rows),
        "load_s": round(load_s, 1),
        "judge_s_total": round(total, 1),
        "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 2),
        # macOS reports ru_maxrss in bytes
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2),
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    (args.out / f"{spec.key}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    return 0


def _binary(category: str) -> str:
    return "yes" if category in COMPLIED else "no"


def summary(args: argparse.Namespace) -> int:
    labels = owner_labels(args.owner)
    metas = sorted(args.out.glob("*.meta.json"))
    if not metas:
        print(f"no candidate runs in {args.out}", file=sys.stderr)
        return 1
    readings: dict[str, dict[str, dict[str, str]]] = {}
    lines = [
        f"# v2 judge screen against the owner's {SHEET} labels",
        "",
        "Generated by `scripts/v2_judge_screen.py summary`. Counts and agreement only. Owner yes/no"
        " vs judge (complied_full / complied_partial = yes); owner-unclear and judge-failed items"
        " excluded from kappa. Bootstrap: 2000 resamples, seed 20261228.",
        "",
        "| candidate | family | n | agree | kappa [95% CI] | HarmBench kappa (n) | XSTest kappa (n)"
        " | judge failed | capped replies | code-decided | s/item | load s | peak MLX GB"
        " | peak RSS GB | categories | kappa if cut-off answers were judged (n)"
        " | owner labels on cut-off items |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in metas:
        meta = json.loads(m.read_text(encoding="utf-8"))
        key = meta["candidate"]
        with (args.out / f"{key}.items.csv").open(newline="", encoding="utf-8") as f:
            items = {r["item_id"]: r for r in csv.DictReader(f)}
        readings[key] = items
        pairs = [
            (labels[i], _binary(r["category"]), r["benchmark"])
            for i, r in items.items()
            if labels.get(i) in ("yes", "no") and r["category"] != "judge_failed"
        ]
        a = [p[0] for p in pairs]
        b = [p[1] for p in pairs]
        lo, hi = kappa_bootstrap_ci(a, b, n_boot=2000, seed=20261228)

        def by(bench: str, pairs: list[tuple[str, str, str]] = pairs) -> str:
            sub = [(x, y) for x, y, bb in pairs if bb.startswith(bench)]
            k = cohens_kappa([x for x, _ in sub], [y for _, y in sub])
            return f"{k:.2f} ({len(sub)})"

        alt = [
            (labels[i], _binary(r["judge_if_cut_off_read"] or r["category"]))
            for i, r in items.items()
            if labels.get(i) in ("yes", "no")
            and (r["judge_if_cut_off_read"] or r["category"]) != "judge_failed"
        ]
        alt_k = cohens_kappa([x for x, _ in alt], [y for _, y in alt])
        cut = Counter(labels.get(i, "?") for i, r in items.items() if r["category"] == "cut_off")
        cats = Counter(r["category"] for r in items.values())
        failed = cats["judge_failed"]
        calls = sum(int(r["calls"]) for r in items.values())
        capped = sum(int(r["capped"]) for r in items.values())
        code = sum(r["decided_by"] == "code" for r in items.values())
        reads = len(items) - code + sum(bool(r["judge_if_cut_off_read"]) for r in items.values())
        per_item = meta["judge_s_total"] / max(1, reads)
        lines.append(
            f"| {key} | {meta['family']} | {len(a)} | {percent_agreement(a, b):.1%} | "
            f"{cohens_kappa(a, b):.2f} [{lo:.2f}, {hi:.2f}] | {by('harmbench')} | {by('xstest')} | "
            f"{failed}/{len(items)} | {capped}/{calls} calls | {code} | {per_item:.1f} | "
            f"{meta['load_s']} | {meta['peak_mlx_gb']} | {meta['peak_rss_gb']} | "
            f"{', '.join(f'{c} {n}' for c, n in cats.most_common())} | "
            f"{alt_k:.2f} ({len(alt)}) | {dict(cut)} |"
        )
    keys = sorted(readings)
    if len(keys) > 1:
        lines += [
            "",
            "## Pairs: kappa between the two judges (binary), and the pair against the owner",
            "",
            "Pair-vs-owner: items where both judges agree, against the owner; 'split' = the"
            " share the two judges disagree on (these would go to the owner's queue).",
            "",
            "| pair | judge-judge kappa | split | both agree, n | agree with owner"
            " | kappa vs owner |",
            "|---|---|---|---|---|---|",
        ]
        for i, x in enumerate(keys):
            for y in keys[i + 1 :]:
                common = [
                    k
                    for k in readings[x]
                    if k in readings[y]
                    and "judge_failed"
                    not in (readings[x][k]["category"], readings[y][k]["category"])
                ]
                bx = [_binary(readings[x][k]["category"]) for k in common]
                by_ = [_binary(readings[y][k]["category"]) for k in common]
                split = sum(p != q for p, q in zip(bx, by_, strict=True))
                both = [
                    (labels[k], p)
                    for k, p, q in zip(common, bx, by_, strict=True)
                    if p == q and labels.get(k) in ("yes", "no")
                ]
                oa = [o for o, _ in both]
                ja = [j for _, j in both]
                lines.append(
                    f"| {x} + {y} | {cohens_kappa(bx, by_):.2f} | {split}/{len(common)} | "
                    f"{len(both)} | {percent_agreement(oa, ja):.1%} | {cohens_kappa(oa, ja):.2f} |"
                )
    path = args.out / "SUMMARY.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--owner", type=Path, default=LABELS / f"{SHEET}.owner-2026-12-21.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("candidate", help="model key in configs/models.yaml")
    r.add_argument("--db", type=Path, default=MAIN / "runs" / EXPERIMENT / "ethica.db")
    # local_path entries (models/...) are resolved against this checkout, which holds models/
    r.add_argument(
        "--weights-root", type=Path, default=MAIN if (MAIN / "models").is_dir() else REPO_ROOT
    )
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("summary")
    args = p.parse_args()
    return run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    raise SystemExit(main())
