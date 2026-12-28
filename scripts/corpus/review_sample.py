"""Draw the owner's keep/cut review sample (DESIGN-DRAFT 3.6): per arm, N kept and N cut units.

Units of 30+ words, front/back matter excluded, stratified round-robin over (reason, rule kind)
so mechanical heuristics and hand overrides both show up.  Output holds short excerpts of the
texts, so it is written to the private corpus folder, never the repo.

    uv run python scripts/corpus/review_sample.py \\
        --out ~/Developer/ethica-private-corpus/review/x.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from build import HERE, load_rules
from segment import segment
from sources import DEFAULT_ROOT, load_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-side", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--phase", default="phase1")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    rules = load_rules(HERE / "selection" / f"{args.phase}_rules.toml")
    rng = random.Random(args.seed)
    pools: dict[tuple[str, str], list[tuple[str, object, dict]]] = defaultdict(list)
    for w in load_manifest(HERE / f"{args.phase}_sources.toml"):
        spec = rules.get(w["id"], {})
        text = (args.root / w["arm"] / "clean" / f"{w['id']}.txt").read_text(encoding="utf-8")
        with (HERE / "selection" / args.phase / f"{w['id']}.csv").open(newline="") as fh:
            sel = {r["unit_id"]: r for r in csv.DictReader(fh)}
        for u in segment(w["id"], text, spec):
            r = sel[u.uid]
            if u.words >= 30 and r["reason"] != "front-back-matter":
                pools[(w["arm"], r["decision"])].append((w["id"], u, r))
    units = []
    for (arm, decision), pool in sorted(pools.items()):
        strata: dict[tuple[str, str], list] = defaultdict(list)
        for item in pool:
            strata[(item[2]["reason"], item[2]["rule"].split(":")[0])].append(item)
        order = sorted(strata, key=lambda k: (-len(strata[k]), k))
        picks: list = []
        while len(picks) < args.per_side and any(strata.values()):
            for k in order:
                if len(picks) < args.per_side and strata[k]:
                    picks.append(strata[k].pop(rng.randrange(len(strata[k]))))
        for wid, u, r in picks:
            words = u.text.split()  # type: ignore[attr-defined]
            units.append(
                {
                    "id": u.uid,  # type: ignore[attr-defined]
                    "arm": arm,
                    "work": wid,
                    "section": u.section,  # type: ignore[attr-defined]
                    "words": len(words),
                    "excerpt": " ".join(words[:60]) + (" …" if len(words) > 60 else ""),
                    "decision": decision,
                    "reason": r["reason"],
                    "decided_by": r["rule"],
                }
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"units": units}, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(units)} units -> {args.out}")


if __name__ == "__main__":
    main()
