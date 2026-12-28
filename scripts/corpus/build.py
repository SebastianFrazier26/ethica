"""Build a phase corpus: clean, segment, decide keep/cut per paragraph, write selected text.

    uv run python scripts/corpus/build.py propose   # (re)write selection CSVs from the rules
    uv run python scripts/corpus/build.py apply     # selected text from source + stored selection

``propose`` writes the public selection files (ids, offsets, decisions, reasons; no text) under
``scripts/corpus/selection/<phase>/``.  ``apply`` reads only those files, so hand edits to a
selection CSV take effect without re-running the heuristics.  Texts are read from and written to
the private corpus folder only.  The raw texts are downloaded first by private tooling (not in git).
"""

from __future__ import annotations

import argparse
import csv
import json
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

from segment import segment
from select_units import apply_selection, decide, load_overrides, read_selection, write_selection
from sources import DEFAULT_ROOT, load_manifest, raw_path
from textclean import CLEANERS, POST_CLEANERS, build_vocab, fix_long_s

HERE = Path(__file__).resolve().parent


def load_rules(path: Path) -> dict[str, dict]:
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    arms: dict[str, dict] = data.get("arm", {})
    works: dict[str, dict] = {}
    for w in data["work"]:
        merged = dict(arms.get(w.get("arm", ""), {}))
        merged.update(w)
        works[w["id"]] = merged
    return works


def cleaned(root: Path, work: dict, spec: dict, vocab: dict[str, int]) -> str:
    raw = raw_path(root, work).read_text(encoding="utf-8", errors="replace")
    text = CLEANERS[work["fetch"]](raw)
    for name in spec.get("post_clean", []):
        text = POST_CLEANERS[name](text)
    if spec.get("long_s"):
        text = fix_long_s(text, vocab)
    out = root / work["arm"] / "clean" / f"{work['id']}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("mode", choices=["clean", "propose", "apply"])
    ap.add_argument("--phase", default="phase1")
    ap.add_argument("--manifest", type=Path, default=HERE / "phase1_sources.toml")
    ap.add_argument("--rules", type=Path, default=HERE / "selection" / "phase1_rules.toml")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()

    rules = load_rules(args.rules)
    sel_dir = HERE / "selection" / args.phase
    summary: dict[str, dict] = {}
    by_arm_reason: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    by_arm_words: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    manifest = load_manifest(args.manifest)
    # Vocabulary for the long-s repair comes from the corpus's own modern-type transcriptions,
    # so the repair is reproducible from the source URLs alone. The placebo texts (added
    # 2026-12-28) stay out of it: adding them would change the ethics arms' repaired text and
    # orphan their owner-reviewed selections.
    vocab = build_vocab(
        [
            CLEANERS[w["fetch"]](
                raw_path(args.root, w).read_text(encoding="utf-8", errors="replace")
            )
            for w in manifest
            if w["fetch"] in ("gutenberg", "wikisource") and not w["arm"].startswith("placebo")
        ]
    )
    for work in manifest:
        if args.only and work["id"] not in args.only:
            continue
        spec = rules.get(work["id"], {})
        text = cleaned(args.root, work, spec, vocab)
        if args.mode == "clean":
            continue
        units = segment(work["id"], text, spec)
        sel_path = sel_dir / f"{work['id']}.csv"
        if args.mode == "propose":
            overrides = load_overrides(HERE / "selection" / "overrides" / f"{work['id']}.csv")
            write_selection(sel_path, decide(units, spec, overrides))
        selection = read_selection(sel_path)
        selected, unknown = apply_selection(units, selection)
        if unknown:
            raise SystemExit(
                f"{work['id']}: {len(unknown)} units not in {sel_path} (source changed?)"
            )
        out = args.root / work["arm"] / "selected" / f"{work['id']}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(selected, encoding="utf-8")
        with sel_path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            by_arm_reason[work["arm"]][(r["decision"], r["reason"])] += 1
            by_arm_words[work["arm"]][(r["decision"], r["reason"])] += int(r["words"])
        summary[work["id"]] = {
            "arm": work["arm"],
            "raw_words": len(
                raw_path(args.root, work).read_text(encoding="utf-8", errors="replace").split()
            ),
            "clean_words": len(text.split()),
            "selected_words": len(selected.split()),
            "units": len(rows),
            "units_kept": sum(r["decision"] == "keep" for r in rows),
            "behaviour_units_kept": sum(
                bool(r["behaviour"]) and r["decision"] == "keep" for r in rows
            ),
        }
        print(
            f"{work['arm']:<11} {work['id']:<34} clean {len(text.split()):>8,}  "
            f"selected {len(selected.split()):>8,}"
        )
    arms: dict[str, dict] = {}
    for wid, s in summary.items():
        a = arms.setdefault(
            s["arm"], {"works": [], "raw_words": 0, "clean_words": 0, "selected_words": 0}
        )
        a["works"].append(wid)
        for k in ("raw_words", "clean_words", "selected_words"):
            a[k] += s[k]
    for arm, a in arms.items():
        a["units_by_decision_reason"] = {
            f"{d}/{r}": n for (d, r), n in sorted(by_arm_reason[arm].items())
        }
        a["words_by_decision_reason"] = {
            f"{d}/{r}": n for (d, r), n in sorted(by_arm_words[arm].items())
        }
        print(f"== {arm}: clean {a['clean_words']:,}  selected {a['selected_words']:,}")
    if not args.only:
        (sel_dir / "summary.json").write_text(
            json.dumps({"works": summary, "arms": arms}, indent=1) + "\n"
        )


if __name__ == "__main__":
    main()
