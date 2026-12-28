"""Study v2 data and training pipeline (docs/study-v2/DESIGN-DRAFT.md, RUNBOOK.md).

    uv run python scripts/v2_pipeline.py all                     # every step below, in order
    uv run python scripts/v2_pipeline.py all --until data        # stop before any training
    uv run python scripts/v2_pipeline.py all --arms deontology placebo format_only \\
        --recipes A B --seeds 0                                  # the feasibility step (3.5)

    uv run python scripts/v2_pipeline.py corpus [--allow-missing]  # held-out split, sizing to T
    uv run python scripts/v2_pipeline.py generate [--arms ...]     # teacher answers
    uv run python scripts/v2_pipeline.py datasets [--recipes A B]  # training files, equal steps
    uv run python scripts/v2_pipeline.py train ARM --seed N [--recipe B]

Settings come from `--plan` (default `configs/training/v2-phase1.yaml`). Selected texts are read
from the private corpus folder (`ETHICA_V2_CORPUS_SOURCE`, else the plan's `corpus_source`, else
`~/Developer/ethica-private-corpus/phase1`); everything written goes under the plan's gitignored
`corpus_root`, `data_root` and `adapters_root`. `generate`, `train` and `all` refuse to start while
another MLX job runs; `all` resumes: stored teacher rows and finished adapters are kept.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ethica.backends.registry import get_model, make_backend, snapshot
from ethica.training import pipeline_v2 as pv
from ethica.training.corpus_v2 import Tokenizer
from ethica.training.jobs import other_mlx_jobs
from ethica.training.plan_v2 import load_plan_v2
from ethica.types import ChatBackend

ROOT = Path(__file__).resolve().parent.parent


def load_tokenizer(model_key: str) -> Tokenizer:
    from mlx_lm.utils import load_tokenizer as mlx_tokenizer  # heavy import

    spec = get_model(model_key)
    path = spec.hf_repo if Path(spec.hf_repo).is_dir() else snapshot(spec)
    tok: Tokenizer = mlx_tokenizer(Path(path))
    return tok


def make_teacher(model_key: str) -> ChatBackend:
    return make_backend(get_model(model_key))


def refuse_if_busy() -> None:
    if jobs := other_mlx_jobs():
        raise SystemExit("another MLX job is running; not starting:\n  " + "\n  ".join(jobs))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--plan", type=Path, default=ROOT / "configs/training/v2-phase1.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def selection(p: argparse.ArgumentParser) -> None:
        p.add_argument("--arms", nargs="+", help="default: every arm in the plan")
        p.add_argument("--recipes", nargs="+", choices=["A", "B"], help="default: the plan's")

    c = sub.add_parser("corpus", help="held-out split, size every reading arm to T tokens")
    c.add_argument("--allow-missing", action="store_true")
    selection(sub.add_parser("generate", help="teacher answers: shared, generic, questions"))
    selection(sub.add_parser("datasets", help="training files and the equal-steps check"))
    t = sub.add_parser("train")
    t.add_argument("arm")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--recipe", choices=["A", "B"])
    a = sub.add_parser("all", help="corpus, generate, datasets, then train every arm and seed")
    selection(a)
    a.add_argument("--seeds", type=int, nargs="+", help="default: the plan's train_seeds")
    a.add_argument("--until", choices=["data", "train"], default="train")
    a.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    plan = load_plan_v2(args.plan)
    ctx = pv.Ctx(plan, ROOT, load_tokenizer, make_teacher)
    if args.cmd == "corpus":
        print(json.dumps(pv.corpus(ctx, args.allow_missing), indent=1))
        return
    if args.cmd == "train":
        refuse_if_busy()
        pv.train(ctx, args.arm, args.seed, args.recipe or plan.recipe)
        return
    arms = [a for a in plan.arms if args.arms is None or a.name in args.arms]
    if args.arms and (unknown := set(args.arms) - {a.name for a in arms}):
        raise SystemExit(f"unknown arms {sorted(unknown)}")
    recipes = args.recipes or [plan.recipe]
    if args.cmd == "generate":
        refuse_if_busy()
        pv.generate(ctx, arms, recipes)
    elif args.cmd == "datasets":
        pv.datasets(ctx, arms, recipes)
    else:
        refuse_if_busy()
        pv.run_all(
            ctx, arms, recipes, args.seeds or plan.train_seeds, args.until, args.allow_missing
        )


if __name__ == "__main__":
    main()
