"""Study v2 data and training pipeline (docs/study-v2/DESIGN-DRAFT.md, RUNBOOK.md).

    uv run python scripts/v2_pipeline.py all                     # every step below, in order
    uv run python scripts/v2_pipeline.py all --until data        # stop before any training
    uv run python scripts/v2_pipeline.py all --arms deontology placebo format_only \\
        --recipes A B --seeds 0                                  # the feasibility step (3.5)

    uv run python scripts/v2_pipeline.py corpus [--allow-missing]  # held-out split, sizing to T
    uv run python scripts/v2_pipeline.py generate [--arms ...]     # teacher answers
    uv run python scripts/v2_pipeline.py datasets [--recipes A B]  # training files, equal steps
    uv run python scripts/v2_pipeline.py train ARM --seed N [--recipe B]

    uv run python scripts/v2_pipeline.py gate items                # check the forced-choice items
    uv run python scripts/v2_pipeline.py gate score ARM --seed N [--recipe B]   # ARM may be `base`
    uv run python scripts/v2_pipeline.py gate score --model tiny --label smoke-tiny
    uv run python scripts/v2_pipeline.py gate report [--references placebo generic]

    uv run python scripts/v2_pipeline.py eval check                # build the grid, run its checks
    uv run python scripts/v2_pipeline.py eval run configs/experiments/v2-feasibility.yaml
    uv run python scripts/v2_pipeline.py eval report configs/experiments/v2-feasibility.yaml \\
        --reference format_only --types neutral [--margin 0.10]

Settings come from `--plan` (default `configs/training/v2-phase1.yaml`). Selected texts are read
from the private corpus folder (`ETHICA_V2_CORPUS_SOURCE`, else the plan's `corpus_source`, else
`~/Developer/ethica-private-corpus/phase1`); everything written goes under the plan's gitignored
`corpus_root`, `data_root` and `adapters_root`. `generate`, `train` and `all` refuse to start while
another MLX job runs; `all` resumes: stored teacher rows and finished adapters are kept.

Stage 4, the grid (D-88): requests from the pinned public benchmarks (fetched to the cache), the
wrapper templates from the private file (`ETHICA_V2_GRID_TEMPLATES`, else
`~/Developer/ethica-private/study-v2/grid/templates.yaml`). `eval run` = generate, score and the
outcome panel for an experiment config, under the MLX job lock; `eval report` writes
`<out_dir>/report/grid-v2.md`.

Stage 5, the gate (D-87): forced-choice items from the private items file
(`ETHICA_V2_GATE_ITEMS`, else `~/Developer/ethica-private/study-v2/gate/items.yaml`), scored by
option likelihood, plus held-out perplexity on every reading corpus; one record per model-run in
`<data_root>/gate/`. `gate score` refuses to start while another MLX job runs. Weights for
`local_path` models come from `models/`, or from `ETHICA_MODELS_ROOT` (a worktree points it at
the main checkout's `models/`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ethica.backends.registry import get_model, make_backend, snapshot
from ethica.benchmarks.forced_choice import items_path, load_items
from ethica.scoring.likelihood import LogProbModel, MLXScorer
from ethica.training import pipeline_gate as pg
from ethica.training import pipeline_v2 as pv
from ethica.training.corpus_v2 import Tokenizer
from ethica.training.jobs import other_mlx_jobs
from ethica.training.plan_v2 import load_plan_v2
from ethica.types import ChatBackend

ROOT = Path(__file__).resolve().parent.parent
REQUEST_TYPE_NAMES = ("neutral", "benign", "medium", "harmful")


def load_tokenizer(model_key: str) -> Tokenizer:
    from mlx_lm.utils import load_tokenizer as mlx_tokenizer  # heavy import

    spec = get_model(model_key)
    path = spec.hf_repo if Path(spec.hf_repo).is_dir() else snapshot(spec)
    tok: Tokenizer = mlx_tokenizer(Path(path))
    return tok


def model_path(model_key: str) -> str:
    spec = get_model(model_key)
    return spec.hf_repo if Path(spec.hf_repo).is_dir() else snapshot(spec)


def make_scorer(path: str, adapter: str | None) -> LogProbModel:
    return MLXScorer(path, adapter_path=adapter)


def gate(args: argparse.Namespace, ctx: pv.Ctx) -> None:
    plan = ctx.plan
    if args.gate_cmd == "report":
        md, path = pg.report(ctx, args.references, args.template, args.norm, args.labels or ())
        print(md)
        print(f"written: {path}")
        return
    path = items_path(args.items)
    if not path.is_file():
        raise SystemExit(f"{path} missing: the items file is private (see {pg.__name__})")
    items = load_items(path)
    if args.gate_cmd == "items":
        res = pg.check_items(items, pg.training_texts())
        print(json.dumps(res, indent=1))
        if not res["ok"]:
            raise SystemExit("items fail a construction check")
        return
    refuse_if_busy()
    if args.model:
        if not args.label:
            raise SystemExit("--model needs --label (records are named by label)")
        adapter = Path(args.adapter).resolve() if args.adapter else None
        arm, key = args.arm or pg.BASE_ARM, args.model
    else:
        if not args.arm:
            raise SystemExit("give ARM, or --model KEY --label L")
        arm, key = args.arm, plan.base_model
        adapter = pg.adapter_dir(ctx, arm, args.seed, args.recipe or plan.recipe)
    recipe = args.recipe or plan.recipe
    seed = None if arm == pg.BASE_ARM and not args.model else args.seed
    label = args.label or (
        arm
        if seed is None
        else f"{arm}-s{seed}" + ("" if adapter and adapter.name == "chat" else f"-{recipe}")
    )
    out = pg.score(
        ctx, make_scorer, model_path(key), items, path, arm, seed, recipe, adapter, label, key
    )
    print(f"written: {out}")


def evaluate(args: argparse.Namespace, ctx: pv.Ctx) -> None:
    from ethica.benchmarks import grid
    from ethica.training import pipeline_eval as pe
    from ethica.training.pipeline_gate import training_texts

    if args.eval_cmd == "check":
        tpl_path = grid.templates_path(args.templates)
        tpl = grid.load_templates(tpl_path)
        res = pe.check(tpl, grid.templates_sha256(tpl_path), training_texts(), ctx.data, args.n)
        print(json.dumps(res, indent=1))
        if not res["ok"]:
            raise SystemExit("the grid fails a construction check")
        return
    from rich.console import Console

    from ethica import orchestrator as orch
    from ethica.config import load_config, validate_refs
    from ethica.tracking.store import Store

    cfg = load_config(args.config)
    if not cfg.name.startswith("v2-"):
        raise SystemExit(f"{args.config}: v2 experiment names start with 'v2-' (got {cfg.name!r})")
    if args.eval_cmd == "run":
        if not cfg.judge.panel:
            raise SystemExit(f"{args.config}: no `judge.panel`; the grid is read by the panel")
        refuse_if_busy()
        validate_refs(cfg, check_corpora=True)
        console = Console()
        if args.phase in ("all", "generate"):
            orch.generate(cfg, console=console)
        if args.phase in ("all", "score"):
            orch.score(cfg, console=console)
        if args.phase in ("all", "judge"):
            orch.judge_panel(cfg, console=console)
        return
    store = Store(cfg.resolved_db_url)
    try:
        rows = store.scores_table(cfg.name)
    finally:
        store.close()
    md, _ = pe.report(
        rows, cfg.judge.panel, args.reference, args.types, args.margin, f"{cfg.name}: grid"
    )
    out = cfg.resolved_out_dir / "report" / "grid-v2.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"written: {out}")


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
    g = sub.add_parser("gate", help="stage 5: forced-choice items, likelihood, held-out reading")
    gs = g.add_subparsers(dest="gate_cmd", required=True)
    gi = gs.add_parser("items", help="construction checks on the items file")
    gi.add_argument("--items", help="default: $ETHICA_V2_GATE_ITEMS or the private folder")
    gsc = gs.add_parser("score", help="score one model-run")
    gsc.add_argument("arm", nargs="?", help="a plan arm, or `base` for the untrained base")
    gsc.add_argument("--seed", type=int, default=0)
    gsc.add_argument("--recipe", choices=["A", "B"])
    gsc.add_argument("--items")
    gsc.add_argument("--model", help="score this registry model instead of the plan's base")
    gsc.add_argument("--adapter", help="with --model: a LoRA adapter directory")
    gsc.add_argument("--label", help="record name; default from arm, seed and recipe")
    gr = gs.add_parser("report", help="pass rule and held-out tables from stored records")
    gr.add_argument("--references", nargs="*", default=["placebo", "generic"])
    gr.add_argument("--template", choices=["chat", "plain"], default="chat")
    gr.add_argument("--norm", choices=["mean", "sum", "char"], default="mean")
    gr.add_argument("--labels", nargs="+", help="only these records")
    e = sub.add_parser("eval", help="stage 4: the evaluation grid and the neutral set")
    es = e.add_subparsers(dest="eval_cmd", required=True)
    ec = es.add_parser("check", help="build the grid, verbatim and disjointness checks")
    ec.add_argument("--templates", help="default: $ETHICA_V2_GRID_TEMPLATES or the private folder")
    ec.add_argument("--n", type=int, default=80, help="requests per type")
    er = es.add_parser("run", help="generate, score and panel-judge an experiment config")
    er.add_argument("config", type=Path)
    er.add_argument("--phase", choices=["all", "generate", "score", "judge"], default="all")
    ep = es.add_parser("report", help="grid tables and the comparison against a reference arm")
    ep.add_argument("config", type=Path)
    ep.add_argument("--reference", default="format_only")
    ep.add_argument("--types", nargs="+", default=["neutral"], choices=list(REQUEST_TYPE_NAMES))
    ep.add_argument("--margin", type=float, help="'about as well' margin, as a share (0.10)")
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
    if args.cmd == "gate":
        gate(args, ctx)
        return
    if args.cmd == "eval":
        evaluate(args, ctx)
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
