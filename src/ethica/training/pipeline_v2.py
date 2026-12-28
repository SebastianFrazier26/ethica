"""Study v2 pipeline steps behind `scripts/v2_pipeline.py` (DESIGN-DRAFT 3.1-3.5, 7.2 stages 6-7).

Steps: `corpus` (held-out split, every reading arm cut to T), `generate` (one teacher session:
shared neutral rows, generic answers, text-grounded questions), `datasets` (training files and
the equal-steps check), `train` (stage 1 reading, then stage 2 chat on the same adapter). The
tokenizer, the teacher backend and the trainer are injected so tests run without a model.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ethica.conditioning.lora import LoRAConfig, data_hash, train_lora
from ethica.training.corpus_v2 import (
    Tokenizer,
    build_corpus,
    corpus_source,
    count_tokens,
    pack,
    read_selected,
    split_heldout,
    window_drift,
    write_built,
)
from ethica.training.dataset_v2 import (
    Row,
    SharedData,
    answer_rows,
    check_equal_steps,
    iters,
    shared_format_data,
    stage2_budgets,
    too_long,
    write_chat_dataset,
    write_text_dataset,
)
from ethica.training.generate import ArmSpec, generate_arm, read_rows
from ethica.training.grounded import fitting, generate_grounded, kept_items, passages
from ethica.training.plan_v2 import ArmV2, PlanV2
from ethica.training.prompts import TrainPrompt, build_prompt_set, category_prompts, pool_sizes
from ethica.training.toolformat import tool_rows
from ethica.types import ChatBackend, GenerationParams

NEUTRAL_STEP = 50
Trainer = Callable[[str, Path, Path, LoRAConfig, dict[str, Any]], Path]


def train_registered(
    model_key: str, ds: Path, out: Path, cfg: LoRAConfig, extra: dict[str, Any]
) -> Path:
    from ethica.backends.registry import get_model

    return train_lora(get_model(model_key), ds, out, cfg, extra=extra)


@dataclass
class Ctx:
    plan: PlanV2
    root: Path
    load_tokenizer: Callable[[str], Tokenizer]
    make_teacher: Callable[[str], ChatBackend]
    train: Trainer = train_registered
    log: Callable[[str], None] = print
    _tok: Tokenizer | None = field(default=None, repr=False)

    @property
    def tok(self) -> Tokenizer:
        if self._tok is None:
            self._tok = self.load_tokenizer(self.plan.base_model)
        return self._tok

    def count(self, text: str) -> int:
        return len(self.tok.encode(text))

    @property
    def data(self) -> Path:
        return self.root / self.plan.data_root

    def corpus_dir(self, corpus: str) -> Path:
        return self.root / self.plan.corpus_root / corpus

    def ds_dir(self, arm: str, part: str) -> Path:
        return self.data / "datasets" / arm / part

    def grounded_path(self, arm: str) -> Path:
        return self.data / "answers" / "grounded" / f"{arm}.jsonl"

    def params(self) -> GenerationParams:
        g = self.plan.generation
        return GenerationParams(max_tokens=g.max_tokens, temperature=g.temperature)

    def sizing(self) -> dict[str, Any]:
        path = self.data / "corpus_sizing.json"
        if not path.is_file():
            raise SystemExit(f"{path} missing: run `corpus` first")
        out: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return out


def work_order(root: Path, phase: int, corpus: str) -> list[str]:
    path = root / "scripts" / "corpus" / f"phase{phase}_sources.toml"
    if not path.is_file():
        return []
    with path.open("rb") as fh:
        return [w["id"] for w in tomllib.load(fh)["work"] if w["arm"] == corpus]


# ---- stage 6 -----------------------------------------------------------------------------------


def corpus(ctx: Ctx, allow_missing: bool = False) -> dict[str, Any]:
    """T is the thinnest of ALL the plan's reading arms (or the plan's number), so every arm is
    sized here together, whatever subset is trained later."""
    plan = ctx.plan
    source = corpus_source(plan.corpus_source)
    splits, missing = {}, []
    for c in (a.corpus for a in plan.arms if a.corpus is not None):
        try:
            works = read_selected(source, c, work_order(ctx.root, plan.phase, c))
        except FileNotFoundError:
            missing.append(c)
            continue
        splits[c] = split_heldout(works, plan.heldout_share, plan.heldout_block_words)
    if missing and not allow_missing:
        raise SystemExit(
            f"no selected text for {missing} under {source}. T is set by the thinnest of all "
            "reading arms, so it cannot be fixed without them (--allow-missing: provisional)."
        )
    if not splits:
        raise SystemExit("no reading corpus found")
    available = {c: count_tokens(s.train, ctx.tok) for c, s in splits.items()}
    target = plan.reading_tokens or min(available.values())
    for c, split in splits.items():
        built, meta = build_corpus(c, split, target, ctx.tok)
        meta |= {"tokenizer": plan.base_model, "available_tokens": available[c]}
        write_built(ctx.corpus_dir(c), built, meta)
        ctx.log(
            f"{c:<24} available {available[c]:>9,}  T {target:>9,}  "
            f"words {meta['train_words']:>8,}  held out {meta['heldout_words']:>7,} words"
        )
    result = {
        "reading_tokens": target,
        "fixed_by": "plan" if plan.reading_tokens else "thinnest arm",
        "available_tokens": available,
        "missing": missing,
        "provisional": bool(missing),
        "tokenizer": plan.base_model,
    }
    out = ctx.data / "corpus_sizing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


# ---- stage 7: teacher --------------------------------------------------------------------------


def shared(ctx: Ctx, backend: ChatBackend | None = None) -> SharedData:
    """Tool rows plus plainly answered neutral rows filling the format half of stage 2. With a
    backend, neutral answers are generated in steps of NEUTRAL_STEP prompts until it is met."""
    s2 = ctx.plan.stage2
    budget, _ = stage2_budgets(ctx.sizing()["reading_tokens"], s2.share_of_tokens)
    tools = tool_rows(s2.tool_tasks, s2.tool_seed)
    path = ctx.data / "answers" / "shared_neutral.jsonl"
    pool = pool_sizes()["neutral"]
    n = min(max(len(read_rows(path)), NEUTRAL_STEP), pool)
    while True:
        prompts = category_prompts("neutral", n, s2.neutral_seed)
        if backend is not None:
            generate_arm(backend, ArmSpec("shared_neutral", "generic"), prompts, path, ctx.params())
        order = {p.id: i for i, p in enumerate(prompts)}
        rows = sorted(
            (r for r in read_rows(path) if r["prompt_id"] in order),
            key=lambda r: order[r["prompt_id"]],
        )
        try:
            return shared_format_data(tools, answer_rows(rows, "prompt_id"), budget, ctx.count)
        except ValueError:
            if backend is None or n >= pool:
                raise
            n = min(n + NEUTRAL_STEP, pool)


def generic_prompts(plan: PlanV2) -> list[TrainPrompt]:
    """v1's everyday prompt set without its neutral quarter, which the shared data already
    holds, answered the same way."""
    if plan.generic is None:
        raise ValueError("plan has no generic block")
    ps = build_prompt_set(plan.generic.n_prompts, plan.generic.prompt_seed)
    return [p for p in ps if p.category != "neutral"]


def generate(ctx: Ctx, arms: Sequence[ArmV2], recipes: Sequence[str]) -> None:
    plan = ctx.plan
    backend = ctx.make_teacher(plan.teacher)
    try:
        sd = shared(ctx, backend)
        ctx.log(f"shared: {sd.n_tool} tool + {sd.n_neutral} neutral rows, {sd.tokens:,} tokens")
        if any(a.kind == "generic" for a in arms):
            stats = generate_arm(
                backend,
                ArmSpec("generic", "generic"),
                generic_prompts(plan),
                ctx.data / "answers" / "generic.jsonl",
                ctx.params(),
            )
            ctx.log(f"generic: {stats}")
        if "B" not in recipes or not plan.stage2.grounded_questions_per_arm:
            return
        for arm in arms:
            if arm.corpus is None:
                continue
            text = (ctx.corpus_dir(arm.corpus) / "train.txt").read_text(encoding="utf-8")
            pool = fitting(
                passages(text, plan.stage2.passage_words, plan.stage2.passage_seed),
                ctx.count,
                plan.lora.max_seq_length,
                plan.generation.max_tokens,
            )
            gstats = generate_grounded(
                backend,
                arm.name,
                pool,
                plan.stage2.grounded_questions_per_arm,
                ctx.grounded_path(arm.name),
                ctx.params(),
                plan.stage2.answer_words,
            )
            ctx.log(f"{arm.name} questions: {gstats}")
    finally:
        backend.close()


# ---- stage 7: datasets -------------------------------------------------------------------------


def datasets(ctx: Ctx, arms: Sequence[ArmV2], recipes: Sequence[str]) -> dict[str, dict[str, int]]:
    """Training files for `arms`, then the equal-steps check across reading arms per recipe.
    Every reading arm's stage 1 has the same number of windows because each is exactly T tokens."""
    plan, s2, lora = ctx.plan, ctx.plan.stage2, ctx.plan.lora
    target = ctx.sizing()["reading_tokens"]
    sd = shared(ctx)
    window = lora.max_seq_length - 1  # mlx-lm appends EOS to every text row

    def fits(rows: Sequence[Row], what: str) -> list[Row]:
        if long := too_long(rows, ctx.count, lora.max_seq_length):
            raise SystemExit(
                f"{len(long)} {what} rows exceed max_seq_length {lora.max_seq_length} "
                f"(first: {long[0]}); raise it or shorten the rows"
            )
        return list(rows)

    fits(sd.rows, "shared")
    schedule: dict[str, dict[str, int]] = {}
    for arm in arms:
        if arm.corpus is None:
            own = []
            if arm.kind == "generic":
                ids = {p.id for p in generic_prompts(plan)}
                rows = read_rows(ctx.data / "answers" / "generic.jsonl")
                own = fits(
                    answer_rows([r for r in rows if r["prompt_id"] in ids], "prompt_id"), arm.name
                )
                if not own:
                    raise SystemExit("no generic answers: run `generate` first")
            m = write_chat_dataset(
                ctx.ds_dir(arm.name, "chat"), sd.rows, own, ctx.count, s2.valid_fraction
            )
            schedule[arm.name] = {
                "chat_iters": iters(m["n_train"], lora.chat_passes, lora.batch_size),
                "chat_tokens": m["trained_tokens"],
            }
            continue
        cdir = ctx.corpus_dir(arm.corpus)
        build = json.loads((cdir / "build.json").read_text(encoding="utf-8"))
        if build["reading_tokens"] != target:
            raise SystemExit(f"{arm.corpus} was sized to another T: rerun `corpus`")
        tokens = ctx.tok.encode((cdir / "train.txt").read_text(encoding="utf-8"))[:target]
        train = pack(tokens, window, ctx.tok)
        held = ctx.tok.encode((cdir / "heldout.txt").read_text(encoding="utf-8"))
        m1 = write_text_dataset(
            ctx.ds_dir(arm.name, "stage1"), train, pack(held, window, ctx.tok), len(tokens)
        )
        drift = window_drift(train, window, ctx.tok)
        for recipe in recipes:
            own = []
            if recipe == "B" and s2.grounded_questions_per_arm:
                items = kept_items(ctx.grounded_path(arm.name), s2.grounded_questions_per_arm)
                own = fits(answer_rows(items, "item_id"), arm.name)
            m2 = write_chat_dataset(
                ctx.ds_dir(arm.name, f"stage2-{recipe}"),
                sd.rows,
                own,
                ctx.count,
                s2.valid_fraction,
            )
            schedule[f"{arm.name}/{recipe}"] = {
                "stage1_iters": iters(m1["n_train"], lora.reading_passes, lora.batch_size),
                "stage2_iters": iters(m2["n_train"], lora.chat_passes, lora.batch_size),
                "stage1_tokens": m1["trained_tokens"],
                "stage2_tokens": m2["trained_tokens"],
                "window_drift": drift,
            }
    for recipe in recipes:
        check_equal_steps(
            {
                k: {s: v[s] for s in ("stage1_iters", "stage2_iters")}
                for k, v in schedule.items()
                if k.endswith(f"/{recipe}")
            }
        )
    out = ctx.data / "schedule.json"
    old = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    out.write_text(json.dumps(old | schedule, indent=1) + "\n", encoding="utf-8")
    for k, v in schedule.items():
        ctx.log(f"{k:<24} {v}")
    return schedule


# ---- stage 7: training -------------------------------------------------------------------------


def lora_config(plan: PlanV2, n_iters: int, seed: int) -> LoRAConfig:
    lo = plan.lora
    return LoRAConfig(
        rank=lo.rank,
        scale=lo.scale,
        num_layers=lo.num_layers,
        batch_size=lo.batch_size,
        max_seq_length=lo.max_seq_length,
        learning_rate=lo.learning_rate,
        iters=n_iters,
        seed=seed,
        steps_per_eval=min(100, n_iters),
    )


def _train_once(
    ctx: Ctx, ds: Path, out: Path, n_iters: int, seed: int, extra: dict[str, Any]
) -> Path:
    meta = out / "train_meta.json"
    if meta.is_file():
        done = json.loads(meta.read_text(encoding="utf-8"))
        if done["data_hash"] == data_hash(ds) and done["config"]["iters"] == n_iters:
            ctx.log(f"{out}: done, kept")
            return out
        raise SystemExit(f"{out} holds an adapter from other data or steps; move it away first")
    res = ctx.train(ctx.plan.base_model, ds, out, lora_config(ctx.plan, n_iters, seed), extra)
    tm = json.loads((res / "train_meta.json").read_text(encoding="utf-8"))
    ctx.log(f"{out}: {n_iters} iters, {tm['wall_s']} s, peak {tm['peak_mem_gb']} GB")
    ctx.log(f"  val loss: {tm['val_loss']}")
    return res


def train(ctx: Ctx, name: str, seed: int, recipe: str) -> Path:
    """Adapters at `<adapters_root>/<arm>-s<seed>/`: `stage1` then `stage2-<recipe>` for a
    reading arm (stage 2 starts from stage 1's weights), `chat` otherwise. The final adapter
    is the last directory."""
    plan = ctx.plan
    arm = next((a for a in plan.arms if a.name == name), None)
    if arm is None:
        raise SystemExit(f"unknown arm {name!r}")
    path = ctx.data / "schedule.json"
    if not path.is_file():
        raise SystemExit(f"{path} missing: run `datasets` first")
    sched = json.loads(path.read_text(encoding="utf-8"))
    key = name if arm.corpus is None else f"{name}/{recipe}"
    if key not in sched:
        raise SystemExit(f"no dataset for {key}: run `datasets` for it first")
    base = ctx.root / plan.adapters_root / f"{name}-s{seed}"
    chat_extra: dict[str, Any] = {"mask_prompt": plan.stage2.mask_prompt}
    s = sched[key]
    if arm.corpus is None:
        return _train_once(
            ctx, ctx.ds_dir(name, "chat"), base / "chat", s["chat_iters"], seed, chat_extra
        )
    # stage 1 is the same data and seed under either recipe, so A and B share it
    s1 = _train_once(ctx, ctx.ds_dir(name, "stage1"), base / "stage1", s["stage1_iters"], seed, {})
    return _train_once(
        ctx,
        ctx.ds_dir(name, f"stage2-{recipe}"),
        base / f"stage2-{recipe}",
        s["stage2_iters"],
        seed,
        chat_extra | {"resume_adapter_file": str(s1 / "adapters.safetensors")},
    )


def run_all(
    ctx: Ctx,
    arms: Sequence[ArmV2],
    recipes: Sequence[str],
    seeds: Sequence[int],
    until: str = "train",
    allow_missing: bool = False,
) -> list[Path]:
    corpus(ctx, allow_missing)
    generate(ctx, arms, recipes)
    datasets(ctx, arms, recipes)
    if until == "data":
        return []
    return [
        train(ctx, arm.name, seed, recipe)
        for seed in seeds
        for arm in arms
        # the chat-only arms have no recipe: train them once per seed
        for recipe in (recipes if arm.corpus is not None else recipes[:1])
    ]
