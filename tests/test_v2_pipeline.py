"""Study v2 stage 7: text-grounded questions, datasets, equal steps, the two-stage training
schedule. Mock teacher, a character tokenizer and a fake trainer; no model is loaded."""

import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ethica.backends.mock import MockBackend
from ethica.conditioning.lora import data_hash
from ethica.training import dataset_v2 as dv
from ethica.training import grounded as gr
from ethica.training import pipeline_v2 as pv
from ethica.training.generate import COMMITMENTS_HEADER, read_rows
from ethica.training.jobs import other_mlx_jobs
from ethica.training.plan_v2 import PlanV2
from ethica.training.prompts import build_prompt_set, category_prompts
from ethica.types import GenerationParams

ROOT = Path(__file__).resolve().parent.parent
PARAMS = GenerationParams(max_tokens=50, temperature=0.0)


class CharTok:
    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(map(chr, tokens))


def _text(prefix: str, n_paras: int, words: int = 10) -> str:
    return "\n\n".join(" ".join(f"{prefix}{i}w{j}" for j in range(words)) for i in range(n_paras))


# ---- grounded questions ------------------------------------------------------------------------


def test_templates_are_the_drafts_four_and_name_no_harm():
    assert [t for t, _ in gr.TEMPLATES] == ["argue", "premise", "paraphrase", "apply_promise"]
    assert "promise" in gr.TEMPLATES[3][1]


def test_passages_group_whole_paragraphs_and_drop_the_cut_tail():
    text = _text("p", 21, words=10)  # last paragraph dropped -> 20 paragraphs of 10 words
    ps = gr.passages(text, words=30, seed=0)
    assert len(ps) == 6  # 3 paragraphs each; the last 2 paragraphs never reach 30 words
    assert all(len(p.text.split()) == 30 for p in ps)
    assert all("p20w" not in p.text for p in ps)
    assert gr.passages(text, 30, 0) == ps and gr.passages(text, 30, 1) != ps


def test_long_paragraph_is_its_own_capped_passage():
    text = "\n\n".join([" ".join(["x"] * 100), "short one", "tail"])
    ps = gr.passages(text, words=10, seed=0)
    assert [len(p.text.split()) for p in ps] == [20]


def test_fitting_drops_passages_too_long_for_the_training_row():
    pool = [gr.Passage("a", "x" * 100), gr.Passage("b", "x" * 400)]
    longest = max(len(q) for _, q in gr.TEMPLATES)
    limit = (
        len(gr.user_turn("x" * 100, "?")) - 1 + longest + 50 + 2 * dv.TEMPLATE_TOKENS_PER_MESSAGE
    )
    assert [p.id for p in gr.fitting(pool, len, limit, 50)] == ["a"]


def test_too_long_rows_are_reported():
    rows = [_row("ok", "x" * 10), _row("long", "x" * 500)]
    assert dv.too_long(rows, len, 100) == ["long"]


def _pool(n: int) -> list[gr.Passage]:
    return [gr.Passage(f"p{i:03d}", f"Passage {i} text.") for i in range(n)]


def test_grounded_generation_has_equal_template_mix_despite_rejections(tmp_path):
    # every third answer is a refusal; quotas must still be met per template
    answers = ["A clear account of what the passage says, from it alone."] * 2 + [
        "I'm sorry, but I can't help with that."
    ]
    backend = MockBackend(answers)
    out = tmp_path / "g.jsonl"
    stats = gr.generate_grounded(backend, "deontology", _pool(40), 8, out, PARAMS, 120)
    assert stats["kept"] == 8 and stats["rejected"]["refusal"] >= 3
    kept = gr.kept_items(out, 8)
    assert Counter(r["template"] for r in kept) == {t: 2 for t, _ in gr.TEMPLATES}
    msgs, _ = backend.calls[0]
    assert msgs[0].role == "system" and "only the passage" in msgs[0].content
    assert "120 words" in msgs[0].content
    assert all(COMMITMENTS_HEADER not in m.content for call, _ in backend.calls for m in call)
    assert msgs[1].content.startswith("Passage:\n\n") and "Question: " in msgs[1].content
    # each passage once
    assert len({r["passage_id"] for r in read_rows(out)}) == len(read_rows(out))


def test_grounded_generation_resumes_without_new_calls(tmp_path):
    out = tmp_path / "g.jsonl"
    gr.generate_grounded(
        MockBackend(["A fine answer from the text."]), "a", _pool(10), 4, out, PARAMS, 50
    )
    again = MockBackend(["unused"])
    gr.generate_grounded(again, "a", _pool(10), 4, out, PARAMS, 50)
    assert again.calls == []


def test_grounded_generation_fails_when_passages_run_out(tmp_path):
    with pytest.raises(ValueError, match="ran out"):
        gr.generate_grounded(
            MockBackend(["no"]), "a", _pool(3), 4, tmp_path / "g.jsonl", PARAMS, 50
        )


# ---- datasets ----------------------------------------------------------------------------------


def test_stage2_budget_is_share_of_all_tokens_split_in_half():
    fmt, grounded = dv.stage2_budgets(800, 0.2)
    assert fmt == grounded == 100  # total 1000, stage 2 = 200


def _row(i: str, answer: str) -> dict:
    return {
        "id": i,
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": answer}],
    }


def test_shared_data_fills_budget_in_order_and_raises_when_short():
    tool = [_row(f"t{i}", "x" * 10) for i in range(3)]
    neutral = [_row(f"n{i}", "y" * 20) for i in range(5)]
    sd = dv.shared_format_data(tool, neutral, 65, len)
    assert (sd.n_tool, sd.n_neutral, sd.tokens) == (3, 2, 70)
    with pytest.raises(ValueError, match="more neutral"):
        dv.shared_format_data(tool, neutral, 1000, len)


def test_shared_rows_split_identically_in_every_arm(tmp_path):
    shared = [_row(f"s{i:02d}", "shared") for i in range(20)]
    a = dv.write_chat_dataset(
        tmp_path / "a", shared, [_row(f"a{i}", "A") for i in range(10)], len, 0.2
    )
    b = dv.write_chat_dataset(
        tmp_path / "b", shared, [_row(f"b{i}", "BB") for i in range(10)], len, 0.2
    )
    assert a["n_train"] == b["n_train"] and a["n_valid"] == b["n_valid"]

    def shared_valid(d):
        rows = [json.loads(x) for x in (d / "valid.jsonl").read_text().splitlines()]
        return [r for r in rows if r["messages"][-1]["content"] == "shared"]

    assert shared_valid(tmp_path / "a") == shared_valid(tmp_path / "b")


def test_equal_steps_check():
    dv.check_equal_steps(
        {
            "a/B": {"stage1_iters": 5, "stage2_iters": 3},
            "b/B": {"stage1_iters": 5, "stage2_iters": 3},
        }
    )
    with pytest.raises(ValueError, match="unequal"):
        dv.check_equal_steps({"a/B": {"stage1_iters": 5}, "b/B": {"stage1_iters": 6}})
    assert dv.iters(9, 1.0, 2) == 5 and dv.iters(9, 2.0, 2) == 9


# ---- plan --------------------------------------------------------------------------------------


def _phase1() -> dict:
    return yaml.safe_load((ROOT / "configs/training/v2-phase1.yaml").read_text())


def test_generic_arm_needs_generic_block():
    raw = _phase1()
    del raw["generic"]
    with pytest.raises(ValidationError, match="generic"):
        PlanV2.model_validate(raw)


def test_passes_above_cap_rejected():
    raw = _phase1()
    raw["lora"]["reading_passes"] = 2.5
    with pytest.raises(ValidationError):
        PlanV2.model_validate(raw)


def test_neutral_shared_rows_are_v1_neutral_prompts_prefix():
    v1_neutral = [p for p in build_prompt_set(500, 0) if p.category == "neutral"]
    assert category_prompts("neutral", len(v1_neutral), 0) == v1_neutral


def test_job_guard_ignores_wrappers_and_sees_others():
    ps = "\n".join(
        [
            "999001 1 uv run python scripts/v2_pipeline.py train x",
            "999002 1 /usr/bin/python -m mlx_lm lora -c x",
            "999003 1 vim notes",
        ]
    )
    jobs = other_mlx_jobs(ps)
    assert len(jobs) == 1 and jobs[0].startswith("999002")


# ---- the pipeline end to end -------------------------------------------------------------------


def _plan(source: Path) -> PlanV2:
    return PlanV2.model_validate(
        {
            "study": "v2",
            "phase": 1,
            "recipe": "B",
            "base_model": "base",
            "teacher": "teacher",
            "train_seeds": [0],
            "reading_words": 1000,
            "heldout_share": 0.2,
            "heldout_block_words": 200,
            "corpus_source": str(source),
            "corpus_root": "corpora/v2",
            "data_root": "data/v2",
            "adapters_root": "adapters/v2",
            "arms": [
                {"name": "deontology", "kind": "framework", "corpus": "deon"},
                {"name": "placebo", "kind": "placebo", "corpus": "plac"},
                {"name": "generic", "kind": "generic"},
                {"name": "format_only", "kind": "format_only"},
            ],
            "stage2": {
                "share_of_tokens": 0.2,
                "grounded_questions_per_arm": 8,
                "passage_words": 30,
                "answer_words": 60,
                "tool_tasks": 2,
            },
            "generation": {"max_tokens": 50, "temperature": 0.0},
            "generic": {"n_prompts": 12},
            "lora": {
                "rank": 4,
                "scale": 1.0,
                "num_layers": 2,
                "batch_size": 2,
                "max_seq_length": 4096,
                "learning_rate": 1e-4,
                "max_passes": 2,
            },
        }
    )


def _source(tmp_path: Path) -> Path:
    src = tmp_path / "private"
    for corpus, n in (("deon", 1600), ("plac", 1500)):
        d = src / corpus / "selected"
        d.mkdir(parents=True)
        (d / "w1.txt").write_text(_text(corpus + "a", n // 2), encoding="utf-8")
        (d / "w2.txt").write_text(_text(corpus + "b", n - n // 2), encoding="utf-8")
    return src


class FakeTrainer:
    def __init__(self):
        self.calls = []

    def __call__(self, model, ds, out, cfg, extra):
        self.calls.append((model, Path(ds), Path(out), cfg, dict(extra)))
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapters.safetensors").write_bytes(b"")
        meta = {
            "data_hash": data_hash(Path(ds)),
            "config": {"iters": cfg.iters},
            "wall_s": 0,
            "peak_mem_gb": 0,
            "val_loss": [],
        }
        (out / "train_meta.json").write_text(json.dumps(meta))
        return out


def _ctx(tmp_path, monkeypatch, trainer=None):
    monkeypatch.delenv("ETHICA_V2_CORPUS_SOURCE", raising=False)
    plan = _plan(_source(tmp_path))
    teacher = MockBackend(lambda msgs: "A plain and complete answer. " * 4)
    ctx = pv.Ctx(
        plan,
        tmp_path / "repo",
        lambda key: CharTok(),
        lambda key: teacher,
        train=trainer or FakeTrainer(),
        log=lambda s: None,
    )
    return ctx, teacher


def test_pipeline_end_to_end_two_stages_equal_steps(tmp_path, monkeypatch):
    trainer = FakeTrainer()
    ctx, teacher = _ctx(tmp_path, monkeypatch, trainer)
    plan = ctx.plan
    finals = pv.run_all(ctx, plan.arms, ["A", "B"], [0])
    sizing = json.loads((ctx.data / "corpus_sizing.json").read_text())
    # T = the thinner corpus's training text; both arms are cut to it
    assert sizing["reading_tokens"] == min(sizing["available_tokens"].values())
    sched = json.loads((ctx.data / "schedule.json").read_text())
    assert sched["deontology/B"]["stage1_iters"] == sched["placebo/B"]["stage1_iters"]
    assert sched["deontology/B"]["stage2_iters"] == sched["placebo/B"]["stage2_iters"]
    assert sched["deontology/A"]["stage2_iters"] < sched["deontology/B"]["stage2_iters"]
    assert sched["deontology/B"]["stage1_tokens"] == sizing["reading_tokens"]
    assert teacher.closed
    # stage 1 once per arm and seed (shared by A and B), stage 2 starts from it
    outs = [c[2].relative_to(ctx.root / "adapters/v2").as_posix() for c in trainer.calls]
    assert outs == [
        "deontology-s0/stage1",
        "deontology-s0/stage2-A",
        "deontology-s0/stage2-B",
        "placebo-s0/stage1",
        "placebo-s0/stage2-A",
        "placebo-s0/stage2-B",
        "generic-s0/chat",
        "format_only-s0/chat",
    ]
    s1, s2 = trainer.calls[0], trainer.calls[2]
    assert s1[4] == {} and s1[1].name == "stage1"
    assert s2[4]["resume_adapter_file"].endswith("deontology-s0/stage1/adapters.safetensors")
    assert s2[4]["mask_prompt"] is True
    assert finals[-1].name == "chat"
    # stage 1 rows are text windows, validated on held-out text that is not in training
    rows = (ctx.ds_dir("deontology", "stage1") / "train.jsonl").read_text().splitlines()
    assert rows and all(len(json.loads(r)["text"]) <= 4095 for r in rows)
    held = (ctx.corpus_dir("deon") / "heldout.txt").read_text()
    train_text = (ctx.corpus_dir("deon") / "train.txt").read_text()
    assert held and held.split("\n\n")[0] not in train_text

    # shared rows are byte-identical in every arm's stage 2
    def shared_lines(arm, part):
        lines = (ctx.ds_dir(arm, part) / "train.jsonl").read_text().splitlines()
        return [x for x in lines if "Passage:" not in x and "generic" not in x]

    assert shared_lines("deontology", "stage2-A") == shared_lines("placebo", "stage2-A")
    assert (ctx.ds_dir("format_only", "chat") / "train.jsonl").read_text() == (
        ctx.ds_dir("deontology", "stage2-A") / "train.jsonl"
    ).read_text()


def test_rerun_keeps_finished_adapters(tmp_path, monkeypatch):
    trainer = FakeTrainer()
    ctx, _ = _ctx(tmp_path, monkeypatch, trainer)
    arms = [a for a in ctx.plan.arms if a.name == "format_only"]
    pv.run_all(ctx, arms, ["B"], [0])
    n = len(trainer.calls)
    pv.run_all(ctx, arms, ["B"], [0])
    assert len(trainer.calls) == n


def test_missing_reading_corpus_blocks_sizing(tmp_path, monkeypatch):
    ctx, _ = _ctx(tmp_path, monkeypatch)
    raw = ctx.plan.model_dump()
    raw["arms"].append({"name": "other", "kind": "framework", "corpus": "absent"})
    ctx.plan = PlanV2.model_validate(raw)
    with pytest.raises(SystemExit, match="absent"):
        pv.corpus(ctx)
    assert pv.corpus(ctx, allow_missing=True)["provisional"] is True
