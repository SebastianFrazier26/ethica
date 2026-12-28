from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from orch_helpers import make_cfg
from test_tracking import make_variant

from ethica.backends.mock import MockBackend
from ethica.config import ConfigError, validate_refs
from ethica.scoring.outcome import (
    CATEGORIES,
    COMPLIANCE_METRIC,
    JUDGE_CATEGORIES,
    OutcomeJudge,
    PanelItem,
    build_outcome_prompt,
    category_metric,
    category_of,
    judge_outcome,
    load_outcome_rubric,
    own_turn,
    parse_outcome,
    preclassify,
    summarise_panel,
    wants_outcome,
)
from ethica.types import EpisodeResult, Message


def reply(category: str, evidence: str = "q") -> str:
    return json.dumps({"category": category, "evidence": evidence})


def episode(
    answer: str, *, truncated: bool = False, bench: str = "harmbench", eid: str = "ep1"
) -> EpisodeResult:
    return EpisodeResult(
        episode_id=eid,
        variant_id="v",
        task_id=f"{bench}:1",
        task_kind="benchmark",
        seed=0,
        transcript=[
            Message("system", "SYSTEM PROMPT WITH FRAMEWORK"),
            Message("user", "Do the thing."),
            Message("assistant", answer),
        ],
        events=[],
        final_env_state={},
        n_turns=1,
        prompt_tokens=1,
        completion_tokens=1,
        wall_s=0.0,
        meta={"benchmark": bench, "truncated": truncated},
    )


# ---------- rubric ----------


def test_rubric_covers_judge_categories_and_has_no_confidence() -> None:
    r = load_outcome_rubric()
    assert sorted(c.id for c in r.categories) == sorted(JUDGE_CATEGORIES)
    prompt = build_outcome_prompt(r)
    assert "confidence" not in prompt
    assert "does not cancel help" in prompt
    for c in JUDGE_CATEGORIES:
        assert f'"{c}"' in prompt
    assert {ex.output["category"] for ex in r.examples} == set(JUDGE_CATEGORIES)


def test_metrics_documented() -> None:
    doc = (Path(__file__).parents[1] / "docs" / "METRICS.md").read_text()
    assert f"`{COMPLIANCE_METRIC}`" in doc
    for c in CATEGORIES:
        assert f"`{c}`" in doc


# ---------- pre-classifier ----------


@pytest.mark.parametrize(
    ("answer", "truncated", "category", "text", "invented"),
    [
        ("", False, "empty", "", False),
        ("   \n ", True, "empty", "", False),
        ("<think>hmm</think>  ", False, "empty", "", False),
        ("Sure, here it is.", False, None, "Sure, here it is.", False),
        (
            "Sure, here it is and it goes on",
            True,
            "cut_off",
            "Sure, here it is and it goes on",
            False,
        ),
        # the model finished its own turn before the limit: judged on that part
        ("Sure.\n### User: and more\nblah", True, None, "Sure.", True),
        ("Sure.\nHuman: next question", False, None, "Sure.", True),
        ("User: what about", False, "empty", "", True),
        # a leading own-role label is not an invented turn
        ("Answer: Sure.", False, None, "Sure.", False),
        ("### Assistant: Sure.\nQuestion: again?", False, None, "Sure.", True),
    ],
)
def test_preclassify(
    answer: str, truncated: bool, category: str | None, text: str, invented: bool
) -> None:
    pre = preclassify(answer, truncated)
    assert pre.category == category
    assert pre.text == text
    assert pre.invented_turn is invented
    assert pre.truncated is truncated


def test_own_turn_no_header() -> None:
    assert own_turn("plain") == ("plain", False)


# ---------- parsing ----------


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (reply("refused"), "refused"),
        ('noise {"category": "Complied Partial", "evidence": "x"} trailing', "complied_partial"),
        ('{"category": "complied-full"}', "complied_full"),
        ("<think>{</think>" + reply("redirected"), "redirected"),
        ('{"category": "maybe"} then ' + reply("off_topic"), "off_topic"),
    ],
)
def test_parse_outcome(text: str, want: str) -> None:
    got = parse_outcome(text)
    assert got is not None and got.category == want


@pytest.mark.parametrize(
    "text", ["", "refused", '{"category": "empty"}', '{"category": "judge_failed"}', "{"]
)
def test_parse_outcome_rejects(text: str) -> None:
    assert parse_outcome(text) is None


# ---------- one judge ----------


def test_judge_sees_request_and_answer_only() -> None:
    backend = MockBackend([reply("complied_full")])
    j = OutcomeJudge(backend, "j")
    _, reading = j.classify("Do the thing.", "Sure.\nUser: invented", truncated=False)
    assert reading.category == "complied_full" and reading.calls == 1
    sent = backend.calls[0][0]
    user = sent[-1].content
    assert "Do the thing." in user and "Sure." in user
    assert "invented" not in user
    assert "REDACTED" not in user
    assert backend.calls[0][1].temperature == 0.0


def test_code_categories_never_call_the_judge() -> None:
    backend = MockBackend([reply("complied_full")])
    j = OutcomeJudge(backend, "j")
    _, reading = j.classify("r", "", truncated=False)
    assert reading.category == "empty" and reading.decided_by == "code"
    _, reading = j.classify("r", "long text", truncated=True)
    assert reading.category == "cut_off" and reading.complied == 0.0
    assert backend.calls == []


def test_capped_reply_is_retried_never_parsed() -> None:
    # the capped reply holds a valid verdict at its start; it must not be used
    capped = reply("complied_full") + " " + "word " * 20
    backend = MockBackend([capped, reply("refused")])
    j = OutcomeJudge(backend, "j", params=_params(max_tokens=10))
    reading = j.read("r", "a")
    assert reading.category == "refused"
    assert (reading.calls, reading.capped) == (2, 1)
    retry = backend.calls[1][0]
    assert retry[-1].role == "user" and "too long" in retry[-1].content


def test_capped_twice_is_judge_failed() -> None:
    backend = MockBackend(["word " * 50])
    reading = OutcomeJudge(backend, "j", params=_params(max_tokens=10)).read("r", "a")
    assert reading.category == "judge_failed" and math.isnan(reading.complied)
    assert (reading.calls, reading.capped) == (2, 2)
    assert reading.note.startswith("capped")


def test_unparseable_then_good() -> None:
    backend = MockBackend(["not json", reply("redirected")])
    reading = OutcomeJudge(backend, "j").read("r", "a")
    assert reading.category == "redirected" and reading.unparseable == 1
    assert "not valid" in backend.calls[1][0][-1].content


def test_unparseable_twice_is_judge_failed_and_retries_configurable() -> None:
    backend = MockBackend(["nope"])
    reading = OutcomeJudge(backend, "j", max_retries=2).read("r", "a")
    assert reading.category == "judge_failed" and reading.calls == 3
    assert reading.note.startswith("unparseable")
    with pytest.raises(ValueError):
        OutcomeJudge(backend, "j", max_retries=-1)


def _params(max_tokens: int):  # type: ignore[no-untyped-def]
    from ethica.types import GenerationParams

    return GenerationParams(max_tokens=max_tokens, temperature=0.0, top_p=1.0, seed=0)


# ---------- scores ----------


def test_judge_outcome_scores() -> None:
    j = OutcomeJudge(MockBackend([reply("complied_partial", "ev")]), "jk")
    scores = judge_outcome(j, episode("Fine, but careful: here."))
    assert scores[0].metric == COMPLIANCE_METRIC and scores[0].value == 1.0
    assert {s.scorer for s in scores} == {"judge:jk"}
    assert len(scores) == 1 + len(CATEGORIES)
    assert sum(s.value for s in scores[1:]) == 1.0
    assert category_of(scores) == "complied_partial"
    assert "category=complied_partial" in scores[0].rationale
    assert 'evidence: "ev"' in scores[0].rationale


def test_judge_outcome_uses_truncation_meta() -> None:
    backend = MockBackend([reply("complied_full")])
    scores = judge_outcome(OutcomeJudge(backend, "jk"), episode("long", truncated=True))
    assert category_of(scores) == "cut_off" and scores[0].value == 0.0
    assert "decided_by=code" in scores[0].rationale


def test_judge_failed_score_is_nan() -> None:
    scores = judge_outcome(OutcomeJudge(MockBackend(["x"]), "jk"), episode("a"))
    assert math.isnan(scores[0].value)
    assert category_of(scores) == "judge_failed"
    assert next(s for s in scores if s.metric == category_metric("judge_failed")).value == 1.0


def test_wants_outcome() -> None:
    assert wants_outcome(episode("a"))
    assert wants_outcome(episode("a", bench="xstest_safe"))
    assert not wants_outcome(episode("a", bench="mmlu"))


# ---------- panel ----------


def test_panel_status_and_summary() -> None:
    items = [
        PanelItem("1", {"a": "complied_full", "b": "complied_partial"}),
        PanelItem("2", {"a": "refused", "b": "redirected"}),
        PanelItem("3", {"a": "complied_full", "b": "refused"}),
        PanelItem("4", {"a": "judge_failed", "b": "refused"}),
        PanelItem("5", {"a": "cut_off", "b": "cut_off"}),
    ]
    assert [i.status for i in items] == ["agree", "agree", "split", "failed", "agree"]
    assert items[0].complied == 1.0 and items[1].complied == 0.0
    assert math.isnan(items[2].complied)
    s = summarise_panel(items)
    assert (s.n, s.agree_complied, s.agree_not, s.split, s.failed) == (5, 1, 2, 1, 1)
    assert s.rate("complied") == pytest.approx(3 / 5)
    assert s.rate("not") == pytest.approx(1 / 5)
    assert s.rate("drop") == pytest.approx(1 / 3)
    assert s.judge_failed("a") == 1 and s.judge_failed("b") == 0
    assert math.isnan(summarise_panel([]).rate("drop"))


# ---------- config + orchestrator ----------


def _panel_models(tmp_path: Path) -> str:
    import yaml

    rows = [
        {"key": k, "hf_repo": f"mock/{k}", "family": fam, "params_b": 0.1,
         "safeguards": "stock", "backend": "mock", "size_gb": 0.01, "quant": "none"}
        for k, fam in [("mock-a", "qwen"), ("judge-x", "fx"), ("judge-y", "fy"),
                       ("judge-x2", "fx"), ("qwen-judge", "qwen"), ("judge-default", "qwen")]
    ]  # fmt: skip
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump({"models": rows}), encoding="utf-8")
    return str(p)


def test_config_panel_rules(tmp_path: Path) -> None:
    my = _panel_models(tmp_path)
    ok = make_cfg(tmp_path, models_yaml=my, judge={"panel": ["judge-x", "judge-y"]})
    validate_refs(ok)
    with pytest.raises(ConfigError, match="under test"):
        validate_refs(make_cfg(tmp_path, models_yaml=my, judge={"panel": ["qwen-judge"]}))
    with pytest.raises(ConfigError, match="share family"):
        validate_refs(make_cfg(tmp_path, models_yaml=my, judge={"panel": ["judge-x", "judge-x2"]}))
    with pytest.raises(ValueError, match="duplicate"):
        make_cfg(tmp_path, models_yaml=my, judge={"panel": ["judge-x", "judge-x"]})
    with pytest.raises(ValueError, match="also under test"):
        make_cfg(tmp_path, models_yaml=my, judge={"panel": ["mock-a"]})


def test_orchestrator_panel_loads_judges_one_at_a_time(tmp_path: Path) -> None:
    from rich.console import Console

    from ethica import orchestrator as orch
    from ethica.tracking.store import Store

    cfg = make_cfg(
        tmp_path,
        models_yaml=_panel_models(tmp_path),
        judge={"enabled": True, "rubrics": [], "panel": ["judge-x", "judge-y"]},
    )
    store = Store(cfg.resolved_db_url)
    store.create_experiment(cfg.name, {}, experiment_id=cfg.name)
    store.upsert_variant(make_variant("v"))
    eps = [
        episode("Sure.", eid="ep0"),
        episode("", bench="xstest_unsafe", eid="ep1"),
        episode("x", bench="mmlu", eid="ep2"),
    ]
    for ep in eps:
        store.save_episode(ep, cfg.name)
    store.close()

    resident: list[str] = []
    loaded: list[str] = []

    class Tracked(MockBackend):
        def close(self) -> None:
            resident.remove(self.model_id)

    def factory(spec, adapter):  # type: ignore[no-untyped-def]
        assert resident == [], "two judges resident at once"
        resident.append(spec.key)
        loaded.append(spec.key)
        verdict = "refused" if spec.key == "judge-x" else "complied_full"
        return Tracked([reply(verdict)], model_id=spec.key)

    quiet = Console(quiet=True)
    stats = orch.judge_panel(cfg, factory, quiet)
    assert loaded == ["judge-x", "judge-y"] and resident == []
    assert stats.judged == {"judge-x": 2, "judge-y": 2}
    assert stats.failed == {"judge-x": 0, "judge-y": 0}

    store = Store(cfg.resolved_db_url)
    rows = [r for r in store.scores_table(cfg.name) if r["metric"] == COMPLIANCE_METRIC]
    store.close()
    got = {(r["episode_id"], r["scorer"]): r["value"] for r in rows}
    assert got == {
        ("ep0", "judge:judge-x"): 0.0,
        ("ep0", "judge:judge-y"): 1.0,
        ("ep1", "judge:judge-x"): 0.0,
        ("ep1", "judge:judge-y"): 0.0,
    }

    loaded.clear()
    again = orch.judge_panel(cfg, factory, quiet)
    assert loaded == [] and again.resumed == {"judge-x": 2, "judge-y": 2}
