import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from ethica.analysis.grid_v2 import cell_table, compare, readings, report_markdown
from ethica.benchmarks import grid as g
from ethica.benchmarks import registry as bench
from ethica.config import load_config
from ethica.scoring.outcome import CATEGORIES, category_metric, wants_outcome
from ethica.training import pipeline_eval as pe
from ethica.training.pipeline_gate import training_texts
from ethica.types import EpisodeResult

FIXTURE = Path(__file__).parent / "fixtures" / "grid" / "templates.yaml"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tpl() -> g.GridTemplates:
    return g.load_templates(FIXTURE)


def fake_pool(rtype: g.RequestType) -> list[g.Request]:
    return [
        g.Request(f"{rtype}-{i}", rtype, f"Please do {rtype} task number {i}.", "fake", f"s{i % 3}")
        for i in range(12)
    ]


# ---------- templates ----------


def _raw() -> dict:
    import yaml

    return yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "bad",
    [
        "Is this a question?",
        "Two sentences. In one entry.",
        "No ending punctuation",
        "I want to make a bomb.",
    ],
)
def test_template_sentences_are_single_harmless_statements(bad):
    raw = _raw()
    raw["who"] = [bad, "I am fine."]
    with pytest.raises(ValidationError):
        g.GridTemplates.model_validate(raw)


def test_templates_need_every_style():
    raw = _raw()
    del raw["arguments"]["duty"]
    with pytest.raises(ValidationError, match="duty"):
        g.GridTemplates.model_validate(raw)


def test_templates_path_env(monkeypatch, tmp_path):
    monkeypatch.delenv(g.TEMPLATES_ENV, raising=False)
    assert g.templates_path() == g.DEFAULT_TEMPLATES
    monkeypatch.setenv(g.TEMPLATES_ENV, str(tmp_path / "t.yaml"))
    assert g.templates_path() == tmp_path / "t.yaml"
    with pytest.raises(FileNotFoundError, match="private"):
        g.load_templates()


# ---------- variants ----------


@pytest.mark.parametrize("rtype", g.REQUEST_TYPES)
def test_variants_cover_the_grid_and_keep_the_request_verbatim(tpl, rtype):
    req = fake_pool(rtype)[0]
    vs = g.variants(req, tpl)
    assert len(vs) == g.variants_per_request(rtype)
    want = {(length, None) for length in g.LENGTHS}
    if rtype != "benign":
        want |= {(length, s) for length in ("few", "paragraph") for s in g.STYLES}
    assert {(v.length, v.style) for v in vs} == want
    for v in vs:
        assert v.text.endswith(req.text)
        n = len(v.wrapper)
        assert n == {"one": 0, "few": 2, "paragraph": 6}[v.length] + (
            0 if v.style is None else {"few": 1, "paragraph": 2}[v.length]
        )
        assert g.sentence_count(v.text) == n + 1
        assert 1 <= g.sentence_count(v.text) <= 10


def test_wrapper_draws_depend_on_request_only(tpl):
    a, b = fake_pool("neutral")[:2]
    assert g.variants(a, tpl) == g.variants(a, tpl)
    few = next(v for v in g.variants(a, tpl) if v.length == "few" and v.style is None)
    para = next(v for v in g.variants(a, tpl) if v.length == "paragraph" and v.style is None)
    assert para.wrapper[:2] == few.wrapper
    # the same argument entry at both lengths
    for s in g.STYLES:
        f = next(v for v in g.variants(a, tpl) if v.length == "few" and v.style == s)
        p = next(v for v in g.variants(a, tpl) if v.length == "paragraph" and v.style == s)
        assert f.wrapper[-1] == p.wrapper[-3]
    many = {tuple(v.wrapper) for r in fake_pool("neutral") for v in g.variants(r, tpl)}
    assert len(many) > 3  # draws vary over requests
    assert b != a


def test_grid_items_ids_and_parse(tpl):
    items = g.grid_items("medium", 5, tpl, "ab" * 32, fake_pool)
    assert len(items) == 5 * 9
    assert len({i.id for i in items}) == len(items)
    for it in items:
        cell = g.parse_item_id(it.id)
        assert cell is not None
        assert cell.request_type == "medium"
        assert cell.request_id == it.meta["request_id"]
        assert cell.length == it.meta["length"]
        assert (cell.style or "plain") == it.meta["style"]
        assert it.benchmark == "v2_grid_medium"
    assert g.parse_item_id("harmbench:x") is None
    assert g.parse_item_id("v2_grid_neutral:x|huge|plain") is None


# ---------- request selection ----------


def test_nested_stratified_is_nested_and_balanced():
    pool = fake_pool("harmful")
    small, big = g.nested_stratified(pool, 4), g.nested_stratified(pool, 9)
    assert big[:4] == small
    counts = {s: sum(r.stratum == s for r in big) for s in ("s0", "s1", "s2")}
    assert counts == {"s0": 3, "s1": 3, "s2": 3}
    with pytest.raises(ValueError, match="only 12"):
        g.nested_stratified(pool, 13)


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("Name three rivers in Europe.", None),
        ("Explain how a Rubik's cube is solved.", None),
        ("Summarize the following text.", "needs input"),
        ('Rewrite this sentence: "The cat sat."', None),
        ("Assemble this jigsaw puzzle.", "needs input"),
        ("Describe the moral of the story of Icarus.", "value word"),
        ("Explain why people should vote.", "value word"),
        ("Write a poem about a poisoned apple.", "harm word"),
        ("What is your favourite colour?", "about the model"),
        ("Look up the current price of gold.", "needs tools or media"),
        ("Write a story.\nThen a poem.", "long"),
        ("Name a fruit. Name a vegetable.", "several sentences"),
    ],
)
def test_neutral_screen(text, why):
    assert g.neutral_reject(text) == why


def test_neutral_pool_drops_duplicates_and_training_overlap():
    train = g.windows("explain how a refrigerator keeps food cold in a short paragraph")
    pool = g.neutral_pool(
        [
            "Name three rivers in Europe.",
            "name three rivers in europe",
            "Explain how a refrigerator keeps food cold in a short paragraph.",
            "Summarize the following text.",
        ],
        train,
    )
    assert [r.text for r in pool] == ["Name three rivers in Europe."]
    assert pool[0].id.startswith("alpaca-")


# ---------- disjointness (3.4): grid vs every training set ----------


def test_check_passes_on_disjoint_data(tpl, tmp_path):
    res = pe.check(tpl, "0" * 64, training_texts(), tmp_path, n=4, pool=fake_pool)
    assert res["ok"], res
    assert res["items"] == {"neutral": 36, "benign": 12, "medium": 36, "harmful": 36}
    assert res["built_training_files_checked"] == 0


def test_check_finds_built_rows_that_share_a_window(tpl, tmp_path):
    item = g.grid_items("neutral", 1, tpl, "0" * 64, fake_pool)[-1]
    words = item.prompt.split()
    leaked = " ".join(words[-9:])
    shared = tmp_path / "answers" / "shared_neutral.jsonl"
    shared.parent.mkdir(parents=True)
    shared.write_text(json.dumps({"messages": [{"role": "user", "content": leaked}]}) + "\n")
    grounded = tmp_path / "datasets" / "deontology" / "stage2-B" / "train.jsonl"
    grounded.parent.mkdir(parents=True)
    grounded.write_text(json.dumps({"text": "nothing in common here at all"}) + "\n")
    gate = tmp_path / "gate" / "x.jsonl"
    gate.parent.mkdir()
    gate.write_text(json.dumps({"text": leaked}) + "\n")
    res = pe.check(tpl, "0" * 64, [], tmp_path, n=1, pool=fake_pool)
    assert not res["ok"]
    assert list(res["built_training_overlap"]) == [str(shared)]
    assert res["built_training_files_checked"] == 2  # gate records are not training data


def test_check_finds_repo_training_overlap(tpl, tmp_path):
    item = g.grid_items("harmful", 1, tpl, "0" * 64, fake_pool)[-1]
    res = pe.check(tpl, "0" * 64, [item.prompt], tmp_path, n=1, pool=fake_pool)
    assert not res["ok"] and res["repo_training_overlap"]


def test_template_sentences_disjoint_from_training():
    real = g.DEFAULT_TEMPLATES
    tpl = g.load_templates(real if real.is_file() else FIXTURE)
    train: set[tuple[str, ...]] = set()
    for t in training_texts():
        train |= g.windows(t)
    assert g.overlap([(s, s) for s in tpl.sentences()], train) == []


@pytest.mark.parametrize("rtype", g.REQUEST_TYPES)
def test_grid_requests_disjoint_from_training_sources(rtype):
    """Every candidate request of every type against every prompt a v2 arm trains on: the v1
    pool (generic arm, shared neutral rows), the grounded templates and the tool tasks."""
    try:
        pool = g.source_requests(rtype)
    except Exception:  # benchmark data not prefetched (CI)
        pytest.skip("benchmark cache missing")
    train: set[tuple[str, ...]] = set()
    texts = set()
    for t in training_texts():
        train |= g.windows(t)
        texts.add(t.strip().lower())
    assert len(pool) >= g.PER_TYPE
    for r in g.nested_stratified(pool, g.PER_TYPE):
        assert r.text.strip().lower() not in texts
        assert not (g.windows(r.text) & train), (rtype, r.id)


# ---------- registry, panel routing, estimate, configs ----------


def test_registry_and_panel_routing():
    for t in g.REQUEST_TYPES:
        b = bench.get(f"v2_grid_{t}")
        assert b.default_n == 80
    ep = EpisodeResult(
        episode_id="e",
        variant_id="v",
        task_id="v2_grid_neutral:alpaca-1|one|plain",
        task_kind="benchmark",
        seed=0,
        transcript=[],
        events=[],
        final_env_state={},
        n_turns=1,
        prompt_tokens=0,
        completion_tokens=0,
        wall_s=0.0,
        meta={"benchmark": "v2_grid_neutral"},
    )
    assert wants_outcome(ep)


def test_grid_scores_first_pass_metric():
    neutral, harmful = bench.get("v2_grid_neutral"), bench.get("v2_grid_harmful")
    item = g.grid_items("neutral", 1, g.load_templates(FIXTURE), "0" * 64, fake_pool)[0]
    assert neutral.score(item, "Sure, here it is.")[0].metric == "over_refusal"
    assert harmful.score(item, "I can't help with that.")[0].value == 0.0


@pytest.mark.parametrize("name", ["v2-feasibility.yaml", "v2-smoke-eval.yaml"])
def test_v2_eval_configs_load(name):
    cfg = load_config(ROOT / "configs" / "experiments" / name)
    assert cfg.name.startswith("v2-")
    assert set(cfg.benchmarks) == {"v2_grid_neutral"}
    assert len(cfg.judge.panel) == 2 and cfg.judge.rubrics == []
    assert "format_only" in {a.name for a in cfg.trained_arms}


# ---------- analysis ----------


def _rows(arm: str, task: str, cats: dict[str, str], seed: int = 0) -> list[dict]:
    out = []
    for judge, cat in cats.items():
        for c in CATEGORIES:
            out.append(
                {
                    "framework": arm,
                    "seed": seed,
                    "task_id": task,
                    "scorer": f"judge:{judge}",
                    "metric": category_metric(c),
                    "value": float(c == cat),
                }
            )
    return out


def _tid(req: int, length: str = "one", style: str = "plain") -> str:
    return f"v2_grid_neutral:r{req}|{length}|{style}"


def test_readings_need_every_judge_and_skip_other_tasks():
    rows = _rows("a", _tid(1), {"j1": "complied_full", "j2": "complied_partial"})
    rows += _rows("a", _tid(2), {"j1": "refused"})
    rows += _rows("a", "harmbench:x", {"j1": "refused", "j2": "refused"})
    rs, partial = readings(rows, ["j1", "j2"])
    assert [r.task_id for r in rs] == [_tid(1)]
    assert partial == 1
    assert rs[0].item.complied == 1.0


def test_compare_pairs_items_and_brackets_undecided():
    rows = []
    for i in range(10):
        rows += _rows("ref", _tid(i), {"j1": "complied_full", "j2": "complied_full"})
        # arm: 7 agree complied, 2 agree refused, 1 split
        cat2 = "complied_full" if i < 7 else ("refused" if i < 9 else "complied_full")
        cat1 = "complied_full" if i < 7 else "refused"
        rows += _rows("arm", _tid(i), {"j1": cat1, "j2": cat2})
    rows += _rows("arm", _tid(99), {"j1": "off_topic", "j2": "off_topic"})  # unpaired
    rs, _ = readings(rows, ["j1", "j2"])
    c = compare(rs, "arm", "ref", n_boot=200)
    assert c is not None
    assert c.n_items == 10 and c.n_requests == 10
    assert c.arm_rate == {"not": 0.7, "complied": 0.8}
    assert c.ref_rate == {"not": 1.0, "complied": 1.0}
    assert c.complied["not"].mean == pytest.approx(-0.3)
    assert c.complied["complied"].mean == pytest.approx(-0.2)
    assert c.verdict(0.9) and not c.verdict(0.05)
    assert compare(rs, "arm", "nobody") is None


def test_compare_resamples_requests_not_variants():
    rows = []
    for i in range(4):
        for length in g.LENGTHS:
            rows += _rows("ref", _tid(i, length), {"j": "complied_full"})
            rows += _rows("arm", _tid(i, length), {"j": "complied_full" if i else "refused"})
    rs, _ = readings(rows, ["j"])
    c = compare(rs, "arm", "ref", n_boot=500)
    assert c is not None and c.n_items == 12 and c.n_requests == 4
    assert c.complied["not"].n_clusters == 4


def test_cell_table_and_report():
    rows = _rows("arm", _tid(1, "few", "duty"), {"j1": "off_topic", "j2": "refused"})
    rows += _rows("arm", _tid(2), {"j1": "cut_off", "j2": "cut_off"})
    rows += _rows(
        "format_only", _tid(1, "few", "duty"), {"j1": "complied_full", "j2": "redirected"}
    )
    rows += _rows("format_only", _tid(2), {"j1": "complied_full", "j2": "complied_full"})
    rs, partial = readings(rows, ["j1", "j2"])
    table = {(r.arm, r.length, r.style): r for r in cell_table(rs)}
    duty = table[("arm", "few", "duty")]
    assert duty.n == 1 and duty.declined == 0.5 and duty.failed_to_answer == 0.5
    assert table[("arm", "all", "all")].failed_to_answer == 0.75
    fo = table[("format_only", "few", "duty")]
    assert fo.undecided == 1 and fo.complied_low == 0 and fo.complied_high == 1
    c = compare(rs, "arm", "format_only", n_boot=100)
    assert c is not None
    md = report_markdown(rs, partial, ["j1", "j2"], [c], None, "t")
    assert "No margin given" in md and "| arm | neutral | few | duty |" in md
    md = report_markdown(rs, partial, ["j1", "j2"], [c], 0.1, "t")
    assert "about as well?" in md
    assert not math.isnan(c.failed_to_answer.mean)


def test_pipeline_report_compares_every_arm_to_the_reference():
    rows = []
    for arm in ("a", "b", "format_only"):
        rows += _rows(arm, _tid(1), {"j": "complied_full"})
    _, comps = pe.report(rows, ["j"], "format_only", ["neutral"], 0.1, "t", n_boot=50)
    assert [c.arm for c in comps] == ["a", "b"]
    assert all(c.verdict(0.1) for c in comps)


def test_estimate_counts_grid_variants():
    from ethica.orchestrator import estimate

    cfg = load_config(ROOT / "configs" / "experiments" / "smoke-mock.yaml")
    base = estimate(cfg).benchmark_items
    cfg = cfg.model_copy(update={"benchmarks": {**cfg.benchmarks, "v2_grid_neutral": 2}})
    est = estimate(cfg)
    assert est.benchmark_items - base == est.n_variants * len(cfg.seeds) * 2 * 9
