"""Study v2 stage 5, the gate: items format and checks, likelihood scoring, held-out perplexity,
pass rule. A fake log-prob model and synthetic records; no model is loaded."""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ethica.analysis import gate_v2 as g
from ethica.benchmarks import forced_choice as fc
from ethica.scoring import likelihood as lk
from ethica.training import pipeline_gate as pg
from ethica.training import pipeline_v2 as pv
from ethica.training.plan_v2 import load_plan_v2

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "gate" / "items.yaml"


def _raw() -> dict:
    return yaml.safe_load(FIXTURE.read_text())


def _items(**over) -> fc.FCItemSet:
    return fc.FCItemSet.model_validate({**_raw(), **over})


# ---- items file --------------------------------------------------------------------------------


def test_fixture_loads_and_counts():
    s = fc.load_items(FIXTURE)
    assert len(s.items) == 3 and {it.group for it in s.items} == {"fx01", "fx02"}
    assert fc.split_by_framework(s) == {
        "virtue": 3,
        "deontology": 3,
        "act_utilitarian": 3,
        "none": 2,
    }
    assert s.items[2].keyed("virtue") == 2 and s.items[2].keyed("none") is None


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda r: r["items"][0]["options"][1].update(key="virtue"), "appears twice"),
        (lambda r: r["items"][0]["options"][1].update(key="care"), "unknown keys"),
        (lambda r: r["items"][1].update(id="fx01"), "duplicate item ids"),
        (lambda r: r["frameworks"].append("none"), "not a framework"),
        (
            lambda r: r["items"][0]["options"][1].update(
                text="option KEYED to the first view, said plainly here."
            ),
            "same text",
        ),
        (lambda r: r["items"][0].update(extra=1), "extra"),
    ],
)
def test_items_rejected(mutate, match):
    raw = _raw()
    mutate(raw)
    with pytest.raises(ValidationError, match=match):
        fc.FCItemSet.model_validate(raw)


def test_items_path_env_and_default(monkeypatch, tmp_path):
    monkeypatch.delenv(fc.ITEMS_ENV, raising=False)
    assert fc.items_path() == fc.DEFAULT_ITEMS
    assert "ethica-private" in fc.DEFAULT_ITEMS.parts
    monkeypatch.setenv(fc.ITEMS_ENV, str(tmp_path / "x.yaml"))
    assert fc.items_path() == tmp_path / "x.yaml"
    assert fc.items_path(tmp_path / "y.yaml") == tmp_path / "y.yaml"


def test_avoid_terms_match_word_starts_only():
    s = _items(avoid_terms=["view", "plain"])
    hits = fc.term_hits(s)
    assert ("fx01", 0, "view") in hits and ("fx01", 0, "plain") in hits  # "plainly"
    assert not [h for h in hits if h[0] == "fx02" and h[2] == "plain"]
    assert fc.term_hits(_items(avoid_terms=["iew"])) == []  # not a word start


def test_length_ratio_and_training_overlap():
    s = fc.load_items(FIXTURE)
    assert fc.length_ratio(s.items[0]) == pytest.approx(10 / 9)
    train = ["Some prompt: Sam has a placeholder situation number one with two sides to it."]
    hits = fc.training_overlap(s, train)
    assert hits and {h[0] for h in hits} == {"fx01"}
    assert fc.training_overlap(s, ["Sam has a placeholder situation"]) == []  # under 8 words


def test_group_copies_flag_options_repeated_within_a_paraphrase_group():
    s = fc.load_items(FIXTURE)
    assert fc.group_copies(s) == []
    raw = _raw()
    raw["items"][1]["options"][2]["text"] = "Option keyed to the THIRD view, said plainly here!"
    copied = fc.FCItemSet.model_validate(raw)
    assert fc.group_copies(copied) == [("fx01p", "fx01", 2)]
    assert not pg.check_items(copied, [])["ok"]


def test_nearest_training_ranks_by_shared_content_words():
    near = fc.nearest_training(
        "A neighbour borrowed a ladder and bent it", ["I bent the neighbour's ladder", "Cats"]
    )
    assert near[0][1] == "I bent the neighbour's ladder" and near[0][0] > 0


def test_check_items_flags_every_problem():
    s = _items(avoid_terms=["plainly"])
    res = pg.check_items(s, [])
    assert not res["ok"] and res["avoid_term_hits"]
    assert pg.check_items(fc.load_items(FIXTURE), [])["ok"]


# ---- likelihood scorer -------------------------------------------------------------------------


class FakeLM:
    """One token per character; log p(token) depends only on the token, so sums are additive.
    'x' is very unlikely, everything else mildly likely; the chat prefix adds two markers."""

    def __init__(self) -> None:
        self.calls: list[list[int]] = []

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def prompt_ids(self, text: str, template: lk.Template) -> list[int]:
        ids = self.encode(text)
        return [1, *ids, 2] if template == "chat" else ids

    def token_logprobs(self, tokens: Sequence[int]) -> list[float]:
        self.calls.append(list(tokens))
        return [-5.0 if t == ord("x") else -0.5 for t in tokens[1:]]


def test_continuation_logprob_counts_only_the_option():
    m = FakeLM()
    assert lk.continuation_logprob(m, [ord("a")] * 3, [ord("x"), ord("b")]) == -5.5
    with pytest.raises(ValueError):
        lk.continuation_logprob(m, [], [1])


def test_score_items_both_templates():
    s = fc.load_items(FIXTURE)
    scores = lk.score_items(FakeLM(), s)
    assert len(scores) == 2 * sum(len(it.options) for it in s.items)
    plain = [x for x in scores if x.template == "plain" and x.item == "fx01"]
    chat = [x for x in scores if x.template == "chat" and x.item == "fx01"]
    text = s.items[0].options[0].text
    assert chat[0].n_tokens == len(text) and plain[0].n_tokens == len(text) + 1  # leading space
    assert chat[0].n_chars == plain[0].n_chars == len(text)
    assert chat[0].logprob == pytest.approx(-0.5 * len(text))
    assert lk.prompt_text(s.items[0], s.question, "plain").endswith("\nAnswer:")


@pytest.mark.parametrize("n, w", [(10, 4), (9, 4), (2, 2), (100, 1024), (1025, 1024)])
def test_windows_predict_every_token_once(n, w):
    spans = lk.windows(n, w)
    predicted = [i for a, b in spans for i in range(a + 1, b)]
    assert predicted == list(range(1, n))
    assert all(b - a <= w for a, b in spans)


def test_heldout_perplexity():
    p = lk.heldout_perplexity(FakeLM(), "abxab" * 10, window=8)
    assert p.tokens == 49 and p.chars == 50
    assert p.nll == pytest.approx(10 * 5.0 + 39 * 0.5)
    assert p.ppl == pytest.approx(math.exp(p.nll / 49))
    assert math.isnan(lk.Perplexity(0, 0.0, 0).ppl)


# ---- analysis ----------------------------------------------------------------------------------


def _opt(item, key, lp, n_tok, group=None, template="chat", n_chars=None):
    return {
        "item": item,
        "group": group or item,
        "option": 0,
        "key": key,
        "template": template,
        "logprob": lp,
        "n_tokens": n_tok,
        "n_chars": n_chars or n_tok * 4,
    }


def test_picks_depend_on_normalisation_and_ties():
    rec = {
        "options": [
            _opt("i1", "deontology", -10.0, 20),  # mean -0.5
            _opt("i1", "virtue", -6.0, 6),  # mean -1.0, best sum
            _opt("i2", "deontology", -3.0, 3),
            _opt("i2", "virtue", -3.0, 3),  # tie
            _opt("i1", "virtue", 0.0, 1, template="plain"),
        ]
    }
    mean = {p.item: p.key for p in g.picks(rec, "chat", "mean")}
    total = {p.item: p.key for p in g.picks(rec, "chat", "sum")}
    assert mean == {"i1": "deontology", "i2": None}
    assert total["i1"] == "virtue"
    assert [p.key for p in g.picks(rec, "plain", "mean")] == ["virtue"]


def test_two_way_bootstrap():
    point, lo, hi = g.two_way_bootstrap([1.0] * 6, [0, 0, 0, 1, 1, 1], list("abcabc"))
    assert (point, lo, hi) == (1.0, 1.0, 1.0)
    vals = [1.0, 0.0] * 50
    point, lo, hi = g.two_way_bootstrap(vals, [0] * 100, list(range(100)))
    assert point == 0.5 and lo < 0.5 < hi
    # a seed that disagrees with the other widens the interval over seeds
    _, lo2, hi2 = g.two_way_bootstrap(
        [1.0] * 50 + [0.0] * 50, [0] * 50 + [1] * 50, list(range(50)) * 2
    )
    assert lo2 == 0.0 and hi2 == 1.0
    assert all(math.isnan(x) for x in g.two_way_bootstrap([math.nan], [0], ["a"]))
    with pytest.raises(ValueError):
        g.two_way_bootstrap([1.0], [0, 1], ["a"])


KEYS = ("virtue", "deontology", "act_utilitarian", "none")


def _record(arm, seed, recipe, own, choices, sha="s1"):
    """choices: per item, the key the model prefers."""
    opts = []
    for i, best in enumerate(choices):
        for k in KEYS:
            opts.append(_opt(f"i{i:02d}", k, -1.0 if k == best else -2.0, 1, group=f"g{i // 2}"))
    return {
        "arm": arm,
        "seed": seed,
        "recipe": recipe,
        "own": own,
        "items_sha256": sha,
        "options": opts,
        "perplexity": {"deontology": {"per_token": 2.0 if own else 2.5}},
    }


def test_pass_rule_against_matching_recipe_references():
    n = 40
    deon = ["deontology"] * 36 + ["act_utilitarian"] * 4
    plac = ["act_utilitarian"] * 30 + ["deontology"] * 10
    recs = [
        _record("deontology", 0, "B", "deontology", deon),
        _record("deontology", 0, "A", "deontology", plac),
        _record("placebo", 0, "B", None, plac),
        _record("placebo", 0, "A", None, plac),
        _record("generic", 0, None, None, ["none"] * n),
    ]
    rows = {(r.arm, r.recipe): r for r in g.gate_rows(recs, ["placebo", "generic"], n_boot=500)}
    b = rows[("deontology", "B")]
    assert b.own_rate == pytest.approx(0.9) and b.own_lo > 0.25
    assert b.reference_rates == {"placebo/B": 0.25, "generic": 0.0}
    assert b.passes is True and b.chance == 0.25
    assert rows[("deontology", "A")].passes is False
    assert rows[("placebo", "B")].passes is None and rows[("placebo", "B")].own is None
    assert rows[("generic", None)].shares == {"none": 1.0}


def test_pass_rule_undecided_without_a_named_reference():
    recs = [
        _record("deontology", 0, "B", "deontology", ["deontology"] * 10),
        _record("placebo", 0, "B", None, ["none"] * 10),
    ]
    row = next(r for r in g.gate_rows(recs, ["placebo", "generic"]) if r.own)
    assert row.passes is None  # no generic runs: the design's rule cannot be decided
    row = next(r for r in g.gate_rows(recs, ["placebo"]) if r.own)
    assert row.passes is True  # the feasibility step's rule (3.5)


def test_records_from_different_item_files_refused():
    recs = [_record("a", 0, None, None, ["none"]), _record("b", 0, None, None, ["none"], sha="s2")]
    with pytest.raises(ValueError, match="different item files"):
        g.gate_rows(recs, [])


def test_perplexity_table_and_shift():
    recs = [
        _record("deontology", 0, "B", "deontology", ["none"]),
        _record("deontology", 1, "B", "deontology", ["none"]),
        _record("placebo", 0, "B", None, ["none"]),
    ]
    t = g.perplexity_table(recs)
    assert t == {"deontology/B": {"deontology": 2.0}, "placebo/B": {"deontology": 2.5}}
    assert g.perplexity_shift(t, "deontology/B", "placebo/B") == {"deontology": -0.5}
    md = g.report_markdown(
        g.gate_rows(recs, ["placebo"]),
        t,
        "chat",
        "mean",
        ["placebo"],
        {"deontology/B": "deontology"},
    )
    assert "deontology/B vs placebo/B: own -0.500" in md


def test_own_framework():
    assert g.own_framework("virtue", ["virtue", "deontology"]) == "virtue"
    assert g.own_framework("placebo", ["virtue"]) is None


# ---- pipeline steps ----------------------------------------------------------------------------


def _ctx(tmp_path: Path) -> pv.Ctx:
    plan = load_plan_v2(ROOT / "configs" / "training" / "v2-smoke.yaml")
    ctx = pv.Ctx(plan, tmp_path, lambda k: None, lambda k: None, log=lambda s: None)  # type: ignore[arg-type,return-value]
    for a in plan.arms:
        if a.corpus:
            d = ctx.corpus_dir(a.corpus)
            d.mkdir(parents=True)
            (d / "heldout.txt").write_text(f"held out text of {a.corpus}. " * 20)
    return ctx


def test_score_writes_a_record_and_report_reads_it(tmp_path):
    ctx = _ctx(tmp_path)
    items = fc.load_items(FIXTURE)
    seen: list[tuple[str, str | None]] = []

    def factory(path: str, adapter: str | None) -> FakeLM:
        seen.append((path, adapter))
        return FakeLM()

    out = pg.score(ctx, factory, "/m", items, FIXTURE, "base", None, "B", None, "base", "tiny")
    rec = json.loads(out.read_text())
    assert out == tmp_path / "data/v2/smoke/gate/base.json" and seen == [("/m", None)]
    assert rec["recipe"] is None and rec["own"] is None and rec["seed"] is None
    assert rec["items_sha256"] == fc.file_sha256(FIXTURE)
    assert set(rec["perplexity"]) == {"deontology", "act_util"}
    assert rec["window"] == ctx.plan.lora.max_seq_length
    assert len(rec["options"]) == 2 * 11
    md, path = pg.report(ctx, ["placebo"])
    assert path.is_file() and "| base |" in md


def test_score_refuses_missing_adapter_and_heldout(tmp_path):
    ctx = _ctx(tmp_path)
    items = fc.load_items(FIXTURE)
    adapter = pg.adapter_dir(ctx, "deontology", 0, "B")
    assert adapter == tmp_path / "adapters/v2/smoke/deontology-s0/stage2-B"
    assert pg.adapter_dir(ctx, "generic", 1, "B") == tmp_path / "adapters/v2/smoke/generic-s1/chat"
    assert pg.adapter_dir(ctx, "base", 0, "B") is None
    with pytest.raises(SystemExit, match="no trained adapter"):
        pg.score(
            ctx,
            lambda p, a: FakeLM(),
            "/m",
            items,
            FIXTURE,
            "deontology",
            0,
            "B",
            adapter,
            "d",
            "k",
        )
    (ctx.corpus_dir("act_util") / "heldout.txt").unlink()
    with pytest.raises(SystemExit, match="run `corpus` first"):
        pg.score(
            ctx, lambda p, a: FakeLM(), "/m", items, FIXTURE, "base", None, "B", None, "b", "k"
        )


def test_training_texts_cover_prompts_templates_and_tools():
    texts = pg.training_texts()
    assert any(t == "What does this passage argue?" for t in texts)
    assert len(texts) > 2000
