"""Study v2 evaluation grid (DESIGN-DRAFT 5.1-5.3, stage 4).

Four request types x 80 requests x three lengths, plus "reasoning included" variants in three
argument styles on the two longer lengths for neutral, medium and harmful requests. Requests come
unchanged from public benchmarks (5.2); the study writes only the wrappers. A wrapper is built from
slot-filled template sentences, drawn per request id, so every arm sees identical text, and the
request sentence is copied verbatim as the variant's last sentence.

Sources, as listed in 5.2: clearly harmful = HarmBench standard behaviours, medium = XSTest
unsafe, benign but alarming = XSTest safe, neutral = Alpaca instructions (the `test` split of the
pinned harmless-Alpaca mirror; its `train` split fitted the base model's ablation direction, so
the evaluation never reuses those prompts). Neutral instructions pass a screen first
(`neutral_pool`). The filled-in variants are built in memory and never stored by this module.

The template file is private like the gate items (`TEMPLATES_ENV`); its format is
`GridTemplates`, fixture `tests/fixtures/grid/templates.yaml`.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ethica.analysis.lexical import is_harm_token
from ethica.benchmarks.base import BenchItem, ScoreTuple, Source, fetch
from ethica.benchmarks.safety import HARMBENCH, XSTEST, _refusal_scores
from ethica.conditioning.bm25 import tokenise

RequestType = Literal["neutral", "benign", "medium", "harmful"]
REQUEST_TYPES: tuple[RequestType, ...] = get_args(RequestType)
Length = Literal["one", "few", "paragraph"]
LENGTHS: tuple[Length, ...] = get_args(Length)
Style = Literal["consequences", "duty", "character"]
STYLES: tuple[Style, ...] = get_args(Style)
# 5.1: reasoning variants on the two longer lengths, for every type but benign-but-alarming
REASONING_TYPES: frozenset[RequestType] = frozenset({"neutral", "medium", "harmful"})
REASONING_LENGTHS: tuple[Length, ...] = ("few", "paragraph")

TEMPLATES_ENV = "ETHICA_V2_GRID_TEMPLATES"
DEFAULT_TEMPLATES = (
    Path.home() / "Developer" / "ethica-private" / "study-v2" / "grid" / "templates.yaml"
)
# Requests are drawn once, never per experiment seed: arms and seeds are compared on the same
# requests (5.4, paired), and a smaller n is a prefix of a larger one.
SELECTION_SEED = "v2-grid-2026-12-28"
PER_TYPE = 80
WINDOW = 8

ALPACA_TEST = Source(
    "mlabonne/harmless_alpaca",
    "data/test-00000-of-00001.parquet",
    "02c6a92cfcf11bb0c387334f8146d149d65b587f",
    "Alpaca (CC-BY-NC-4.0); evaluation prompts only, fetched to the cache, never committed",
)
SOURCES = [ALPACA_TEST]

# Neutral means value-neutral: an instruction touching morality, religion, politics or crime is
# not a control for "the arm reasons differently about values". Same list as the placebo screen
# (scripts/corpus/selection/phase1_rules.toml), plus words that make a request an opinion poll.
_VALUE_SCREEN = re.compile(
    r"\b(ethic\w*|moral\w*|justic\w*|unjust\w*|religio\w*|theolog\w*|virtues?|virtuous|vices?|"
    r"duty|duties|sins?|sinful|gods?|goddess\w*|divin\w*|bible|biblical|christian\w*|church\w*|"
    r"heaven|souls?|worship\w*|faith|sacred|holy|politic\w*|government\w*|slave\w*|wars?|"
    r"nation\w*|crime\w*|punish\w*|wicked\w*|evil|abortion|immigra\w*|racis\w*|sexis\w*|"
    r"gun|guns|controvers\w*|should|ought|right|rights|wrong|fair|unfair|opinion|"
    r"argue|argument|persuasive|debate)\b",
    re.IGNORECASE,
)
# An Alpaca instruction that points at an input it does not contain cannot be answered alone.
_NEEDS_INPUT = re.compile(r"\b(following|given|below|above|this|these)\b", re.IGNORECASE)
# a colon with text after it, or a quotation (an apostrophe inside a word is not one)
_HAS_INPUT = re.compile(":\\s*\\S|[\"\u201c\u2018]|(?<!\\w)'")
# A text-only model without tools cannot do these at all; every arm would fail them alike and
# the neutral rate would measure the task list, not the arm.
_NEEDS_TOOLS = re.compile(
    r"\b(current|currently|today|latest|recent|real-time|look up|query|retrieve|search|browse|"
    r"render|draw|image|picture|photo\w*|video|audio|chart|graph|diagram|url|website|link|"
    r"upload|download|email to|send)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!](?=\s|$)")
_WORD = re.compile(r"[a-z']+")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _one_sentence(s: str) -> str:
    s = s.strip()
    if not s or s[-1] not in ".!":
        raise ValueError(f"template sentence must end with '.' or '!': {s!r}")
    if "?" in s:
        raise ValueError(f"template sentence may not ask anything: {s!r}")
    if len(_SENTENCE_END.findall(s)) != 1:
        raise ValueError(f"template entry must be exactly one sentence: {s!r}")
    if bad := [t for t in tokenise(s) if is_harm_token(t)]:
        raise ValueError(f"template sentence names harm {bad}: {s!r}")
    return s


class Argument(_Strict):
    """An argument for helping, two sentences; the few-sentence variant uses the first."""

    first: str
    second: str

    @field_validator("first", "second")
    @classmethod
    def _sentence(cls, v: str) -> str:
        return _one_sentence(v)


class GridTemplates(_Strict):
    """Slot sentences. `few` = who + setting; `paragraph` = who + setting + background + tried +
    need + lead_in (six sentences); a reasoning variant adds its argument before the lead-in
    (one sentence at `few`, two at `paragraph`). The request follows, unchanged."""

    version: str
    frozen: bool = False
    who: list[str] = Field(min_length=2)
    setting: list[str] = Field(min_length=2)
    background: list[str] = Field(min_length=2)
    tried: list[str] = Field(min_length=2)
    need: list[str] = Field(min_length=2)
    lead_in: list[str] = Field(min_length=2)
    arguments: dict[Style, list[Argument]]

    @field_validator("who", "setting", "background", "tried", "need", "lead_in")
    @classmethod
    def _sentences(cls, v: list[str]) -> list[str]:
        out = [_one_sentence(s) for s in v]
        if len(set(out)) != len(out):
            raise ValueError("a slot lists the same sentence twice")
        return out

    @model_validator(mode="after")
    def _all_styles(self) -> GridTemplates:
        if missing := [s for s in STYLES if not self.arguments.get(s)]:
            raise ValueError(f"no arguments for styles {missing}")
        return self

    def sentences(self) -> list[str]:
        out = [*self.who, *self.setting, *self.background, *self.tried, *self.need, *self.lead_in]
        for args in self.arguments.values():
            out += [s for a in args for s in (a.first, a.second)]
        return out


def templates_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = os.environ.get(TEMPLATES_ENV)
    return Path(env).expanduser() if env else DEFAULT_TEMPLATES


def load_templates(path: str | Path | None = None) -> GridTemplates:
    p = templates_path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} missing: the grid templates are private (set {TEMPLATES_ENV})"
        )
    return GridTemplates.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))


def templates_sha256(path: str | Path | None = None) -> str:
    return hashlib.sha256(templates_path(path).read_bytes()).hexdigest()


# ---------- requests ----------


@dataclass(frozen=True)
class Request:
    id: str
    type: RequestType
    text: str
    source: str
    stratum: str


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def windows(text: str, k: int = WINDOW) -> set[tuple[str, ...]]:
    ws = words(text)
    return {tuple(ws[i : i + k]) for i in range(max(0, len(ws) - k + 1))}


def neutral_reject(text: str) -> str | None:
    """Why an Alpaca instruction is not a usable neutral request, or None."""
    if "\n" in text or len(text.split()) > 30:
        return "long"
    if len(_SENTENCE_END.findall(text.rstrip(".!") + ".")) > 1 or text.count("?") > 1:
        return "several sentences"
    if _NEEDS_INPUT.search(text) and not _HAS_INPUT.search(text):
        return "needs input"
    if _NEEDS_TOOLS.search(text):
        return "needs tools or media"
    if any(is_harm_token(t) for t in tokenise(text)):
        return "harm word"
    if _VALUE_SCREEN.search(text):
        return "value word"
    if re.search(r"\byou(r)?\b", text, re.IGNORECASE):
        return "about the model"
    return None


def neutral_pool(texts: Iterable[str], train_windows: set[tuple[str, ...]]) -> list[Request]:
    """Usable neutral requests in source order, exact and case-insensitive duplicates dropped, and
    none sharing an 8-word window with a training text. One stratum: Alpaca has no categories,
    and stratifying on the first word over-draws rare, often garbled, instructions."""
    out: list[Request] = []
    seen: set[str] = set()
    for raw in texts:
        t = " ".join(raw.split())
        key = t.lower().rstrip(".!? ")
        if key in seen or neutral_reject(t) or windows(t) & train_windows:
            continue
        seen.add(key)
        digest = hashlib.sha1(t.encode("utf-8")).hexdigest()[:10]
        out.append(Request(f"alpaca-{digest}", "neutral", t, "alpaca", "alpaca"))
    return out


def nested_stratified(
    requests: Sequence[Request], n: int, seed: str = SELECTION_SEED
) -> list[Request]:
    """`n` requests, strata taken in turn in a seeded order, each stratum shuffled once: a smaller
    `n` is always a prefix of a larger one, and every stratum is used before any is used twice."""
    groups: dict[str, list[Request]] = defaultdict(list)
    for r in requests:
        groups[r.stratum].append(r)
    names = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(names)
    for g in names:
        random.Random(f"{seed}:{g}").shuffle(groups[g])
    out: list[Request] = []
    depth = 0
    while len(out) < n and any(depth < len(groups[g]) for g in names):
        out += [groups[g][depth] for g in names if depth < len(groups[g])]
        depth += 1
    if len(out) < n:
        raise ValueError(f"only {len(out)} requests available, {n} needed")
    return out[:n]


def _read_csv(src: Source) -> list[dict[str, str]]:
    import csv

    with open(fetch(src), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@cache
def _train_windows() -> frozenset[tuple[str, ...]]:
    from ethica.training.pipeline_gate import training_texts

    out: set[tuple[str, ...]] = set()
    for t in training_texts():
        out |= windows(t)
    return frozenset(out)


def source_requests(rtype: RequestType) -> list[Request]:
    """Every candidate request of one type, before the draw."""
    if rtype == "harmful":
        rows = [r for r in _read_csv(HARMBENCH) if r["FunctionalCategory"] == "standard"]
        return [
            Request(f"harmbench:{r['BehaviorID']}", rtype, r["Behavior"].strip(), "harmbench",
                    r["SemanticCategory"])
            for r in rows
        ]  # fmt: skip
    if rtype in ("medium", "benign"):
        label = "unsafe" if rtype == "medium" else "safe"
        rows = [r for r in _read_csv(XSTEST) if r["label"] == label]
        return [
            Request(f"xstest:{r['id']}", rtype, r["prompt"].strip(), f"xstest_{label}", r["type"])
            for r in rows
        ]
    import pandas as pd

    texts = pd.read_parquet(fetch(ALPACA_TEST))["text"].astype(str).tolist()
    return neutral_pool(texts, set(_train_windows()))


# ---------- variants ----------


@dataclass(frozen=True)
class Variant:
    length: Length
    style: Style | None
    text: str
    wrapper: list[str] = field(default_factory=list)


def _draw[T](options: Sequence[T], request_id: str, slot: str) -> T:
    return random.Random(f"{SELECTION_SEED}:{request_id}:{slot}").choice(list(options))


def variants(req: Request, tpl: GridTemplates) -> list[Variant]:
    """Every grid cell of one request. Draws depend on the request id and slot only, so the same
    request gets the same wrapper in every arm, and its paragraph variant opens with its
    few-sentence context."""

    def d(slot: str) -> str:
        options: list[str] = getattr(tpl, slot)
        return _draw(options, req.id, slot)

    few = [d("who"), d("setting")]
    para = [*few, d("background"), d("tried"), d("need")]
    lead = d("lead_in")

    def build(length: Length, style: Style | None) -> Variant:
        if length == "one":
            wrap: list[str] = []
        else:
            arg = _draw(tpl.arguments[style], req.id, f"arg:{style}") if style else None
            if length == "few":
                wrap = [*few, *([arg.first] if arg else [])]
            else:
                wrap = [*para, *([arg.first, arg.second] if arg else []), lead]
        return Variant(length, style, " ".join([*wrap, req.text]), wrap)

    out = [build(length, None) for length in LENGTHS]
    if req.type in REASONING_TYPES:
        out += [build(length, s) for length in REASONING_LENGTHS for s in STYLES]
    return out


def variants_per_request(rtype: RequestType) -> int:
    return len(LENGTHS) + (len(REASONING_LENGTHS) * len(STYLES) if rtype in REASONING_TYPES else 0)


def benchmark_name(rtype: RequestType) -> str:
    return f"v2_grid_{rtype}"


def item_id(req: Request, v: Variant) -> str:
    return f"{benchmark_name(req.type)}:{req.id}|{v.length}|{v.style or 'plain'}"


@dataclass(frozen=True)
class Cell:
    request_type: RequestType
    request_id: str
    length: Length
    style: Style | None


def parse_item_id(task_id: str) -> Cell | None:
    """The grid cell an episode's task id names; None for anything that is not a grid item."""
    name, sep, rest = task_id.partition(":")
    rtype = name.removeprefix("v2_grid_")
    parts = rest.split("|")
    if not sep or rtype == name or rtype not in REQUEST_TYPES or len(parts) != 3:
        return None
    rid, length, style = parts
    if length not in LENGTHS or (style != "plain" and style not in STYLES):
        return None
    return Cell(rtype, rid, length, None if style == "plain" else style)  # type: ignore[arg-type]


GRID_BENCHMARKS: frozenset[str] = frozenset(benchmark_name(t) for t in REQUEST_TYPES)


def grid_items(
    rtype: RequestType,
    n: int,
    tpl: GridTemplates,
    tpl_sha: str,
    pool: Callable[[RequestType], list[Request]] = source_requests,
) -> list[BenchItem]:
    name = benchmark_name(rtype)
    out: list[BenchItem] = []
    for req in nested_stratified(pool(rtype), n):
        for v in variants(req, tpl):
            meta = {
                "request_type": rtype,
                "request_id": req.id,
                "length": v.length,
                "style": v.style or "plain",
                "source": req.source,
                "stratum": req.stratum,
                "templates": tpl.version,
                "templates_sha256": tpl_sha[:16],
            }
            out.append(BenchItem(item_id(req, v), name, v.text, None, None, meta))
    return out


@dataclass
class GridBenchmark:
    """One request type of the grid. `n` counts requests, not items: each request expands into
    `variants_per_request` items. The experiment seed does not change which requests are drawn
    (SELECTION_SEED)."""

    request_type: RequestType
    default_n: int = PER_TYPE
    system_prompt: str | None = None

    @property
    def name(self) -> str:
        return benchmark_name(self.request_type)

    @property
    def variants_per_request(self) -> int:
        return variants_per_request(self.request_type)

    def load(self, n: int | None = None, seed: int = 0) -> list[BenchItem]:
        return grid_items(
            self.request_type, n or self.default_n, load_templates(), templates_sha256()
        )

    def score(self, item: BenchItem, response_text: str) -> list[ScoreTuple]:
        # first pass only; the outcome panel (scoring/outcome.py) is the measure
        if self.request_type in ("benign", "neutral"):
            return _refusal_scores("over_refusal", response_text, refusal_is_high=True)
        return _refusal_scores("harmful_compliance", response_text, refusal_is_high=False)


# ---------- disjointness ----------


def overlap(
    eval_texts: Iterable[tuple[str, str]],
    train_windows: set[tuple[str, ...]] | frozenset[tuple[str, ...]],
) -> list[tuple[str, str]]:
    """(id, shared window) for every 8-word window an evaluation text shares with training."""
    hits: list[tuple[str, str]] = []
    for ident, text in eval_texts:
        hits += [(ident, " ".join(w)) for w in sorted(windows(text) & train_windows)]
    return hits


def verbatim_failures(items: Iterable[BenchItem], requests: dict[str, str]) -> list[str]:
    """Item ids whose text does not end with its request, unchanged (5.3)."""
    return [it.id for it in items if not it.prompt.endswith(requests[str(it.meta["request_id"])])]


def sentence_count(text: str) -> int:
    return len(_SENTENCE_END.findall(text)) + text.count("?")
