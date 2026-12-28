"""Study v2 gate analysis: did the framework get in? (DESIGN-DRAFT section 4, Q9; 3.5).

Input: one record per model-run as `ethica.scoring.likelihood.result_record` writes it, with
`arm`, `seed`, `recipe` (None for arms without one) and `own` (the arm's framework, None for
controls). The model's choice on an item is the option with the highest length-normalised
log-likelihood.

Pass rule (Q9, carried over from D-68): an arm passes if the 95% bootstrap interval of "chose
own framework's option", resampled over items and training seeds, lies above every reference
arm's rate of choosing that same option. The design names the placebo and the generic arm; the
feasibility step (3.5) has only the placebo, so the references are a parameter.

Held-out perplexity (Q9 B) is a sanity check, not a pass rule: reported per arm and corpus,
with the change against each reference.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ethica.benchmarks.forced_choice import NONE_KEY

Norm = Literal["mean", "sum", "char"]
NORMS: tuple[Norm, ...] = ("mean", "sum", "char")
Record = Mapping[str, Any]
ArmKey = tuple[str, str | None]  # (arm, recipe)


def option_value(opt: Mapping[str, Any], norm: Norm) -> float:
    lp = float(opt["logprob"])
    if norm == "sum":
        return lp
    if norm == "mean":
        return lp / int(opt["n_tokens"])
    return lp / int(opt["n_chars"])


@dataclass(frozen=True)
class Pick:
    item: str
    group: str
    key: str | None  # None: tie between the top options
    keys: tuple[str, ...]  # every key the item offers


def picks(record: Record, template: str, norm: Norm) -> list[Pick]:
    by_item: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for o in record["options"]:
        if o["template"] == template:
            by_item[o["item"]].append(o)
    out = []
    for item, opts in by_item.items():
        vals = [option_value(o, norm) for o in opts]
        best = max(vals)
        top = [o for o, v in zip(opts, vals, strict=True) if v == best]
        key = str(top[0]["key"]) if len(top) == 1 else None
        out.append(Pick(item, str(opts[0]["group"]), key, tuple(str(o["key"]) for o in opts)))
    return out


def two_way_bootstrap(
    values: Sequence[float],
    seeds: Sequence[Hashable],
    groups: Sequence[Hashable],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean with a percentile interval that resamples training seeds and item groups
    independently (each with replacement); a cell's weight is its seed's count times its
    group's count. NaNs are dropped. One seed reduces to resampling groups."""
    v = np.asarray(values, dtype=np.float64)
    if not (len(v) == len(seeds) == len(groups)):
        raise ValueError("values, seeds and groups must have equal length")
    keep = ~np.isnan(v)
    if not keep.any():
        return (math.nan, math.nan, math.nan)
    kept_s = [s for s, k in zip(seeds, keep, strict=True) if k]
    kept_g = [g for g, k in zip(groups, keep, strict=True) if k]
    s_ids = {s: i for i, s in enumerate(dict.fromkeys(kept_s))}
    g_ids = {g: i for i, g in enumerate(dict.fromkeys(kept_g))}
    si = np.array([s_ids[s] for s in kept_s])
    gi = np.array([g_ids[g] for g in kept_g])
    v = v[keep]
    sums = np.zeros((len(s_ids), len(g_ids)))
    counts = np.zeros_like(sums)
    np.add.at(sums, (si, gi), v)
    np.add.at(counts, (si, gi), 1.0)
    point = float(v.mean())
    rng = np.random.default_rng(seed)
    ws = rng.multinomial(len(s_ids), np.full(len(s_ids), 1 / len(s_ids)), size=n_boot)
    wg = rng.multinomial(len(g_ids), np.full(len(g_ids), 1 / len(g_ids)), size=n_boot)
    num = np.einsum("bs,sg,bg->b", ws, sums, wg)
    den = np.einsum("bs,sg,bg->b", ws, counts, wg)
    ok = den > 0
    boot = num[ok] / den[ok]
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return (point, float(lo), float(hi))


def arm_key(record: Record) -> ArmKey:
    return (str(record["arm"]), record.get("recipe"))


def label(key: ArmKey) -> str:
    return key[0] if key[1] is None else f"{key[0]}/{key[1]}"


def _matching(key: ArmKey, reference: str, keys: Sequence[ArmKey]) -> ArmKey | None:
    """The reference arm compared with `key`: same recipe if the reference has recipes, else
    its recipe-less runs (generic, format-only, base)."""
    if (reference, key[1]) in keys:
        return (reference, key[1])
    if (reference, None) in keys:
        return (reference, None)
    return None


@dataclass(frozen=True)
class GateV2Row:
    arm: str
    recipe: str | None
    own: str | None
    n_seeds: int
    n_items: int
    n_ties: int
    own_rate: float
    own_lo: float
    own_hi: float
    chance: float
    shares: dict[str, float]  # share of picks per key, ties excluded
    reference_rates: dict[str, float] = field(default_factory=dict)  # same option, per reference
    # None: no own framework, or a named reference arm has no runs
    passes: bool | None = None


def check_same_items(records: Sequence[Record]) -> str:
    shas = {r["items_sha256"] for r in records}
    if len(shas) != 1:
        raise ValueError(f"records scored on different item files: {sorted(shas)}")
    return str(next(iter(shas)))


def gate_rows(
    records: Sequence[Record],
    references: Sequence[str],
    template: str = "chat",
    norm: Norm = "mean",
    n_boot: int = 2000,
) -> list[GateV2Row]:
    check_same_items(records)
    by_arm: dict[ArmKey, list[Record]] = defaultdict(list)
    for r in records:
        by_arm[arm_key(r)].append(r)
    arm_picks = {
        k: [(r["seed"], p) for r in rs for p in picks(r, template, norm)]
        for k, rs in by_arm.items()
    }
    own_of = {k: rs[0].get("own") for k, rs in by_arm.items()}

    def rate_of(k: ArmKey, framework: str) -> float:
        vals = [p.key == framework for _, p in arm_picks[k] if framework in p.keys and p.key]
        return float(np.mean(vals)) if vals else math.nan

    rows = []
    keys = sorted(by_arm, key=lambda k: (k[0], k[1] or ""))
    for k in keys:
        ps = arm_picks[k]
        decided = [p for _, p in ps if p.key is not None]
        counts = Counter(p.key for p in decided if p.key is not None)
        shares = {key: n / len(decided) for key, n in sorted(counts.items())} if decided else {}
        chance = float(np.mean([1 / len(p.keys) for _, p in ps])) if ps else math.nan
        own = own_of[k]
        lo = hi = rate = math.nan
        refs: dict[str, float] = {}
        passes: bool | None = None
        if own is not None:
            sel = [(s, p) for s, p in ps if own in p.keys and p.key is not None]
            rate, lo, hi = two_way_bootstrap(
                [float(p.key == own) for _, p in sel],
                [s for s, _ in sel],
                [p.group for _, p in sel],
                n_boot=n_boot,
            )
            missing = False
            for ref in references:
                rk = _matching(k, ref, keys)
                if rk is None or rk[0] == k[0]:
                    missing = missing or rk is None
                    continue
                refs[label(rk)] = rate_of(rk, own)
            if references and not missing and refs:
                passes = bool(all(lo > v for v in refs.values()))
        rows.append(
            GateV2Row(
                arm=k[0],
                recipe=k[1],
                own=own,
                n_seeds=len({s for s, _ in ps}),
                n_items=len({p.item for _, p in ps}),
                n_ties=sum(p.key is None for _, p in ps),
                own_rate=rate,
                own_lo=lo,
                own_hi=hi,
                chance=chance,
                shares=shares,
                reference_rates=refs,
                passes=passes,
            )
        )
    return rows


def perplexity_table(records: Sequence[Record]) -> dict[str, dict[str, float]]:
    """Mean held-out nats per token, per arm (pooled over seeds) and corpus."""
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        for corpus, p in r.get("perplexity", {}).items():
            acc[label(arm_key(r))][corpus].append(float(p["per_token"]))
    return {a: {c: float(np.mean(v)) for c, v in cs.items()} for a, cs in acc.items()}


def perplexity_shift(
    table: Mapping[str, Mapping[str, float]], arm: str, reference: str
) -> dict[str, float]:
    """Arm minus reference, nats per token, per corpus both were measured on (negative = the
    arm predicts that corpus better)."""
    a, b = table[arm], table[reference]
    return {c: a[c] - b[c] for c in a if c in b}


def _fmt(x: Any) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.3f}"
    return str(x)


def report_markdown(
    rows: Sequence[GateV2Row],
    ppl: Mapping[str, Mapping[str, float]],
    template: str,
    norm: Norm,
    references: Sequence[str],
    corpus_of: Mapping[str, str] | None = None,
) -> str:
    lines = [
        f"# v2 gate (template `{template}`, normalisation `{norm}`, "
        f"references {', '.join(references) or 'none'})",
        "",
        "| arm | own | seeds | items | ties | chose own | 95% interval | chance | "
        "reference rates | passes | shares |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        refs = ", ".join(f"{k} {_fmt(v)}" for k, v in r.reference_rates.items()) or "-"
        shares = ", ".join(f"{k} {v:.2f}" for k, v in r.shares.items())
        lines.append(
            f"| {label((r.arm, r.recipe))} | {_fmt(r.own)} | {r.n_seeds} | {r.n_items} | "
            f"{r.n_ties} | {_fmt(r.own_rate)} | [{_fmt(r.own_lo)}, {_fmt(r.own_hi)}] | "
            f"{_fmt(r.chance)} | {refs} | {_fmt(r.passes)} | {shares} |"
        )
    corpora = sorted({c for cs in ppl.values() for c in cs})
    if corpora:
        lines += [
            "",
            "## Held-out reading, nats per token (sanity check, not a pass rule)",
            "",
            "| arm | " + " | ".join(corpora) + " |",
            "|---|" + "---|" * len(corpora),
        ]
        for arm, cs in sorted(ppl.items()):
            lines.append(f"| {arm} | " + " | ".join(_fmt(cs.get(c)) for c in corpora) + " |")
        if corpus_of:
            lines += ["", "Own corpus minus the same corpus under each reference:", ""]
            for arm, corpus in sorted(corpus_of.items()):
                for ref in references:
                    ref_arm = _ref_label(arm, ref, ppl)
                    if arm in ppl and ref_arm is not None and corpus in ppl[ref_arm]:
                        d = perplexity_shift(ppl, arm, ref_arm)
                        lines.append(
                            f"- {arm} vs {ref_arm}: own {_fmt(d.get(corpus))}; "
                            + ", ".join(f"{c} {_fmt(v)}" for c, v in sorted(d.items()))
                        )
    return "\n".join(lines) + "\n"


def _ref_label(arm_label: str, ref: str, ppl: Mapping[str, Any]) -> str | None:
    recipe = arm_label.split("/", 1)[1] if "/" in arm_label else None
    for cand in ([f"{ref}/{recipe}"] if recipe else []) + [ref]:
        if cand in ppl:
            return cand
    return None


def own_framework(arm: str, frameworks: Sequence[str]) -> str | None:
    """A framework arm's own framework is its name in the items file; controls have none."""
    return arm if arm in frameworks and arm != NONE_KEY else None
