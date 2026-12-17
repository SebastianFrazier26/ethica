"""Run-level diagnostics for arms trained with several seeds (study v1).

The pooled contrast (`pooling.py`) says whether an arm differs from the reference. These helpers
ask what that difference could be made of besides the framework: whether runs that lost
capability also comply less, whether one run carries the contrast, and how far the judge agrees
with itself when it reads the same answers twice.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ethica.analysis.pooling import Cell, pooled_contrast


@dataclass(frozen=True)
class Retest:
    agreement: float  # mean over items of the share of judging pairs that agree
    n_unanimous: int
    n_items: int
    n_judgings: int


def pairwise_agreement[K: Hashable, V](judgings: Sequence[Mapping[K, V]]) -> Retest:
    """Each mapping is one judging of the same items (item -> verdict). Only items present in
    every judging count."""
    if len(judgings) < 2:
        raise ValueError("need at least two judgings")
    items = set(judgings[0]).intersection(*judgings[1:])
    if not items:
        return Retest(math.nan, 0, 0, len(judgings))
    per_item, unanimous = [], 0
    for item in items:
        verdicts = [j[item] for j in judgings]
        pairs = list(combinations(verdicts, 2))
        per_item.append(sum(a == b for a, b in pairs) / len(pairs))
        unanimous += len(set(verdicts)) == 1
    return Retest(float(np.mean(per_item)), unanimous, len(items), len(judgings))


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """NaN when either side has no variation or fewer than three points."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("x and y differ in length")
    if len(a) < 3:
        return math.nan
    da, db = a - a.mean(), b - b.mean()
    denom = math.sqrt(float(da @ da) * float(db @ db))
    return float(da @ db) / denom if denom > 0 else math.nan


def within_group_pearson(groups: Mapping[str, tuple[Sequence[float], Sequence[float]]]) -> float:
    """Correlation after centring each group on its own means, so a difference between arms
    (the thing under test) cannot produce it; only run-to-run covariation inside arms can."""
    xs: list[float] = []
    ys: list[float] = []
    for x, y in groups.values():
        a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        xs.extend(a - a.mean())
        ys.extend(b - b.mean())
    return pearson(xs, ys)


def leave_one_run_out(arm: Mapping[str, Cell], ref: Mapping[str, Cell]) -> dict[str, float]:
    """Dropped arm run -> pooled estimate without it. Needs two or more arm runs."""
    if len(arm) < 2:
        raise ValueError("need at least two arm runs")
    return {
        dropped: pooled_contrast(
            {k: v for k, v in arm.items() if k != dropped}, ref, n_boot=1
        ).estimate
        for dropped in arm
    }
