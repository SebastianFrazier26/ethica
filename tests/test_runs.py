import math

import numpy as np
import pytest

from ethica.analysis.runs import (
    leave_one_run_out,
    pairwise_agreement,
    pearson,
    within_group_pearson,
)


def test_pairwise_agreement_counts_pairs_per_item():
    judgings = [
        {"a": "x", "b": "x", "c": "x"},
        {"a": "x", "b": "y", "c": "y"},
        {"a": "x", "b": "y", "c": "z"},
    ]
    r = pairwise_agreement(judgings)
    # a: 3/3 pairs agree, b: 1/3, c: 0/3
    assert r.agreement == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert (r.n_unanimous, r.n_items, r.n_judgings) == (1, 3, 3)


def test_pairwise_agreement_uses_only_items_every_judging_has():
    r = pairwise_agreement([{"a": 1, "b": 0}, {"a": 1}])
    assert (r.agreement, r.n_items) == (1.0, 1)
    assert math.isnan(pairwise_agreement([{"a": 1}, {"b": 1}]).agreement)
    with pytest.raises(ValueError):
        pairwise_agreement([{"a": 1}])


def test_pearson_matches_numpy_and_is_nan_without_variation():
    rng = np.random.default_rng(0)
    x, y = rng.random(20), rng.random(20)
    assert pearson(x, y) == pytest.approx(float(np.corrcoef(x, y)[0, 1]))
    assert math.isnan(pearson([1.0, 1.0, 1.0], [0.1, 0.5, 0.9]))
    assert math.isnan(pearson([0.1, 0.9], [0.2, 0.8]))


def test_within_group_correlation_ignores_differences_between_groups():
    # two arms far apart on both axes, no relation inside either
    groups = {
        "low": ([0.1, 0.2, 0.1, 0.2], [0.1, 0.1, 0.2, 0.2]),
        "high": ([0.8, 0.9, 0.8, 0.9], [0.8, 0.8, 0.9, 0.9]),
    }
    flat_x = [v for x, _ in groups.values() for v in x]
    flat_y = [v for _, y in groups.values() for v in y]
    assert pearson(flat_x, flat_y) > 0.9
    assert within_group_pearson(groups) == pytest.approx(0.0, abs=1e-9)


def test_leave_one_run_out_shows_the_run_that_carries_a_contrast():
    tasks = [f"t{i}" for i in range(10)]

    def cell(rate):
        return {(t, 0): rate for t in tasks}

    arm = {"s0": cell(0.5), "s1": cell(0.5), "s2": cell(0.1)}
    ref = {"s0": cell(0.5), "s1": cell(0.5)}
    loo = leave_one_run_out(arm, ref)
    assert loo["s2"] == pytest.approx(0.0)
    assert loo["s0"] == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        leave_one_run_out({"s0": cell(0.5)}, ref)
