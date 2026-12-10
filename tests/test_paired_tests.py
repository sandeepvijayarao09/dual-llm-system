"""router.paired_tests — exact McNemar statistics and reproducibility."""

import json
import math

import pytest

from router import paired_tests
from router.paired_tests import holm, mcnemar_exact, paired


def test_mcnemar_exact_matches_binomial_tail():
    # 12 vs 1: 2 * P(X <= 1), X ~ Bin(13, 0.5)
    assert mcnemar_exact(12, 1) == pytest.approx(2 * (1 + 13) / 2**13)
    assert mcnemar_exact(1, 12) == mcnemar_exact(12, 1)          # two-sided, symmetric
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0                            # capped at 1


def test_mcnemar_reproduces_the_review_number():
    # router v0 alone vs the word-count rule (FINDINGS.md §3)
    p = mcnemar_exact(54, 25)
    assert p == pytest.approx(2 * sum(math.comb(79, i) for i in range(26)) / 2**79)
    assert round(p, 4) == 0.0015


def test_paired_counts_only_discordant_queries():
    a = [True, True, False, False, True]
    b = [True, False, True, False, False]
    r = paired(a, b)
    assert (r["fixes"], r["breaks"]) == (2, 1)
    assert r["delta_pp"] == pytest.approx(20.0)
    with pytest.raises(ValueError):
        paired([True], [True, False])


def test_holm_is_monotone_and_never_below_raw():
    raw = [0.01, 0.04, 0.03, 0.5]
    adj = holm(raw)
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert all(a >= r for a, r in zip(adj, raw))


def test_committed_paired_results_reproduce():
    with open(paired_tests.RESULTS_JSON, encoding="utf-8") as f:
        committed = json.load(f)
    fresh = json.loads(json.dumps(paired_tests.run()))
    assert fresh == committed
    counts = {(r["a"], r["b"]): (r["fixes"], r["breaks"]) for r in fresh["comparisons"]}
    assert counts[("router v0 alone", "word-count rule")] == (54, 25)
    assert counts[("cascade v1 -> Gemma", "cascade v0 -> Gemma")] == (12, 1)
