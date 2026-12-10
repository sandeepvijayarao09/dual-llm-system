"""
paired_tests.py — Paired exact McNemar tests on Eval-1000, from committed files.

Usage:
    python -m router.paired_tests     # table + router/paired_tests_results.{json,md}

Overlapping bootstrap intervals do not show that two routers are
indistinguishable: every system here is scored on the *same* 1,000 queries,
so the right comparison is paired. For each pair (A, B) we count

    fixes  = queries A gets right and B gets wrong
    breaks = queries A gets wrong and B gets right

and report the two-sided exact McNemar (binomial) p-value on fixes vs breaks.
Holm-adjusted p-values over the whole family are reported alongside.

No model calls. Inputs:
    router/models/router_v0.joblib, router_v1.joblib   the committed routers
    data/classifier_verdicts_1000.jsonl                cached Gemma 4 E4B verdicts
                                                       (router/live_cascade_eval.py --all)
The cascade defers to the cached verdict when router confidence is below
ML_ROUTER_CONFIDENCE_THRESHOLD (0.65), exactly as router/refine.py scores it.
The word-count rule is router/ablation.py's baseline_length(q, 8): at most
8 \\w+ tokens -> small. (Its threshold was picked on Eval-1000; see
router/threshold_selection.py for the dev-selected version.)

These are routing-label accuracies on a length-confounded benchmark
(FINDINGS.md §4), not answer quality.
"""

from __future__ import annotations

import json
import math
import os

from config import ML_ROUTER_CONFIDENCE_THRESHOLD
from router.ablation import baseline_length
from router.eval_data import load_cases
from router.ml_router import MLRouter

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
VERDICTS_PATH = os.path.join(ROOT, "data", "classifier_verdicts_1000.jsonl")
RESULTS_JSON = os.path.join(HERE, "paired_tests_results.json")
RESULTS_MD = os.path.join(HERE, "paired_tests_results.md")
ROUTERS = {"v0": "router_v0.joblib", "v1": "router_v1.joblib"}
WORD_RULE_MAX = 8

# (system A, system B): A is the candidate, B the reference
COMPARISONS = [
    ("router v0 alone", "word-count rule"),
    ("cascade v0 -> Gemma", "word-count rule"),
    ("router v1 alone", "word-count rule"),
    ("cascade v1 -> Gemma", "word-count rule"),
    ("Gemma alone", "word-count rule"),
    ("router v1 alone", "router v0 alone"),
    ("cascade v1 -> Gemma", "cascade v0 -> Gemma"),
    ("cascade v1 -> Gemma", "Gemma alone"),
]


def mcnemar_exact(fixes: int, breaks: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of min(fixes, breaks) at p = 0.5."""
    n, k = fixes + breaks, min(fixes, breaks)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvalues: list[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def paired(a: list[bool], b: list[bool]) -> dict:
    if len(a) != len(b):
        raise ValueError("paired test needs both systems scored on the same queries")
    fixes = sum(x and not y for x, y in zip(a, b))
    breaks = sum(y and not x for x, y in zip(a, b))
    return {"fixes": fixes, "breaks": breaks,
            "accuracy_a": sum(a) / len(a), "accuracy_b": sum(b) / len(b),
            "delta_pp": 100 * (sum(a) - sum(b)) / len(a),
            "p_exact_mcnemar": mcnemar_exact(fixes, breaks)}


def correctness(cases, verdicts: dict[str, str]) -> dict[str, list[bool]]:
    """Per-query correctness of every system, in Eval-1000 order."""
    truth = [gt for _, gt, _ in cases]
    out = {"word-count rule": [baseline_length(q, WORD_RULE_MAX) == gt for q, gt, _ in cases],
           "Gemma alone": [verdicts[q] == gt for q, gt, _ in cases]}
    for name, fname in ROUTERS.items():
        router = MLRouter.load(os.path.join(HERE, "models", fname))
        preds = [router.predict(q) for q, _, _ in cases]
        out[f"router {name} alone"] = [p.decision == t for p, t in zip(preds, truth)]
        out[f"cascade {name} -> Gemma"] = [
            (verdicts[q] if p.confidence < ML_ROUTER_CONFIDENCE_THRESHOLD else p.decision) == t
            for (q, _, _), p, t in zip(cases, preds, truth)]
    return out


def run() -> dict:
    cases = load_cases("eval_1000.jsonl")
    with open(VERDICTS_PATH, encoding="utf-8") as f:
        verdicts = {r["query"]: r["final"] for r in map(json.loads, f)}
    ok = correctness(cases, verdicts)
    misleads = [not c for c in ok["word-count rule"]]   # queries where length alone misleads
    rows = [{"a": a, "b": b, **paired(ok[a], ok[b])} for a, b in COMPARISONS]
    for r, p in zip(rows, holm([r["p_exact_mcnemar"] for r in rows])):
        r["p_holm"] = p
    return {"n": len(cases), "eval_set": "eval_1000.jsonl",
            "cascade_threshold": ML_ROUTER_CONFIDENCE_THRESHOLD,
            "word_rule": f"<= {WORD_RULE_MAX} \\w+ tokens -> small",
            "verdicts": "data/classifier_verdicts_1000.jsonl",
            "accuracy": {k: sum(v) / len(v) for k, v in ok.items()},
            "n_length_misleads": sum(misleads),
            "accuracy_where_length_misleads": {
                k: sum(c for c, m in zip(v, misleads) if m) / sum(misleads) for k, v in ok.items()},
            "comparisons": rows}


def fmt_p(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


def to_markdown(res: dict) -> str:
    lines = [
        "# Paired tests on Eval-1000",
        "",
        "Generated by `python -m router.paired_tests` (no model calls). Exact McNemar",
        "test on the same 1,000 queries; *fixes* = A right and B wrong, *breaks* = A wrong",
        "and B right. Holm-adjusted over the 8 comparisons. Cascades use the cached Gemma",
        f"4 E4B verdicts at threshold {res['cascade_threshold']}. Word-count rule:",
        f"`{res['word_rule']}` (threshold picked on Eval-1000; see",
        "`router/threshold_selection_results.md`). Routing-label accuracy, not answer quality.",
        "",
        "| A | B | Acc A | Acc B | Δ (pp) | Fixes | Breaks | p (exact) | p (Holm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["comparisons"]:
        lines.append(f"| {r['a']} | {r['b']} | {r['accuracy_a']:.1%} | {r['accuracy_b']:.1%} "
                     f"| {r['delta_pp']:+.1f} | {r['fixes']} | {r['breaks']} "
                     f"| {fmt_p(r['p_exact_mcnemar'])} | {fmt_p(r['p_holm'])} |")
    lines += ["", f"Accuracy on the {res['n_length_misleads']} queries where the word-count rule "
              "is wrong (length misleads):", ""]
    lines += [f"- {k}: {v:.1%}" for k, v in res["accuracy_where_length_misleads"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    res = run()
    md = to_markdown(res)
    print(md)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
    with open(RESULTS_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Saved to {os.path.normpath(RESULTS_JSON)} and {os.path.normpath(RESULTS_MD)}")


if __name__ == "__main__":
    main()
