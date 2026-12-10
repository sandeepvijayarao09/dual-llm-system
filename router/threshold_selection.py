"""
threshold_selection.py — Choose the baselines' thresholds without Eval-1000.

Usage:
    python -m router.threshold_selection   # table + router/threshold_selection_results.{json,md}

Two thresholds appear in the headline comparisons:

1. The word-count rule (at most t \\w+ tokens -> small). router/ablation.py
   picks t in 3..24 by accuracy *on Eval-1000*, i.e. on the test set, which
   flatters the baseline. Here t is chosen only on labelled data that is not
   Eval-1000:
       seed  the 239 training examples (router/seed_data.py)
       dev   Eval-500 minus its overlaps with Eval-1000 and the seed set
             (438 queries; the same dev set router/refine.py used for v1)
   by (a) accuracy on seed, (b) accuracy on dev, (c) accuracy on seed + dev,
   and (d) 10-fold stratified CV over seed + dev (the threshold picked in
   each training fold; reported so the choice's stability is visible).
   The chosen t is then applied once to Eval-1000.

2. The cascade's deferral threshold (router confidence < 0.65 -> LLM
   classifier). It was not tuned on Eval-1000: it entered config.py on
   2026-04-19 (commit 25bab4f), before Eval-500 and Eval-1000 existed
   (2026-04-22), and the course report says it was set by eye from
   confidence histograms on the seed data. A dev-set re-selection would need
   Gemma verdicts on the dev queries, which are not committed (and are not
   regenerated here). As a sensitivity check only, we report nested 10-fold
   CV *within* Eval-1000: the threshold is tuned on nine folds and scored on
   the tenth, which estimates what test-set tuning would honestly buy.

No model calls. Ties are broken towards the smaller threshold.
"""

from __future__ import annotations

import json
import os
import re

import numpy as np

from config import ML_ROUTER_CONFIDENCE_THRESHOLD
from router.ablation import baseline_length
from router.eval_data import load_cases
from router.ml_router import MLRouter
from router.paired_tests import mcnemar_exact
from router.seed_data import load_seed

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
VERDICTS_PATH = os.path.join(ROOT, "data", "classifier_verdicts_1000.jsonl")
RESULTS_JSON = os.path.join(HERE, "threshold_selection_results.json")
RESULTS_MD = os.path.join(HERE, "threshold_selection_results.md")
WORD_GRID = list(range(3, 25))           # router/ablation.py's grid
DEFER_GRID = [round(x, 2) for x in np.arange(0.50, 1.0001, 0.01)]
SEED = 0
N_FOLDS = 10


def _norm(q: str) -> str:                 # router/refine.py's dev-set normalisation
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


def dev_set(seed: list[tuple[str, str]], test: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    held = {_norm(q) for q, _, _ in test} | {_norm(q) for q, _ in seed}
    return [(q, lbl) for q, lbl, _ in load_cases("eval_500.jsonl") if _norm(q) not in held]


def rule_accuracy(data: list[tuple[str, str]], t: int) -> float:
    return float(np.mean([baseline_length(q, t) == lbl for q, lbl in data]))


def best_word_threshold(data: list[tuple[str, str]]) -> tuple[int, float, list[int]]:
    """(chosen t, its accuracy, every t tied at that accuracy)."""
    accs = {t: rule_accuracy(data, t) for t in WORD_GRID}
    top = max(accs.values())
    ties = [t for t in WORD_GRID if np.isclose(accs[t], top)]
    return ties[0], top, ties


def stratified_folds(labels: list[str], k: int, seed: int = SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for lbl in sorted(set(labels)):
        idx = np.array([i for i, y in enumerate(labels) if y == lbl])
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % k].append(int(i))
    return [np.array(sorted(f)) for f in folds]


def bootstrap_ci(correct: np.ndarray, n: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    means = rng.choice(correct, size=(n, len(correct))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def word_rule_section(seed, dev, test) -> dict:
    test_xy = [(q, lbl) for q, lbl, _ in test]
    pool = seed + dev
    out: dict = {"grid": [WORD_GRID[0], WORD_GRID[-1]], "n_seed": len(seed), "n_dev": len(dev),
                 "selections": [], "test_accuracy_by_threshold":
                 {t: rule_accuracy(test_xy, t) for t in WORD_GRID}}
    for name, data in (("seed (239)", seed), (f"dev ({len(dev)})", dev),
                       (f"seed + dev ({len(pool)})", pool)):
        t, acc, ties = best_word_threshold(data)
        out["selections"].append({"selected_on": name, "threshold": t, "selection_accuracy": acc,
                                  "tied_thresholds": ties,
                                  "eval1000_accuracy": rule_accuracy(test_xy, t)})

    folds = stratified_folds([lbl for _, lbl in pool], N_FOLDS)
    chosen, held_correct = [], 0
    for f in folds:
        train = [pool[i] for i in range(len(pool)) if i not in set(f.tolist())]
        t, _, _ = best_word_threshold(train)
        chosen.append(t)
        held_correct += sum(baseline_length(pool[i][0], t) == pool[i][1] for i in f)
    mode = max(set(chosen), key=lambda t: (chosen.count(t), -t))
    out["cv_seed_dev"] = {"folds": N_FOLDS, "thresholds_chosen": chosen, "modal_threshold": mode,
                          "cv_accuracy": held_correct / len(pool),
                          "eval1000_accuracy": rule_accuracy(test_xy, mode)}
    t_test, acc_test, ties_test = best_word_threshold(test_xy)
    out["tuned_on_eval1000"] = {"threshold": t_test, "accuracy": acc_test, "tied_thresholds": ties_test}
    return out


def deferral_section(test) -> dict:
    with open(VERDICTS_PATH, encoding="utf-8") as f:
        verdicts = {r["query"]: r["final"] for r in map(json.loads, f)}
    truth = np.array([gt for _, gt, _ in test])
    clf_ok = np.array([verdicts[q] for q, _, _ in test]) == truth
    labels = [gt for _, gt, _ in test]
    folds = stratified_folds(labels, N_FOLDS)
    out = {"shipped": ML_ROUTER_CONFIDENCE_THRESHOLD, "grid": [DEFER_GRID[0], DEFER_GRID[-1], 0.01],
           "routers": {}}
    for name, fname in (("v0", "router_v0.joblib"), ("v1", "router_v1.joblib")):
        router = MLRouter.load(os.path.join(HERE, "models", fname))
        preds = [router.predict(q) for q, _, _ in test]
        conf = np.array([p.confidence for p in preds])
        ml_ok = np.array([p.decision for p in preds]) == truth

        def acc(idx, t, conf=conf, ml_ok=ml_ok):
            return float(np.where(conf[idx] < t, clf_ok[idx], ml_ok[idx]).mean())

        all_idx = np.arange(len(test))
        fixed = np.where(conf < ML_ROUTER_CONFIDENCE_THRESHOLD, clf_ok, ml_ok)
        oof = np.zeros(len(test), dtype=bool)
        chosen = []
        for f in folds:
            train = np.setdiff1d(all_idx, f)
            scores = [acc(train, t) for t in DEFER_GRID]
            t = DEFER_GRID[int(np.argmax(scores))]
            chosen.append(t)
            oof[f] = np.where(conf[f] < t, clf_ok[f], ml_ok[f])
        fixes = int((oof & ~fixed).sum())
        breaks = int((~oof & fixed).sum())
        best = max(DEFER_GRID, key=lambda t: acc(all_idx, t))
        out["routers"][name] = {
            "shipped_accuracy": float(fixed.mean()),
            "shipped_deferred": float((conf < ML_ROUTER_CONFIDENCE_THRESHOLD).mean()),
            "in_sample_best_threshold": best,
            "in_sample_best_accuracy": acc(all_idx, best),
            "nested_cv_thresholds_chosen": chosen,
            "nested_cv_accuracy": float(oof.mean()),
            "nested_cv_ci": list(bootstrap_ci(oof.astype(float))),
            "nested_cv_vs_shipped": {"fixes": fixes, "breaks": breaks,
                                     "p_exact_mcnemar": mcnemar_exact(fixes, breaks)},
        }
    return out


def run() -> dict:
    seed = load_seed()
    test = load_cases("eval_1000.jsonl")
    dev = dev_set(seed, test)
    return {"word_rule": word_rule_section(seed, dev, test), "deferral": deferral_section(test)}


def to_markdown(res: dict) -> str:
    w, d = res["word_rule"], res["deferral"]
    L = ["# Threshold selection without the test set", "",
         "Generated by `python -m router.threshold_selection` (no model calls).", "",
         "## Word-count rule (≤ t `\\w+` tokens → small)", "",
         f"Grid t = {w['grid'][0]}..{w['grid'][1]}. Selection never sees Eval-1000; the "
         "chosen t is then scored once on Eval-1000. Ties go to the smaller t.", "",
         "| Selected on | t | Selection acc. | Tied t | Eval-1000 acc. |",
         "|---|---|---|---|---|"]
    for s in w["selections"]:
        L.append(f"| {s['selected_on']} | {s['threshold']} | {s['selection_accuracy']:.1%} | "
                 f"{', '.join(map(str, s['tied_thresholds']))} | {s['eval1000_accuracy']:.1%} |")
    cv = w["cv_seed_dev"]
    L.append(f"| {cv['folds']}-fold CV over seed + dev (modal t) | {cv['modal_threshold']} | "
             f"{cv['cv_accuracy']:.1%} (CV) | per fold: {', '.join(map(str, cv['thresholds_chosen']))} "
             f"| {cv['eval1000_accuracy']:.1%} |")
    tt = w["tuned_on_eval1000"]
    L.append(f"| *Eval-1000 itself (ablation.py; optimistic)* | {tt['threshold']} | — | "
             f"{', '.join(map(str, tt['tied_thresholds']))} | {tt['accuracy']:.1%} |")
    acc = w["test_accuracy_by_threshold"]
    L += ["", "Eval-1000 accuracy of the rule near the optimum: " +
          ", ".join(f"t={t}: {acc[t]:.1%}" for t in range(6, 12)) + ".", "",
          "## Cascade deferral threshold", "",
          f"The shipped threshold ({d['shipped']}) predates both eval sets (config.py, "
          "commit 25bab4f, 2026-04-19; Eval-500/Eval-1000 were added on 2026-04-22) and "
          "was set by eye on seed-data confidence histograms (course report), so it was "
          "not tuned on Eval-1000. Gemma verdicts exist only for Eval-1000, so a dev-set "
          "re-selection is not possible from committed data. Sensitivity check: nested "
          f"10-fold CV inside Eval-1000 (threshold tuned on nine folds over "
          f"{d['grid'][0]}..{d['grid'][1]}, scored on the tenth).", "",
          "| Router | Shipped 0.65: acc. (deferred) | In-sample best t (acc.) | Nested-CV acc. [95% CI] | Nested CV vs shipped (fixes/breaks, p) |",
          "|---|---|---|---|---|"]
    for name, r in d["routers"].items():
        c = r["nested_cv_vs_shipped"]
        L.append(f"| {name} | {r['shipped_accuracy']:.1%} ({r['shipped_deferred']:.1%}) | "
                 f"{r['in_sample_best_threshold']:.2f} ({r['in_sample_best_accuracy']:.1%}) | "
                 f"{r['nested_cv_accuracy']:.1%} [{r['nested_cv_ci'][0]:.3f}, {r['nested_cv_ci'][1]:.3f}] | "
                 f"{c['fixes']}/{c['breaks']}, p = {c['p_exact_mcnemar']:.2g} |")
    return "\n".join(L) + "\n"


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
