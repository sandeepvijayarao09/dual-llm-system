"""router.threshold_selection — thresholds chosen without Eval-1000."""

import json

from router import threshold_selection
from router.threshold_selection import best_word_threshold, stratified_folds


def test_stratified_folds_partition_and_balance():
    labels = ["big"] * 30 + ["small"] * 70
    folds = stratified_folds(labels, 10)
    flat = sorted(i for f in folds for i in f)
    assert flat == list(range(100))
    assert all(sum(labels[i] == "big" for i in f) == 3 for f in folds)


def test_word_threshold_ties_go_to_the_smaller_value():
    data = [("hi", "small"), ("one two three four five six seven eight nine ten "
                              "eleven twelve thirteen fourteen fifteen sixteen seventeen "
                              "eighteen nineteen twenty twenty-one twenty-two twenty-three "
                              "twenty-four twenty-five", "big")]
    t, acc, ties = best_word_threshold(data)
    assert acc == 1.0 and t == ties[0] == 3


def test_threshold_selection_never_uses_eval_1000():
    seed = threshold_selection.load_seed()
    test = threshold_selection.load_cases("eval_1000.jsonl")
    dev = threshold_selection.dev_set(seed, test)
    held = {threshold_selection._norm(q) for q, _, _ in test}
    assert dev and not any(threshold_selection._norm(q) in held for q, _ in dev)
    assert len(dev) == 438


def test_committed_threshold_results_reproduce():
    with open(threshold_selection.RESULTS_JSON, encoding="utf-8") as f:
        committed = json.load(f)
    fresh = json.loads(json.dumps(threshold_selection.run()))   # int keys -> str, as on disk
    assert fresh == committed
