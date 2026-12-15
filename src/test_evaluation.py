"""Sanity checks for evaluation.py. No pytest dependency, run directly:

    python3 src/test_evaluation.py
"""
import math
import random

import numpy as np

from bigram_score import bigram_score, count_bigrams
from evaluation import (bootstrap_rates, counts_per_paper, detection_rates,
                        interval, score_reviews, scores_of, threshold,
                        window_scores)

MODEL = count_bigrams(["the cat sat on the mat", "the dog sat on the cat",
                       "a cat ran"])
TOKENS = "the cat sat on the mat and the dog ran on the cat".split()


def test_window_scores_first_words_match_bigram_score():
    scores = window_scores(TOKENS, MODEL, lengths=(4, 8), rng=random.Random(1))
    for length in (4, 8):
        expected = bigram_score(" ".join(TOKENS[:length]), MODEL)
        assert math.isclose(scores["first", length], expected)


def test_window_scores_random_stretch_is_some_stretch_of_the_review():
    scores = window_scores(TOKENS, MODEL, lengths=(4,), rng=random.Random(1))
    possible = [bigram_score(" ".join(TOKENS[start:start + 4]), MODEL)
                for start in range(len(TOKENS) - 4 + 1)]
    assert any(math.isclose(scores["random", 4], score) for score in possible)
    # at full length the only stretch is the whole review
    whole = len(TOKENS)
    full = window_scores(TOKENS, MODEL, lengths=(whole,), rng=random.Random(1))
    assert math.isclose(full["random", whole], full["first", whole])


def test_score_reviews_leaves_out_short_reviews():
    reviews = [
        {"source": "human", "paper": "p1", "conference": "c",
         "text": " ".join(TOKENS)},
        {"source": "human", "paper": "p2", "conference": "c",
         "text": "too short"},
    ]
    scored = score_reviews(reviews, MODEL, lengths=(4, 8))
    assert [row["paper"] for row in scored] == ["p1"]
    assert set(scored[0]["scores"]) == {("first", 4), ("random", 4),
                                        ("first", 8), ("random", 8)}


def test_score_reviews_refuses_min_words_below_the_longest_length():
    try:
        score_reviews([], MODEL, lengths=(4, 8), min_words=5)
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


def test_threshold_is_the_5_percent_point():
    human_scores = list(range(101))
    assert math.isclose(threshold(human_scores), 5)
    assert math.isclose(threshold(human_scores, false_alarm_rate=0.10), 10)


def test_counts_per_paper():
    flagged, total = counts_per_paper(["a", "a", "c"], [True, False, True],
                                      all_papers=["a", "b", "c"])
    assert list(flagged) == [1, 0, 1]
    assert list(total) == [2, 0, 1]


def test_bootstrap_rates_same_papers_for_every_group():
    flagged = np.array([1.0, 0.0, 2.0, 0.0])
    total = np.array([2.0, 2.0, 2.0, 2.0])
    counts = {"one": (flagged, total), "two": (flagged, total)}
    rates = bootstrap_rates(counts, resamples=200)
    assert np.array_equal(rates["one"], rates["two"])  # same draws, so no diff
    assert rates["one"].min() >= 0 and rates["one"].max() <= 1
    assert len(set(rates["one"])) > 1


def test_bootstrap_rates_all_or_nothing():
    total = np.array([3.0, 1.0, 2.0])
    counts = {"all": (total, total), "none": (np.zeros(3), total)}
    rates = bootstrap_rates(counts, resamples=50)
    assert np.all(rates["all"] == 1) and np.all(rates["none"] == 0)


def test_interval_takes_the_middle_share():
    low, high = interval(np.arange(101), level=0.90)
    assert math.isclose(low, 5) and math.isclose(high, 95)


def scored_rows(source, scores):
    return [{"source": source, "paper": f"p{i}", "conference": "c",
             "scores": {("first", 4): score}}
            for i, score in enumerate(scores)]


def test_detection_rates_on_made_up_scores():
    threshold_scored = scored_rows("human", range(101))  # 5% point is 5
    check_scored = (scored_rows("human", [10] * 19 + [0])
                    + scored_rows("llm", [0] * 10 + [10] * 10))
    rates, bootstrap = detection_rates(threshold_scored, check_scored,
                                       ("human", "llm"), place="first",
                                       length=4, resamples=200)
    assert math.isclose(rates["human"], 0.05)
    assert math.isclose(rates["llm"], 0.50)
    low, high = interval(bootstrap["llm"])
    assert low < 0.50 < high


def test_scores_of_picks_one_source():
    scored = scored_rows("human", [1, 2]) + scored_rows("llm", [3])
    papers, scores = scores_of(scored, "llm", "first", 4)
    assert papers == ["p0"] and list(scores) == [3]


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
