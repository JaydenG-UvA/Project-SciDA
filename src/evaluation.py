"""Turn bigram scores into detection rates.

A review is flagged when its score is below the threshold: the score that 5%
of human reviews the model has not seen fall below. Reviews are scored on
their first words ("first") and on a stretch of the same length from a random
place ("random").
"""
import random

import numpy as np

from bigram_score import log_probabilities
from text_lengths import TARGET_LENGTHS, tokenize

SEED = 202627
FALSE_ALARM_RATE = 0.05
RESAMPLES = 5000
PLACES = ("first", "random")


def window_scores(tokens, model, lengths, rng):
    """Scores of one review per length, as {(place, length): score}."""
    logs = log_probabilities(tokens, model)
    scores = {}
    for length in lengths:
        random_start = rng.randrange(len(tokens) - length + 1)
        for place, start in (("first", 0), ("random", random_start)):
            stretch = logs[start:start + length - 1]  # n words, n - 1 pairs
            scores[place, length] = sum(stretch) / len(stretch)
    return scores


def score_reviews(reviews, model, lengths=TARGET_LENGTHS, min_words=None,
                  seed=SEED):
    """window_scores for every review of at least min_words words.

    min_words defaults to the longest length, so every length is cut from the
    same reviews.
    """
    if min_words is None:
        min_words = max(lengths)
    if min_words < max(lengths):
        raise ValueError("min_words must be at least the longest length")

    rng = random.Random(seed)
    scored = []
    for review in reviews:
        tokens = tokenize(review["text"])
        if len(tokens) < min_words:
            continue
        scored.append({
            "source": review["source"],
            "paper": review["paper"],
            "conference": review["conference"],
            "scores": window_scores(tokens, model, lengths, rng),
        })
    return scored


def scores_of(scored, source, place, length):
    """Papers and scores of one source at one place and length."""
    rows = [row for row in scored if row["source"] == source]
    papers = [row["paper"] for row in rows]
    scores = np.array([row["scores"][place, length] for row in rows])
    return papers, scores


def threshold(human_scores, false_alarm_rate=FALSE_ALARM_RATE):
    """The score that this share of the human scores fall below."""
    return np.percentile(human_scores, 100 * false_alarm_rate)


def counts_per_paper(papers, flags, all_papers):
    """Per paper: how many reviews were flagged and how many it has."""
    position = {paper: i for i, paper in enumerate(all_papers)}
    flagged = np.zeros(len(all_papers))
    total = np.zeros(len(all_papers))
    for paper, flag in zip(papers, flags):
        flagged[position[paper]] += flag
        total[position[paper]] += 1
    return flagged, total


def bootstrap_rates(counts, resamples=RESAMPLES, seed=SEED):
    """Flag rate of every group in each bootstrap resample.

    counts[group] = (flagged per paper, reviews per paper). We resample papers,
    because reviews of one paper are not independent. All groups get the same
    resamples, so their rates can be subtracted.
    """
    rng = np.random.default_rng(seed)
    n_papers = len(next(iter(counts.values()))[1])
    rates = {group: np.zeros(resamples) for group in counts}
    for i in range(resamples):
        drawn = rng.integers(0, n_papers, n_papers)
        for group, (flagged, total) in counts.items():
            rates[group][i] = flagged[drawn].sum() / total[drawn].sum()
    return rates


def interval(values, level=0.95):
    """The middle `level` share of the values, as (low, high)."""
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return low, high


def detection_rates(threshold_scored, check_scored, sources, place, length,
                    resamples=RESAMPLES, seed=SEED):
    """Flag rate of every source at one place and length.

    The threshold comes from the human reviews in threshold_scored, the rates
    from check_scored. Returns (rates, bootstrap rates), both per source.
    """
    _, threshold_scores = scores_of(threshold_scored, "human", place, length)
    limit = threshold(threshold_scores)

    all_papers = sorted({row["paper"] for row in check_scored})
    rates = {}
    counts = {}
    for source in sources:
        papers, scores = scores_of(check_scored, source, place, length)
        flags = scores < limit
        rates[source] = flags.mean()
        counts[source] = counts_per_paper(papers, flags, all_papers)
    return rates, bootstrap_rates(counts, resamples, seed)
