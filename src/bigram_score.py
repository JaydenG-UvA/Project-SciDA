"""Bigram score: the average log-probability per word of a text, under a model
of which word follows which in human reviews. A score closer to 0 means the
text looks more like those reviews.
"""
import math

from text_lengths import tokenize

# Added to every pair count, so an unseen pair does not get probability 0.
DEFAULT_SMOOTHING = 1


def count_bigrams(texts):
    """Build the model: per word, how often each word follows it."""
    pair_counts = {}
    context_counts = {}
    vocabulary = set()
    for text in texts:
        tokens = tokenize(text)
        vocabulary.update(tokens)
        for previous, word in zip(tokens, tokens[1:]):
            row = pair_counts.setdefault(previous, {})
            row[word] = row.get(word, 0) + 1
            context_counts[previous] = context_counts.get(previous, 0) + 1
    return {
        "pair_counts": pair_counts,
        "context_counts": context_counts,
        "vocabulary_size": len(vocabulary),
    }


def word_probability(model, previous, word, smoothing=DEFAULT_SMOOTHING):
    """P(word | previous), smoothed."""
    pair_count = model["pair_counts"].get(previous, {}).get(word, 0)
    context_count = model["context_counts"].get(previous, 0)
    possible_words = model["vocabulary_size"] + 1  # + 1 for unseen words
    total = context_count + smoothing * possible_words
    return (pair_count + smoothing) / total


def log_probabilities(tokens, model, smoothing=DEFAULT_SMOOTHING):
    """Log-probability of every word given the word before it."""
    return [math.log(word_probability(model, previous, word, smoothing))
            for previous, word in zip(tokens, tokens[1:])]


def bigram_score(text, model, smoothing=DEFAULT_SMOOTHING):
    """Average log-probability per word, None for fewer than 2 words."""
    tokens = tokenize(text)
    if len(tokens) < 2:
        return None
    logs = log_probabilities(tokens, model, smoothing)
    return sum(logs) / len(logs)


def score_texts(texts, model, smoothing=DEFAULT_SMOOTHING):
    """bigram_score of every text that is long enough to score."""
    scores = [bigram_score(text, model, smoothing) for text in texts]
    return [score for score in scores if score is not None]
