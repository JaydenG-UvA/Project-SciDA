"""Bigram score: how likely the word sequence of a text is under a model of human reviews.

The model counts how often each word follows another in human-written reviews. A text
then gets the average log-probability of its words, each one given the word before it.
A score closer to 0 means the text looks more like the reviews the model was built from.

This is the score for research queston 1. It only gives the number per text: the
threshold that decides when a text gets flagged is set separately, namely on human
reviews the model has not seen.
"""
import math

from text_lengths import tokenize

# Added to every pair count so a pair the model has never seen doesn't get probability 0.
DEFAULT_SMOOTHING = 1


def count_bigrams(texts):
    """Build the model from a list of texts. Pairs never run across two texts.

    Returns a dictionary with:
      pair_counts[previous][word] = how many times word came right after previous
      context_counts[previous]    = how many times previous was followed by any word
      vocabulary_size             = how many different words were seen
    """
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
    """P(word | previous), with `smoothing` added to the count of every possible pair."""
    pair_count = model["pair_counts"].get(previous, {}).get(word, 0)
    context_count = model["context_counts"].get(previous, 0)
    possible_words = model["vocabulary_size"] + 1  # + 1 stands for any word the model never saw
    return (pair_count + smoothing) / (context_count + smoothing * possible_words)


def bigram_score(text, model, smoothing=DEFAULT_SMOOTHING):
    """Average log-probability per word of a text. None if the text has fewer than 2 words."""
    tokens = tokenize(text)
    if len(tokens) < 2:
        return None
    total = 0.0
    for previous, word in zip(tokens, tokens[1:]):
        total += math.log(word_probability(model, previous, word, smoothing))
    return total / (len(tokens) - 1)  # the first word has no word before it


def score_texts(texts, model, smoothing=DEFAULT_SMOOTHING):
    """bigram_score for every text in a list, skipping texts that are too short to score."""
    scores = [bigram_score(text, model, smoothing) for text in texts]
    return [score for score in scores if score is not None]
