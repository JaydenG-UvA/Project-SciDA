"""Sanity checks for bigram_score.py. No pytest dependency, run directly:

    python3 src/test_bigram_score.py
"""
import math

from bigram_score import (bigram_score, count_bigrams, log_probabilities,
                          score_texts, word_probability)

TEXTS = ["the cat sat", "the cat ran", "the dog sat"]


def test_count_bigrams_counts_pairs_and_contexts():
    model = count_bigrams(TEXTS)
    assert model["pair_counts"]["the"] == {"cat": 2, "dog": 1}
    assert model["pair_counts"]["cat"] == {"sat": 1, "ran": 1}
    assert model["context_counts"]["the"] == 3
    assert model["vocabulary_size"] == 5


def test_count_bigrams_does_not_pair_across_texts():
    model = count_bigrams(["a b", "c d"])
    assert "b" not in model["pair_counts"]  # no pair "b c"


def test_word_probability_by_hand():
    model = count_bigrams(TEXTS)
    # seen pair: (2 + 1) / (3 + 1 * 6)
    assert math.isclose(word_probability(model, "the", "cat"), 3 / 9)
    # unseen pair
    assert math.isclose(word_probability(model, "the", "sat"), 1 / 9)
    # unseen previous word
    assert math.isclose(word_probability(model, "bird", "sat"), 1 / 6)


def test_probabilities_after_a_word_sum_to_one():
    model = count_bigrams(TEXTS)
    known_words = ["the", "cat", "sat", "ran", "dog"]
    total = sum(word_probability(model, "the", word) for word in known_words)
    total += word_probability(model, "the", "some-unknown-word")
    assert math.isclose(total, 1.0)


def test_bigram_score_by_hand():
    model = count_bigrams(TEXTS)
    # P(cat | the) = 3/9 and P(sat | cat) = 2/8
    expected = (math.log(3 / 9) + math.log(2 / 8)) / 2
    assert math.isclose(bigram_score("the cat sat", model), expected)


def test_log_probabilities_one_per_pair():
    model = count_bigrams(TEXTS)
    logs = log_probabilities(["the", "cat", "sat"], model)
    assert len(logs) == 2
    assert math.isclose(logs[0], math.log(3 / 9))
    assert math.isclose(logs[1], math.log(2 / 8))
    assert log_probabilities(["cat"], model) == []


def test_seen_text_scores_higher_than_shuffled_text():
    model = count_bigrams(TEXTS)
    seen = bigram_score("the cat sat", model)
    assert seen > bigram_score("sat the cat", model)


def test_too_short_text_has_no_score():
    model = count_bigrams(TEXTS)
    assert bigram_score("cat", model) is None
    assert bigram_score("", model) is None
    assert len(score_texts(["the cat sat", "cat", ""], model)) == 1


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
