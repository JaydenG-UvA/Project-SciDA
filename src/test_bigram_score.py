"""Sanity checks for bigram_score.py. No pytest dependency, run directly:

    python3 src/test_bigram_score.py
"""
import math

from bigram_score import bigram_score, count_bigrams, score_texts, word_probability

TEXTS = ["the cat sat", "the cat ran", "the dog sat"]


def test_count_bigrams_counts_pairs_and_contexts():
    model = count_bigrams(TEXTS)
    assert model["pair_counts"]["the"] == {"cat": 2, "dog": 1}
    assert model["pair_counts"]["cat"] == {"sat": 1, "ran": 1}
    assert model["context_counts"]["the"] == 3
    assert model["vocabulary_size"] == 5  # the, cat, sat, ran, dog


def test_count_bigrams_does_not_pair_across_texts():
    model = count_bigrams(["a b", "c d"])
    assert "b" not in model["pair_counts"]  # "b c" would run from one text into the next


def test_word_probability_by_hand():
    model = count_bigrams(TEXTS)
    # "cat" after "the": (2 + 1) / (3 + 1 * 6), with 5 known words + 1 for unknown words
    assert math.isclose(word_probability(model, "the", "cat"), 3 / 9)
    # a pair that was never seen still gets a small probability
    assert math.isclose(word_probability(model, "the", "sat"), 1 / 9)
    # a previous word that was never seen: every next word is equally likely
    assert math.isclose(word_probability(model, "bird", "sat"), 1 / 6)


def test_probabilities_after_a_word_sum_to_one():
    model = count_bigrams(TEXTS)
    known_words = ["the", "cat", "sat", "ran", "dog"]
    total = sum(word_probability(model, "the", word) for word in known_words)
    total += word_probability(model, "the", "some-unknown-word")
    assert math.isclose(total, 1.0)


def test_bigram_score_by_hand():
    model = count_bigrams(TEXTS)
    # "the cat sat": P(cat | the) = 3/9 and P(sat | cat) = (1 + 1) / (2 + 6) = 2/8
    expected = (math.log(3 / 9) + math.log(2 / 8)) / 2
    assert math.isclose(bigram_score("the cat sat", model), expected)


def test_seen_text_scores_higher_than_shuffled_text():
    model = count_bigrams(TEXTS)
    assert bigram_score("the cat sat", model) > bigram_score("sat the cat", model)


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
