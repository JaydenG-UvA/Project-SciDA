"""Sanity checks for markov.py. No pytest dependency, run directly:

    python3 src/markov/test_markov.py
"""
from markov import cosine_similarity, generate_by_order, similarity_by_order


def test_cosine_similarity_identical_texts_is_one():
    text = "the cat sat on the mat the cat ran"
    assert abs(cosine_similarity(text, text, n=1) - 1.0) < 1e-9


def test_cosine_similarity_disjoint_texts_is_zero():
    assert cosine_similarity("apples bananas apples", "cars trucks cars", n=1) == 0.0


def test_cosine_similarity_empty_text_is_zero():
    assert cosine_similarity("", "some words here", n=1) == 0.0


def test_cosine_similarity_partial_overlap_between_zero_and_one():
    score = cosine_similarity("the cat sat on the mat", "the dog sat on the rug", n=1)
    assert 0.0 < score < 1.0


def test_cosine_similarity_bigrams_stricter_than_unigrams():
    # same words, different order: unigram overlap stays high, bigram overlap drops
    text_a = "red green blue yellow"
    text_b = "yellow blue green red"
    assert cosine_similarity(text_a, text_b, n=1) > cosine_similarity(text_a, text_b, n=2)


def test_similarity_by_order_scores_every_generated_order():
    by_order = generate_by_order("the cat sat on the mat and the cat ran away",
                                  orders=(1, 2), length=10)
    scores = similarity_by_order(by_order, "the cat sat on the mat", n=1)
    assert set(scores) == {1, 2}
    assert all(0.0 <= score <= 1.0 for score in scores.values())


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
