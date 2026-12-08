"""Sanity checks for text_lengths.py. No pytest dependency, run directly:

    python3 src/test_text_lengths.py
"""
from text_lengths import cut_to_all_lengths, cut_to_length, cut_rows_to_length, tokenize


def test_cut_to_length_exact_word_count():
    text = " ".join(f"word{i}" for i in range(100))
    cut = cut_to_length(text, 50)
    assert len(tokenize(cut)) == 50
    assert tokenize(cut) == tokenize(text)[:50]


def test_cut_to_length_too_short_returns_none():
    text = "only four words here"
    assert cut_to_length(text, 50) is None


def test_cut_to_length_exact_fit():
    text = " ".join(f"word{i}" for i in range(50))
    assert cut_to_length(text, 50) is not None


def test_cut_to_all_lengths_keeps_only_reachable_lengths():
    text = " ".join(f"word{i}" for i in range(120))
    cuts = cut_to_all_lengths(text)
    assert set(cuts) == {50, 100}
    assert len(tokenize(cuts[100])) == 100


def test_cut_rows_to_length_drops_short_rows_and_keeps_other_fields():
    rows = [
        {"text": " ".join(f"w{i}" for i in range(60)), "label": 0},
        {"text": "too short", "label": 1},
    ]
    out = cut_rows_to_length(rows, 50)
    assert len(out) == 1
    assert out[0]["label"] == 0
    assert len(tokenize(out[0]["text"])) == 50


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
