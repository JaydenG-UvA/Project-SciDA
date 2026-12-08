"""Cut review text down to the fixed word lengths the project tests at.

Shared by the bigram detector (RQ1) and the Markov generator comparison (RQ2): both
need the same reviews cut to the same lengths so detection rates are comparable across
them. See docs/project_discription.md: "The text lengths we will initially test for
are 50, 100, 200, 400, 800."
"""
import re

TARGET_LENGTHS = (50, 100, 200, 400, 800)


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def cut_to_length(text, length):
    """First `length` words of text, or None if the text is too short to reach it."""
    tokens = tokenize(text)
    if len(tokens) < length:
        return None
    return " ".join(tokens[:length])


def cut_to_all_lengths(text, lengths=TARGET_LENGTHS):
    """{length: cut_text} for every length the text is long enough for."""
    tokens = tokenize(text)
    return {length: " ".join(tokens[:length]) for length in lengths if len(tokens) >= length}


def cut_rows_to_length(rows, length, text_key="text"):
    """Keep only rows long enough for `length`, each with `text` replaced by the cut text.
    `rows` is a list of dicts (e.g. from csv.DictReader) with at least a `text_key` field."""
    out = []
    for row in rows:
        cut = cut_to_length(row[text_key], length)
        if cut is None:
            continue
        out.append({**row, text_key: cut})
    return out
