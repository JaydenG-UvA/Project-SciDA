"""Sanity checks for reviews.py. No pytest dependency, run directly:

    python3 src/test_reviews.py
"""
import csv
import tempfile
from pathlib import Path

from reviews import load_reviews, split_papers

COLUMNS = ["label", "PaperId", "review-id", "summary", "rating", "main_review"]
ROWS = [
    {"label": "0", "PaperId": "7", "review-id": "r1",
     "summary": "A short summary.",
     "rating": "6: Marginally above acceptance threshold",
     "main_review": "The main part."},
    {"label": "1", "PaperId": "7", "review-id": "r1",
     "summary": "An LLM summary.",
     "rating": "8: Accept",
     "main_review": ""},
]


def write_raw_files(raw_dir):
    """The same two rows in the folder of every model."""
    for model in ("claude", "gemini", "gpt4o"):
        folder = Path(raw_dir) / "calibration" / model
        folder.mkdir(parents=True)
        path = folder / f"ICLR2021.calibration.{model}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(ROWS)


def test_load_reviews_keeps_each_human_review_once():
    with tempfile.TemporaryDirectory() as raw_dir:
        write_raw_files(raw_dir)
        reviews = load_reviews("calibration", raw_dir)
    sources = sorted(review["source"] for review in reviews)
    assert sources == ["claude", "gemini", "gpt4o", "human"]


def test_load_reviews_uses_only_the_text_columns():
    with tempfile.TemporaryDirectory() as raw_dir:
        write_raw_files(raw_dir)
        reviews = load_reviews("calibration", raw_dir)
    human = [review for review in reviews if review["source"] == "human"][0]
    assert human["text"] == "A short summary. The main part."  # no rating
    assert human["paper"] == "ICLR2021/7"
    assert human["conference"] == "ICLR2021"
    claude = [review for review in reviews if review["source"] == "claude"][0]
    assert claude["text"] == "An LLM summary."


def test_split_papers_keeps_a_paper_together_and_follows_the_shares():
    reviews = [{"paper": f"p{i // 3}"} for i in range(300)]  # 100 papers
    part_of = split_papers(reviews, {"threshold": 0.5, "check": 0.5})
    assert len(part_of) == 100
    parts = list(part_of.values())
    assert parts.count("threshold") == 50 and parts.count("check") == 50


def test_split_papers_gives_the_same_split_every_time():
    reviews = [{"paper": f"p{i}"} for i in range(50)]
    shares = {"a": 0.3, "b": 0.7}
    backwards = list(reversed(reviews))
    assert split_papers(reviews, shares) == split_papers(backwards, shares)
    first_seed = split_papers(reviews, shares, seed=1)
    assert first_seed != split_papers(reviews, shares, seed=2)


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")
