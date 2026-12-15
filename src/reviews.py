"""Load the peer reviews from the raw data and divide them by paper.

A review is a dict with a source ("human", "claude", "gemini" or "gpt4o"),
paper (e.g. "ICLR2021/1234"), conference and text. The text uses only the
columns the reviewer wrote in, the same ones for every source.
"""
import csv
import random
from pathlib import Path

RAW_DIR = (Path(__file__).resolve().parent.parent
           / "data" / "raw" / "intel_peer_review")
MODELS = ("claude", "gemini", "gpt4o")
SEED = 202627

# Columns with written text, the review forms differ per conference.
TEXT_COLUMNS = (
    "review",
    "summary",
    "summary_of_the_paper",
    "main_review",
    "strengths",
    "weaknesses",
    "strength_and_weaknesses",
    "strengths_and_weaknesses",
    "clarity_quality_novelty_and_reproducibility",
    "questions",
    "limitations",
    "limitations_and_societal_impact",
    "summary_of_the_review",
)

# Reviewed after ChatGPT came out (30 November 2022), so a human review from
# these may have been written with an LLM.
AFTER_CHATGPT = ("NeurIPS2023", "ICLR2024", "NeurIPS2024")


def load_reviews(split, raw_dir=RAW_DIR):
    """All reviews of one split ("calibration" or "test"), each human review
    once."""
    split_dir = Path(raw_dir) / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"{split_dir} not found, run data/download_data.py first")

    reviews = []
    seen_human = set()  # human reviews are repeated in every model folder
    for model in MODELS:
        for path in sorted((split_dir / model).glob("*.csv")):
            conference = path.name.split(".")[0]  # e.g. "ICLR2021"
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                columns = [col for col in reader.fieldnames
                           if col.strip().lower() in TEXT_COLUMNS]
                for row in reader:
                    paper = f"{conference}/{row['PaperId']}"
                    is_human = row["label"] == "0"
                    if is_human:
                        key = (paper, row["review-id"])
                        if key in seen_human:
                            continue
                        seen_human.add(key)
                    parts = [(row[col] or "").strip() for col in columns]
                    text = " ".join(part for part in parts if part)
                    reviews.append({
                        "source": "human" if is_human else model,
                        "paper": paper,
                        "conference": conference,
                        "text": text,
                    })
    return reviews


def split_papers(reviews, shares, seed=SEED):
    """Divide the papers at random over named parts, as {paper: part}.

    shares is for example {"threshold": 0.5, "check": 0.5}.
    """
    papers = sorted({review["paper"] for review in reviews})
    random.Random(seed).shuffle(papers)

    part_of = {}
    start = 0
    names = list(shares)
    for i, name in enumerate(names):
        if i == len(names) - 1:
            end = len(papers)
        else:
            end = start + round(shares[name] * len(papers))
        for paper in papers[start:end]:
            part_of[paper] = name
        start = end
    return part_of
