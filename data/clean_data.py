"""Clean the raw peer-review CSVs into one small, sampled file we can commit.

"""
import csv
import random
from pathlib import Path

RAW_DIR = Path(__file__).parent / "raw" / "intel_peer_review"
OUT_FILE = Path(__file__).parent / "processed" / "peer_reviews_sample.csv"
ALWAYS_METADATA = {"", "unnamed: 0", "label", "review-id", "paperid"}  # same on every file, per README
MIN_TEXT_LENGTH = 15  # shorter average values (ids, codes, short categories) are not review text
MIN_WORD_COUNT = 4  # an id like "human-NeurIPS2018-394-..." is one long token, not a sentence
SEED = 202627
SAMPLE_PER_SOURCE = 2000  # project_discription.md's own plan: "score 2,000 reviews per LLM"


def is_number(value):
    try:
        float(value)
        return True
    except ValueError:
        return False


def detect_text_columns(fieldnames, rows):
    """A column counts as text if its values aren't mostly numbers and average long enough."""
    text_columns = []
    for col in fieldnames:
        if col.strip().lower() in ALWAYS_METADATA:
            continue
        values = [row[col].strip() for row in rows if row.get(col, "").strip()]
        if not values or sum(is_number(v) for v in values) / len(values) > 0.5:
            continue
        if sum(len(v) for v in values) / len(values) < MIN_TEXT_LENGTH:
            continue
        if sum(len(v.split()) for v in values) / len(values) < MIN_WORD_COUNT:
            continue
        text_columns.append(col)
    return text_columns


def read_csv_rows(path, model, split):
    conference_year = path.stem.split(".")[0]  # "ICLR2021" from "ICLR2021.calibration.claude-....csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    text_columns = detect_text_columns(rows[0].keys() if rows else [], rows)
    for row in rows:
        label = int(row["label"])
        text = " ".join(row[col].strip() for col in text_columns if row[col].strip())
        yield {
            "text": text,
            "label": label,
            "source": "human" if label == 0 else model,
            "split": split,
            "conference_year": conference_year,
        }


def load_all(raw_dir=RAW_DIR):
    rows = []
    for csv_path in sorted(raw_dir.glob("*/*/*.csv")):
        split, model = csv_path.parent.parent.name, csv_path.parent.name
        rows.extend(read_csv_rows(csv_path, model, split))
    return rows


def stratified_sample(rows, per_source, seed):
    """Same number of rows per source (human, claude, gemini, gpt4o), chosen at random."""
    rng = random.Random(seed)
    by_source = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)
    return [row for source_rows in by_source.values()
            for row in rng.sample(source_rows, min(per_source, len(source_rows)))]


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "source", "split", "conference_year"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows = load_all()
    print(f"loaded {len(rows)} rows from {RAW_DIR}")

    sampled = stratified_sample(rows, SAMPLE_PER_SOURCE, SEED)
    write_csv(sampled, OUT_FILE)
    print(f"wrote {len(sampled)} rows ({SAMPLE_PER_SOURCE} per source, seed {SEED}) to {OUT_FILE}")
