"""Word-level Markov text generator. Same idea as Assignment 4's
ngram_conditional_frequencies / plagiarize_text, just on words instead of characters.

Main thing this is for: RQ2, generating text at Markov order n = 1 to 4.
mashup() is just me messing around with mixing two texts, not part of the project itself.

cosine_similarity() scores a generated passage against a comparison text (bag-of-words
cosine similarity on word frequency vectors), so RQ2 has a number to plot against order n,
not just text to eyeball.
"""
import argparse
import csv
import math
import random
import re
from pathlib import Path

SAMPLES_DIR = Path(__file__).parent / "samples"
HUMAN_REVIEWS_FILE = Path(__file__).parent / ".." / ".." / "data" / "processed" / "peer_reviews_sample.csv"

# Change these to change the defaults everywhere, no need to touch anything below.
DEFAULT_ORDERS = (1, 2, 3, 4)
DEFAULT_LENGTH = 25
DEFAULT_TOP_NGRAMS = 3
DEFAULT_SEED = 202627


def load_text(filename):
    return (SAMPLES_DIR / filename).read_text()


def load_human_reviews(path=HUMAN_REVIEWS_FILE):
    """Pool every human-written review from the cleaned dataset into one training text.
    Needs data/clean_data.py to have been run first (see data/README.md)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        human_texts = [row["text"] for row in rows if row["source"] == "human"]
    if not human_texts:
        raise ValueError(f"no human reviews found in {path}, run data/clean_data.py first")
    return " ".join(human_texts)


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def ngram_frequencies(tokens, n):
    """Plain counts: how many times each n-gram shows up, no "what comes next" info."""
    counts = {}
    for i in range(len(tokens) - n + 1):
        gram = " ".join(tokens[i:i + n])
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def top_ngrams(tokens, n, top=5):
    """The most common n-grams, with their share of all n-grams as a percentage."""
    counts = ngram_frequencies(tokens, n)
    total = sum(counts.values())
    ranked = sorted(counts.items(), key=lambda pair: pair[1], reverse=True)[:top]
    return [(gram, count, 100 * count / total) for gram, count in ranked]


def ngram_conditional_frequencies(tokens, n):
    """counts[state][next_word] = how many times next_word came right after the n-word state."""
    counts = {}
    for i in range(len(tokens) - n):
        state = tuple(tokens[i:i + n])
        next_word = tokens[i + n]
        row = counts.setdefault(state, {})
        row[next_word] = row.get(next_word, 0) + 1
    return counts


def generate(counts, n, length, rng=random):
    """Pick the next word, more likely ones picked more often, same idea as 3.1/3.3.
    If the current state was never followed by anything (a dead end), just restart somewhere else."""
    state = rng.choice(list(counts))
    words = list(state)
    while len(words) < length:
        row = counts.get(state)
        if not row:
            state = rng.choice(list(counts))
            words.extend(state)
            continue
        next_word = rng.choices(list(row), weights=list(row.values()))[0]
        words.append(next_word)
        state = (*state[1:], next_word)
    return " ".join(words[:length])


def mashup(text_a, text_b, n=2, length=60, rng=random):
    """Just testing: train one model on both texts together, so a word that shows
    up in both can act as a switch point and the generated text hops between the two styles."""
    tokens = tokenize(text_a) + tokenize(text_b)
    counts = ngram_conditional_frequencies(tokens, n)
    return generate(counts, n, length, rng)


def generate_by_order(text, orders=DEFAULT_ORDERS, length=60, rng=random):
    """This is the actual RQ2 thing: generate one passage per order n, same training text each time."""
    tokens = tokenize(text)
    return {n: generate(ngram_conditional_frequencies(tokens, n), n, length, rng) for n in orders}


def cosine_similarity(text_a, text_b, n=1):
    """Bag-of-n-grams cosine similarity between two texts, 0 (nothing shared) to 1 (same
    n-gram proportions). n=1 compares word choice; n=2+ also compares word order."""
    counts_a = ngram_frequencies(tokenize(text_a), n)
    counts_b = ngram_frequencies(tokenize(text_b), n)
    shared_grams = counts_a.keys() & counts_b.keys()

    dot = sum(counts_a[gram] * counts_b[gram] for gram in shared_grams)
    norm_a = math.sqrt(sum(count ** 2 for count in counts_a.values()))
    norm_b = math.sqrt(sum(count ** 2 for count in counts_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def similarity_by_order(generated_by_order, comparison_text, n=1):
    """Cosine similarity of each generated passage (one per Markov order) against the
    same comparison text, so similarity can be plotted against order n for RQ2."""
    return {order: cosine_similarity(passage, comparison_text, n=n)
            for order, passage in generated_by_order.items()}


def parse_args():
    parser = argparse.ArgumentParser(description="Word-level Markov generator, orders n=1..4 by default.")
    parser.add_argument("text_file", nargs="?", default=None,
                         help="training text file (default: bundled shakespeare + corporate samples)")
    parser.add_argument("--orders", default=",".join(map(str, DEFAULT_ORDERS)), help="e.g. 2,4,6")
    parser.add_argument("--length", type=int, default=DEFAULT_LENGTH, help="words per generated passage")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP_NGRAMS, help="top n-grams to show per order")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--mashup", action="store_true",
                         help="also mix the two bundled samples (ignored if a text_file is given)")
    parser.add_argument("--real-data", action="store_true",
                         help="train on the cleaned human peer reviews instead of the bundled samples "
                              "(ignored if a text_file is given; needs data/clean_data.py run first)")
    parser.add_argument("--compare-to", default=None,
                         help="text file to score each generated passage against "
                              "(prints cosine similarity per order)")
    parser.add_argument("--compare-n", type=int, default=1,
                         help="n-gram size used for the cosine similarity (default: 1, word choice only)")
    return parser.parse_args()


def print_block(n, top, passage):
    print(f"--- order n={n} ---")
    print(f"most common n-grams: {top}")
    print(f"generated text:")
    print(f"  {passage}")
    print()


if __name__ == "__main__":
    args = parse_args()
    orders = tuple(int(n) for n in args.orders.split(","))
    rng = random.Random(args.seed)

    if args.text_file:
        text = Path(args.text_file).read_text()
    elif args.real_data:
        text = load_human_reviews()
    else:
        text = load_text("shakespeare.txt") + " " + load_text("corporate_email.txt")

    tokens = tokenize(text)
    by_order = generate_by_order(text, orders=orders, length=args.length, rng=rng)

    comparison_text = Path(args.compare_to).read_text() if args.compare_to else None
    similarities = (similarity_by_order(by_order, comparison_text, n=args.compare_n)
                     if comparison_text else {})

    for n, passage in by_order.items():
        top = ", ".join(f'"{gram}" ({pct:.0f}%)' for gram, _, pct in top_ngrams(tokens, n, top=args.top))
        print_block(n, top, passage)
        if comparison_text:
            print(f"  cosine similarity to {args.compare_to} (n={args.compare_n}): {similarities[n]:.3f}")
            print()

    if args.mashup and not args.text_file:
        mashed = mashup(load_text("shakespeare.txt"), load_text("corporate_email.txt"),
                         n=2, length=args.length, rng=rng)
        print("--- mashup (just a fun test, not part of the project) ---")
        print(f"  {mashed}")
