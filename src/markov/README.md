# markov.py

Word-level Markov text generator. Trains on a text, then generates new text one word at a
time, each new word picked based on the last n words (n is the "order").

This covers the generation half of RQ2 (how detection rate changes with order n). It does
not score anything: that part needs the bigram detector from RQ1, not built yet.

## Running it

```
python3 markov.py                          # bundled Shakespeare + corporate email samples, n=1..4
python3 markov.py --mashup                  # also mix the two samples together, just for fun
python3 markov.py --orders 2,5 --length 40  # pick your own orders and passage length
python3 markov.py path/to/real_text.txt     # train on any text file instead of the samples
python3 markov.py --real-data                # train on the cleaned human peer reviews (needs
                                              # data/clean_data.py run first, see data/README.md)
python3 markov.py --compare-to path/to/real_text.txt          # score each generated passage
                                                                # against a text, by cosine
                                                                # similarity (one score per order)
python3 markov.py --compare-to path/to/real_text.txt --compare-n 2  # compare on bigrams
                                                                       # instead of single words
```

Defaults (`n=1,2,3,4`, length 25, seed 202627) are set once at the top of the file:

```python
DEFAULT_ORDERS = (1, 2, 3, 4)
DEFAULT_LENGTH = 25
DEFAULT_TOP_NGRAMS = 3
DEFAULT_SEED = 202627
```

Change a number there and every default (code call or `python3 markov.py` with no flags)
picks it up. A flag on the command line always overrides it for that one run.

## What each function does

- `tokenize(text)` — lowercase the text and split it into words.
- `ngram_conditional_frequencies(tokens, n)` — count, for every n-word state, which word
  came right after it, and how many times. This is the Markov model itself.
- `generate(counts, n, length, rng)` — walk the model: start somewhere, repeatedly pick
  the next word (more common continuations get picked more often), stop at `length` words.
  If a state was never followed by anything, restart from a random known state.
- `generate_by_order(text, orders, length, rng)` — run the above for several n values on
  the same text, so you can compare order 1 against order 4 directly. This is the RQ2 piece.
- `ngram_frequencies` / `top_ngrams` — plain n-gram counts and their percentage share,
  shown next to each generated passage so you can see what the model actually learned.
- `cosine_similarity(text_a, text_b, n)` — bag-of-n-grams cosine similarity between two
  texts, 0 (nothing shared) to 1 (same n-gram proportions). `n=1` compares word choice only;
  `n=2` and up also compares word order, so it drops faster as the Markov order rambles.
- `similarity_by_order(generated_by_order, comparison_text, n)` — runs `cosine_similarity`
  for every passage in a `generate_by_order` result against the same comparison text, so
  similarity can be plotted against Markov order n. Used by `--compare-to` below.
- `mashup(text_a, text_b, n, length, rng)` — trains one model on two texts pooled together.
  Not part of the project, just a test: a word common to both texts becomes a point where
  the generated text can hop from one text's style into the other's.

## Why order n changes the output

Low n (1 or 2): the model only remembers the last word or two, so it wanders and mostly
produces word salad. High n (4+): it remembers enough of the sentence that it starts just
replaying long chunks of the original text verbatim, especially on a short training text.
That's expected, not a bug, same pattern the Week 4 lecture shows training a character-level
version on one Alice in Wonderland chapter.

## Samples folder

`samples/shakespeare.txt` and `samples/corporate_email.txt` are small placeholder texts for
testing the code, not the real project data. Run with `--real-data` to train on the actual
cleaned human peer reviews instead (see `data/` and `docs/project_discription.md` in the
project root).
