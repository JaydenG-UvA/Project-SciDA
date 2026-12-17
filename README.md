# How much text do you need to catch a machine?

Team 7 project for Scientific Data Analysis (UvA).

Giovanny Marchena, Jayden Gunhan, Devin Sjoers, Kevin Bergsma

## What this project is about

LLMs have gotten very proficient at writing text, and detectors that can tell machine and human written texts apart are increasingly in demand. A detector that wrongly flags human written texts as machine text does real harm, so the first requirement is that this rarely happens. We will therefore fix the share of human texts that our detector is allowed to wrongly flag at 5%, and then measure what share of machine texts it catches.

We will keep our detector simple; from human written reviews we count how often each word follows another (a word bigram model). A new text gets a score on how likely its word sequence is under that model, averaged per word. A text is flagged when its score is more unusual than 95% of human reviews we held back. We will build the detector using human text only, so it won’t use any machine written text for training.

We do this on peer reviews of the same research papers, written by humans and three LLMs (GPT-4o, Sonnet 3.5, Gemini 1.5 Pro). We study how the detection rate depends on the length of the text, and we compare the LLMs with markov text generators of increasing order that we will build ourselves in this project. This will allow us to place LLMs and markov generators on one scale.

We do not aim to create a universal AI detector. Our conclusions are limited to machine-learning peer reviews and three models from 2024.

The text lengths we will initially test for are 50, 100, 200, 400.

Our primary dataset contains 36,000 LLM-written reviews, paired with their own human written review of the same paper. These are then also split into calibration sets and a test set, about 7,600 and 28,700 pairs respectively.


## Research questions and hypotheses

1. With false accusations fixed at 5%, what share of the LLM-Written peer reviews does the detector flag, and how does that share change with differing text lengths?
   - H0: the detector flags 5% of LLM reviews, the same as for human reviews at every length.
   - H1: it flags more than 5% of LLM reviews, with that share increasing for longer texts.
2. How does the detection rate against our Markov generators change with their order n, and where do the LLMs sit on that scale?
   - H0: the detection rate is the same for every order n.
   - H1: the detection rate falls as n rises.
3. Are the three LLMs equally hard to detect?
   - H0: the detection rate is the same for all three models.
   - H1: at least one of the models differs.
4. (Extra) Do reviews cluster by who wrote them (human, GPT-4o, Claude, Gemini)?
   - H0: a review written by one author type writes similar to that of a different one
   - H1: reviews by the same author type are more similar to each other.

## How the detector is evaluated

The reviews are used in three separate groups, and no paper is in more than one of them:

1. **Model**: the human reviews of the calibration split. The bigram model is built from these.
2. **Threshold**: the human reviews of half of the papers in the test split. Per text length, the threshold is the score that 5% of these reviews fall below.
3. **Check**: the human and LLM reviews of the other half of the papers. The detection rates are measured on these, and the human reviews here check that the false alarm rate is really 5%.

Every review is scored on its first words and on a stretch of the same length from a random place in the review. The start of a review is a special part of it, so the random stretch shows the effect of length on its own.

Intervals come from a bootstrap that resamples papers, because reviews of the same paper are not independent.

Conferences that were reviewed after ChatGPT came out (NeurIPS 2023, ICLR 2024, NeurIPS 2024) are kept out of all three groups, because a human review from those could have been written with an LLM. We look at them separately.

## The parts of the project

**Bigram detector (questions 1 and 3).** `src/bigram_score.py` builds the bigram model and gives a text its score. `src/reviews.py` loads the reviews and divides them by paper, and `src/evaluation.py` sets the threshold and measures detection rates with bootstrap intervals. `notebooks/bigram_score.ipynb` shows how the score behaves and which choices were made for the detector. `notebooks/detection_results.ipynb` holds the detection rates per text length and per LLM, and the look at human reviews per conference.

**Markov generators (question 2).** `src/markov/markov.py` generates text with word-level Markov generators of order 1 to 4, trained on human reviews. `src/markov/markov_detection.py` scores that text with the same bigram detector and threshold, and reports the detection rate per order with a bootstrap interval and a permutation test. In the default setup (`--setup heldout`) the generators are trained on human reviews that neither the model nor the threshold has seen. The first design (`--setup same-text`), where generator and detector read the same reviews, is kept for comparison. `src/markov/sample_size.py` works out how many generated texts the test needs. `src/markov/length_sweep.py` belongs to the first design and is no longer part of the results. `notebooks/markov_detection.ipynb` walks through the first design.

**N-gram counting score.** `src/ngram_counting/ngram_count.py` is a second score that was built separately. It counts which word follows which in the calibration files of each LLM, turns the counts into probabilities, and scores a text by the average probability of each next word. The count tables are saved in `src/ngram_counting/ngram_dictionaries/`. The score is tried on 500 human and 500 AI texts from the Academic-Text-arxiv-gpt-gemini dataset, and the plots are in `src/ngram_counting/results/`.

**Comparing the two scores.** `src/comparison/compare_scorers.py` runs the bigram score and the n-gram counting score on the same reviews and on Markov text, and plots them side by side.

The extra question 4 is not part of this repository.

## Data

AI Peer Review Detection Benchmark (Intel Labs): human and LLM-written reviews of the same ICLR and NeurIPS papers, about 36,000 pairs per LLM, divided into a calibration split and a test split. The raw data is about 700 MB and is not in Git. Download it with

    python data/download_data.py

See `data/README.md` for the source, the licence and what the columns mean.

Other data in the repository:

- `data/processed/peer_reviews_sample.csv`: 2,000 reviews per source (human, GPT-4o, Claude, Gemini), sampled from the raw data by `data/clean_data.py`. Used by the first Markov design and by the comparison script.
- `data/Labeled_texts.csv`: a second set of texts labelled human or AI. It is not used for the research questions.
- Academic-Text-arxiv-gpt-gemini (`SES-Lab-OTH/Academic-Text-arxiv-gpt-gemini` on Hugging Face): academic texts labelled human or AI, used by the n-gram counting score. It is downloaded when that script runs.

## Structure

| Path                                | Contents                                                                             |
| ----------------------------------- | ------------------------------------------------------------------------------------ |
| `data/`                             | Datasets, the download script and the cleaning script. See `data/README.md`.         |
| `src/bigram_score.py`               | The bigram model and the score.                                                      |
| `src/reviews.py`                    | Loads the reviews from the raw data and divides them by paper.                       |
| `src/evaluation.py`                 | Threshold, detection rates and bootstrap intervals.                                  |
| `src/text_lengths.py`               | Splits text into words and cuts reviews to a fixed number of words.                  |
| `src/markov/`                       | Markov text generator and the detection of its text. See `src/markov/README.md`.     |
| `src/markov/results/`               | Logs of the Markov runs.                                                             |
| `src/ngram_counting/`               | The n-gram counting score, its saved count tables and its plots.                     |
| `src/comparison/`                   | Runs the two scores side by side on the same texts.                                  |
| `src/pdf_to_txt.py`                 | Extracts the text of a PDF into a text file.                                         |
| `src/test_*.py`                     | Checks for the modules in `src/`. The Markov checks are in `src/markov/test_markov.py`. |
| `notebooks/bigram_score.ipynb`      | How the score behaves, and the choices made for the detector.                        |
| `notebooks/detection_results.ipynb` | Detection rates per length and per LLM (questions 1 and 3).                          |
| `notebooks/markov_detection.ipynb`  | Detection of Markov text, first design (question 2).                                 |
| `notebooks/detection.ipynb`         | First notes for the n-gram counting score.                                           |
| `figures/`                          | Figures used in the presentation.                                                    |
| `presentation/`                     | Slides.                                                                              |

## Setup

    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Linux / macOS)
    pip install -r requirements.txt
    python data/download_data.py

## Running

The checks run directly, without pytest:

    python src/test_bigram_score.py
    python src/test_reviews.py
    python src/test_evaluation.py
    python src/test_text_lengths.py
    python src/markov/test_markov.py

The notebooks are run from the `notebooks/` folder and need the raw data. `detection_results.ipynb` takes about a minute.

Both RQ2 figures come from one script: `--setup heldout` is the result, `--setup same-text` reproduces the earlier run where the generator trained on the same reviews the detector did.

    python src/markov/markov_detection.py --setup heldout --seed 202627
    python src/markov/markov_detection.py --setup same-text --seed 202627

The comparison of the two scores:

    python src/comparison/compare_scorers.py

The n-gram counting script uses paths relative to its own folder, so run it from there:

    cd src/ngram_counting
    python ngram_count.py
