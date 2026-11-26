# How much text do you need to catch a machine?

Team 7 project for Scientific Data Analysis (UvA).

Giovanny Marchena, Jayden Gunhan, Devin Sjoers, Kevin Bergsma

## What this project is about

LLMs have gotten very proficient at writing text, and detectors that can tell machine and human written texts apart are increasingly in demand. A detector that wrongly flags human written text as machine text does real harm, so the first requirement is that this rarely happens. We therefore build a detector that is allowed to falsely accuse a human in at most 5% of cases, and then we measure how much machine written text it still catches.

We do this on peer reviews of the same research papers, written by humans and by three LLMs (GPT-4o, Claude Sonnet 3.5, Gemini 1.5 Pro). We study how the detection rate depends on the length of the text, and we compare the LLMs with Markov text generators of increasing order that we build ourselves.

## Research questions

1. With false accusations limited to 5%, how often does a word n-gram detector catch machine written peer reviews, and how does that depend on text length?
2. How does the detection rate against our Markov generators change with their order n, and where do the LLMs sit on that scale?
3. Are the three LLMs equally hard to detect?

## Data

AI Peer Review Detection Benchmark (Intel Labs): human and LLM-written reviews of the same ICLR and NeurIPS papers. The raw data is about 700 MB and is not in Git. Download it with

    python data/download_data.py

See `data/README.md` for the source, the licence and what the columns mean.

## Structure

| Path            | Contents                                                       |
| --------------- | -------------------------------------------------------------- |
| `data/`         | Datasets and the download script. See `data/README.md`.        |
| `src/`          | Python modules: the code the analysis is built from.           |
| `notebooks/`    | Notebooks for exploration and for producing the final results. |
| `figures/`      | Figures used in the presentation.                              |
| `results/`      | Tables and numbers produced by the code.                       |
| `presentation/` | Slides.                                                        |

## Setup
    python -m venv .venv
    .venv\Scripts\activate          (Windows)
    source .venv/bin/activate       (Linux / macOS)
    pip install -r requirements.txt
    python data/download_data.py