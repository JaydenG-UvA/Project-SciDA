# Data

## Raw data (not in Git)

`data/raw/` is ignored by Git because the files are too large (about 665 MB). Download them with

    python data/download_data.py

or get the folder from a teammate. Either way this path should exist afterwards:

    data/raw/intel_peer_review/calibration/claude/ICLR2021.calibration.claude-sonnet-3.5v2.csv

### AI Peer Review Detection Benchmark (Intel Labs)

- Source: https://huggingface.co/datasets/IntelLabs/AI-Peer-Review-Detection-Benchmark
- Paper: Yu et al. (2025), "Is Your Paper Being Reviewed by an LLM? Benchmarking AI Text Detection in Peer Review", https://arxiv.org/abs/2502.19614
- Licence: research use only, see `data/raw/intel_peer_review/LICENSE.md`. Do not push the raw files to a public repository.

We use the `calibration` and `test` splits for three of the five models:

| Folder   | Model             |
| -------- | ----------------- |
| `claude` | Claude Sonnet 3.5 |
| `gemini` | Gemini 1.5 Pro    |
| `gpt4o`  | GPT-4o            |

Layout: `<split>/<model>/<conference><year>.<split>.<model>.csv`

Each CSV holds human and AI reviews of the same papers:

- `label`: 0 = human-written review, 1 = AI-generated review
- `review-id`: links an AI review to the human review it is paired with
- `PaperId`: the reviewed paper
- The text columns differ per conference and year (one `review` column in the older years; `summary`, `strengths`, `weaknesses`, ... in the newer ones). See the table in `data/raw/intel_peer_review/README.md`.

| Split       | Conferences                       | Reviews per model (human + AI) |
| ----------- | --------------------------------- | ------------------------------ |
| calibration | ICLR and NeurIPS 2021-2022        | about 7,600 + 7,600            |
| test        | ICLR 2017-2024, NeurIPS 2016-2024 | about 28,700 + 28,700          |

## Processed data

`data/processed/` is for small files that our own code derives from the raw data (for example a fixed random subsample). These can be committed.
