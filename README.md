# Dutch Text Simplification to B1 Level

A RAG-based (Retrieval-Augmented Generation) tool that rewrites Dutch texts to CEFR B1 reading level.

## Overview

This project simplifies complex Dutch texts to make them accessible at a B1 reading level, using a combination of:

- **RAG pipeline** — Retrieves relevant writing guidelines from a vector database to inform the rewriting process.
- **LLM integration** — Uses [DSPy](https://github.com/stanfordnlp/dspy) with a local [Ollama](https://ollama.com/) model (`granite3.3:2b` by default) for text generation.
- **LiNT-II readability scoring** — Evaluates text complexity using the [LiNT-II](https://pypi.org/project/lint-ii/) metric to verify simplification quality.
- **Word alternative suggestions** — Loads CSV wordlists mapping difficult words to simpler alternatives, which are injected into the prompt for better simplification.

## Project Structure

```
project/
├── model/
│   ├── main.py               # Main RAG pipeline and text simplification CLI
│   ├── evaluate.py            # Evaluation script for readability scoring
│   └── markdown_loader.py     # Markdown document loader and splitter for RAG
└── LiNT/
    ├── LiNT_score_bepalen.ipynb  # Notebook analyzing LiNT-II scores vs CEFR levels
    ├── cefr_lint.csv              # Dataset of texts with CEFR levels and LiNT-II scores
    └── elg-cefr-nl.json           # Source dataset from HuggingFace (elg_cefr_nl)
```

## How It Works

1. **Knowledge base** — Markdown writing guidelines are loaded, split by headers, and embedded into a [LanceDB](https://lancedb.com/) vector database using [RoBBERT Dutch sentence transformers](https://huggingface.co/NetherlandsForensicInstitute/robbert-2022-dutch-sentence-transformers).
2. **Retrieval** — For each input sentence, the most relevant guideline sections are retrieved via semantic search.
3. **Word alternatives** — The input is scanned for words that have simpler alternatives (from CSV wordlists).
4. **Generation** — The retrieved context, word alternatives, and the original text are combined into a prompt instructing the LLM to rewrite at B1 level.
5. **Evaluation** — The `evaluate.py` script compares original and simplified LiNT-II scores to measure improvement.

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) running locally (default: `http://localhost:11434`)
- A pulled Ollama model (default: `granite3.3:2b`)
- spaCy Dutch model: `python -m spacy download nl_core_news_sm`

## Installation

```bash
# Create and activate a conda environment (recommended)
conda create -n lint_ii_env python=3.11
conda activate lint_ii_env

# Install dependencies
pip install dspy lancedb pandas langchain-text-splitters lint_ii spacy seaborn
python -m spacy download nl_core_news_sm
```

## Usage

### Simplify text

The scripts resolve all internal paths (vector database, markdown guidelines, wordlists) relative to
their own location, so they can be run from **any working directory**.

```bash
# Single prompt
python project/model/main.py --prompt "Uw tekst hier"

# From a file (one sentence per line)
python project/model/main.py --input-file prompts.txt --output results.parquet

# Custom model / settings
python project/model/main.py --prompt "Uw tekst hier" --model ollama_chat/granite3.3:2b --temperature 0.3
```

**Arguments:**

| Argument        | Default                        | Description                          |
|-----------------|--------------------------------|--------------------------------------|
| `--prompt`      | —                              | Direct text to simplify              |
| `--input-file`  | —                              | `.txt` file with one prompt per line |
| `--output`      | `results.parquet`              | Output parquet file path             |
| `--model`       | `ollama_chat/granite3.3:2b`    | Ollama model identifier              |
| `--api-base`    | `http://localhost:11434`       | Ollama API base URL                  |
| `--temperature` | `None`                         | Sampling temperature                 |

### Evaluate results

```bash
# Evaluate a results parquet file
python project/model/evaluate.py --input results.parquet

# Save evaluation to file
python project/model/evaluate.py --input results.parquet --output evaluation.txt
```

The evaluation script calculates LiNT-II scores for both original and simplified texts, reports per-sentence improvements, and prints summary statistics.

## LiNT-II & CEFR Analysis

The `LiNT/LiNT_score_bepalen.ipynb` notebook explores the relationship between CEFR reading levels and LiNT-II readability scores using the [elg_cefr_nl](https://huggingface.co/datasets/UniversalCEFR/elg_cefr_nl) dataset. Key findings:

- LiNT-II scores increase with CEFR level (≈18.6 for A1 → ≈65.2 for C2).
- A text is considered **B1** when its LiNT-II score falls roughly between **36.2 and 50.1** (IQR range).
- Scores below 36.2 suggest A2+; scores above 50.1 suggest B2 or higher.

## License

This project was created as part of a school team project in collaboration with a Dutch Municipality (2026).
