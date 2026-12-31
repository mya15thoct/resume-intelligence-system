# Resume Intelligence System

Extracts structured data from resumes (text PDF, scanned PDF, JPG/PNG) and answers questions about
the candidates, citing the resume, the page and a quote.

## Setup

Python 3.10 or newer (developed on 3.12). No other software is needed.

```
pip install -r requirements.txt
```

Then copy `.env.example` to `.env` and set `GEMINI_API_KEY`. A free key takes a minute to create at
https://aistudio.google.com/apikey. No billing account is needed.

## Run

```
python run.py extract --input data/resumes --output output/extracted
python run.py index   --input output/extracted
python run.py ask     --questions questions.jsonl --output answers.jsonl
python run.py eval    --labels labels/ --output metrics.json
```

- **extract** writes one JSON file per resume, valid against `resume.schema.json`. If a file cannot
  be read, the others still run. The failed one gets a valid but nearly empty JSON and is listed at
  the end of the output.
- **index** accepts either the folder written by `extract` or the folder with the original files.
- **ask** reads one JSON object per line with `id` and `question`. Other keys are ignored.
- **eval** extracts and indexes `data/resumes`, answers `labels/qa_gold.jsonl` and computes every
  metric in the report. It does not change the index used by `ask`.

`resume_id` is the file name without its extension: `cv_04.jpg` becomes `cv_04`. If two files differ
only by extension, the extension is added (`cv_04_jpg`, `cv_04_pdf`).

To use your own target role, replace `job_description.md`.

## Models and cost

| Purpose | Model |
|---|---|
| Extraction and answers | `gemini-3.5-flash-lite` |
| Embeddings | `gemini-embedding-001` |

Everything was run on the free tier, so the actual cost was USD 0. `metrics.json` contains the token
counts and what the generation calls would cost at the paid price (USD 0.30 input and 2.50 output
per 1M tokens): about USD 0.10 for 35 resumes.

The free tier has limits per minute. When one is reached, the program waits and tries again, so a
run can pause for up to a minute. If this happens often, lower `MAX_WORKERS` in `.env`.

Model responses are stored in `.cache/`, so repeating a command costs nothing. Delete that folder to
start from zero. New responses can differ slightly from earlier ones.

## Settings

Optional, in `.env` or as environment variables. The experiments in the report use them.

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model for extraction and answers |
| `RETRIEVAL` | `hybrid` | `hybrid`, `bm25` or `dense` |
| `TOP_K` | `8` | Pages given to the model per question |
| `ASK_THINKING` | `medium` | `minimal`, `low`, `medium`, `high`, or `default` for the model's own default |
| `ASK_FEATURES` | `keywords,jobfit,allwords,repair,ranking` | Extra steps when answering (explained in `config.py`), or `none` |
| `EXTRACT_PROMPT` | `v2` | `v1` is the first extraction prompt, for comparison |
| `ASK_RUN` | empty | Any label. A new one repeats the answers without the cache |
| `MAX_WORKERS` | `4` | Parallel requests |

## Reproducing the experiments

Set the variables, then run `eval`. Add `ASK_RUN=2` for the second run. Results are in `experiments/`.

| Configuration in REPORT.md | Variables |
|---|---|
| Baseline | `EXTRACT_PROMPT=v1 ASK_THINKING=default ASK_FEATURES=none` |
| 1. Medium thinking | `EXTRACT_PROMPT=v1 ASK_THINKING=medium ASK_FEATURES=none` |
| 2. All pages | `EXTRACT_PROMPT=v1 ASK_THINKING=default ASK_FEATURES=none TOP_K=1000` |
| 3. Keyword lines | `EXTRACT_PROMPT=v1 ASK_THINKING=default ASK_FEATURES=keywords` |
| 4. Role questions | `EXTRACT_PROMPT=v1 ASK_THINKING=default ASK_FEATURES=jobfit` |
| Round 1 | `EXTRACT_PROMPT=v1 ASK_FEATURES=keywords,jobfit` |
| Round 2, final | none (these are the defaults) |

For the held-out and the harder questions, use `--labels labels/heldout` or `--labels labels/hard`.

## Project layout

| Path | Content |
|---|---|
| `run.py` | Command line |
| `resume_intel/documents.py` | PDF and image loading, scan detection |
| `resume_intel/extract.py` | Extraction prompt, normalization, schema validation |
| `resume_intel/index.py` | Chunks, BM25 and embedding search |
| `resume_intel/ask.py` | Answers and citation checking |
| `resume_intel/evaluate.py` | Metrics |
| `data/resumes/`, `data/sources.csv` | 35 synthetic resumes and where each one comes from |
| `labels/` | Labels for 12 resumes and 25 questions, plus `heldout/` (12) and `hard/` (9) |
| `experiments/` | Metrics of every experiment run |
