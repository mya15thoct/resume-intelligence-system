# Resume Intelligence System

Extracts structured data from resumes (text PDF, scanned PDF, JPG/PNG) and answers questions about
the candidates, citing the resume, the page and a quote.

```
Q  Who has the higher CGPA, Hakim Izzati Zulkifli or Rachel Low?
A  Hakim Izzati Zulkifli has the higher CGPA with 3.57, compared to Rachel Low who has 3.27.
   [new_06, page 1] [new_07, page 1]

Q  Số điện thoại của Phan Tường Vy là gì?
A  Thông tin số điện thoại của Phan Tường Vy không thể tìm thấy trong hồ sơ.   (answerable: false)
```

Four things this project puts first:

- **No quote, no answer.** Every quote is searched for in the page text. If none is found, the system says
  that it does not know.
- **Code does what code does better.** Exact word search over all resumes, years of experience and GPA rankings
  are computed, not guessed. In the experiments, the word search alone raised correct answers from 0.75 to
  0.85-0.90 at no extra cost.
- **The scorer is tested too.** `eval` runs 41 wrong answers that look right and 23 correct ones in unusual
  wording through the scoring rules. The first version of the rules let 27 of the 41 pass.
- **Resumes it had never seen.** `labels/unseen` was added after the system was finished: all 268 labelled values
  and all 12 questions are correct.

What does not work yet is listed in [REPORT.md](REPORT.md), sections 5 and 6.

## Setup

Python 3.11 or newer (developed on 3.12). No other software is needed.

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
- **eval** extracts and indexes `data/resumes`, answers the questions in `labels/` and in each of its
  subfolders, and computes every metric. `labels/unseen` has its own resumes, which are used for that
  set. The index used by `ask` is not changed. Add `--experiments` to repeat every experiment of the
  report as well.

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
There is also a limit of 500 requests per day for this model (as of December 2026). One resume and one
question take one request each, occasionally two for a question.

Model responses are stored in `.cache/`, so repeating a command costs nothing. Delete that folder to
start from zero. New responses can differ slightly from earlier ones.

## Settings

Optional, in `.env` or as environment variables.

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

## Reproducing the report

```
python run.py eval --labels labels/ --output metrics.json                  # final system, about 110 requests
python run.py eval --labels labels/ --output metrics.json --experiments    # and all experiments, about 550
```

The second command produces the numbers in the report, with one file per run in `experiments/`. The one
exception is `experiments/fresh_run.json`: the first command, run once more in a fresh clone without a cache.
The second command needs more requests than one free day allows when started from zero. If the limit is reached, run the
same command again the next day: finished answers are kept and the missing parts are filled in.

The settings of each experiment are in `EXPERIMENTS` in `resume_intel/evaluate.py`.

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
| `labels/` | Labels for 13 resumes and 25 questions, plus more questions in `heldout/` (12) and `hard/` (9) |
| `labels/unseen/` | 8 resumes that were never used for development, with labels and 12 questions |
| `labels/**/scorer_checks.jsonl` | Wrong and correct answers that test the scoring rules |
| `experiments/` | Metrics of every experiment run |
