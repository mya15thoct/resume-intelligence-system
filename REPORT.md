# Resume Intelligence System: report

**Result.** On 12 labelled resumes, extraction first reached a field-level F1 of 0.993, and 1.000 after
two prompt fixes. The final system answers 18 to 19 of 20 answerable questions correctly (first
version: 14) and refuses all 5 unanswerable ones. On 12 held-out questions it gets all 12 right
(first version: 10). The weakest part was listing every candidate who meets a condition. Section 4
shows what fixed it and what did not.

## 1. Architecture

```
PDF / JPG / PNG -> page images + text layer -> Gemini -> normalize, validate -> JSON per resume
                                                 |-> transcript of scanned pages
page texts -> chunks -> BM25 + embeddings -> page ranking
question -> all profiles + top 8 pages + keyword lines + rankings -> Gemini -> quotes checked -> answer
```

| Choice | Why |
|---|---|
| Every page is sent as an image. Text PDFs also send their text layer | The image shows columns and designed layouts. The text layer gives exact spelling |
| A scan is detected per page (no usable text, or one picture covering the page) | A PDF can mix both, and a scan can contain poor OCR text |
| One call returns the fields and, for scans, the transcript | Half the calls. The transcript is what citations are checked against |
| Code normalizes dates, GPA and duplicates, then validates against the schema | The output is valid whatever the model returns |
| Hybrid search: BM25 and embeddings, merged by reciprocal rank | Keywords suit skills and names. Embeddings suit paraphrases and Vietnamese questions |
| A candidate named in the question is ranked first | Similar names, such as Adrian Vale Mercer and Adrian Vail Mercer, are kept apart |
| The model sees a short profile of every candidate, not only the top pages | "Who knows X?" depends on all resumes, not on the best 8 pages |
| Each quote must be found in the page text. Code corrects the page number, and an answer without a valid quote becomes a refusal | A citation cannot be invented |

Model: `gemini-3.5-flash-lite`, with `gemini-embedding-001` for search. It reads images directly and
has a free tier, so the system runs without a GPU or an OCR installation.

## 2. Data and labels

**Resumes.** 35 synthetic resumes, no real people: 23 from the EraMatch dataset and 7 from Smart
Resume DMS (both CC0 on Kaggle), and 5 generated with ChatGPT to add Vietnamese text, a missing phone
number, facts found only on page 2 and two nearly identical names. There are 17 text PDFs, 9 scanned
PDFs and 9 images; 14 single-column, 14 multi-column and 7 designed layouts. Three scanned PDFs and
six images are simulated scans or phone photos (skew, blur, noise, shadow), not real ones.
`data/sources.csv` lists the origin and processing of every file.

**Extraction labels.** 12 resumes, four per input type, 470 values. The ground truth that came with
the datasets was not used: compared with the resumes, it contained 47 values in 20 of 30 files that
are not printed anywhere (33 skills, 10 GPAs, 3 projects, 1 year). The labels therefore contain only
what is visible. Every value was compared with the PDF text (for simulated images, the
text of the original PDF) or, for scans, with a separate OCR run and a zoomed view. Main rules: skills come only from the skills section, spoken languages are not
skills, volunteering is not experience, and professional development courses count as certifications.

**Questions.** `labels/qa_gold.jsonl` has 25: 9 on one candidate, 6 on several, 4 comparisons, 1 on
the best fit for `job_description.md`, and 5 unanswerable. Five are in Vietnamese. Answers for "which
candidates" questions were found by text search over all resumes. `labels/heldout/` has 12 more
that were never used to change the system. `labels/hard/` has 9 harder ones (highest GPA, counts, two
conditions) that were used to find the errors fixed in round 2.

## 3. Evaluation

`python run.py eval --labels labels/ --output metrics.json` computes everything below. **No LLM judge
is used.** Every check is a rule in `resume_intel/evaluate.py`.

| Metric | How it is computed | Final |
|---|---|---|
| Extraction precision / recall / F1 | Each non-empty value is one unit. List items are paired by their most similar match. Case and spacing are ignored. A wrong value counts as both FP and FN | 1.000 / 1.000 / **1.000** (round 1: 0.992 / 0.994 / 0.993) |
| Recall@5, Recall@10 | Share of the labelled source pages among the first K pages | **0.85**, 0.97 |
| MRR | 1 / rank of the first source page | **0.93** |
| Answer correctness | All required facts are present. For "which candidates", the set of names must match exactly | **0.95 / 0.90** in two runs |
| Citation accuracy | Share of cited pages that are labelled source pages | **0.96 / 0.98** |
| Correct refusal rate | Unanswerable questions marked as not answerable | **1.00** (5/5) |

**Extraction in round 1,** before the fixes made for these same resumes: images 1.00, scanned PDFs
0.98, text PDFs 1.00, and 1.00 for every field except projects (0.76). This is the fairer estimate.
As a check, old and new output were compared on the 23 unlabelled resumes: 4 changed, all for the
better. Recall@5 is limited for questions with more than five source pages: it is
0.66 for "which candidates" questions and 1.00 for single-candidate questions and comparisons.

**Cost.** USD 0, on the free tier. At the paid price, extraction would cost USD 0.10 for 35 resumes
(about 0.09 for 30), and the 25 questions USD 0.17. Embeddings are not included in these figures.

## 4. Experiments

**Weakest part of the first version:** questions about several candidates, 2 of 6 correct, against 9
of 9 for a single candidate. Each experiment changes one thing against the same baseline. Every
configuration was run twice; both results are shown where they differ. The README lists the settings of each one.

| Configuration | Correct | Several candidates | Citation accuracy | Refusals | Seconds per call | USD per 25 questions |
|---|---|---|---|---|---|---|
| Baseline | 0.70 | 2/6 | 0.95 / 0.93 | 4/5 | 1.3 / 3.2 | 0.10 |
| 1. Medium thinking | 0.85 | 4/6 | 1.00 | 5/5 | 4.1 / 4.4 | 0.19 / 0.20 |
| 2. All pages instead of the top 8 | 0.75 / 0.65 | 1/6 | 0.85 / 0.90 | 4/5, 5/5 | 2.0 | 0.20 |
| 3. Keyword lines | 0.85 | 5/6 | 1.00 / 0.98 | 4/5 | 1.7 / 3.1 | 0.10 |
| 4. Role questions | 0.70 | 2/6 | 0.93 / 0.91 | 4/5 | 1.4 / 3.3 | 0.10 |
| **Round 1: 1 + 3 + 4** | **0.90** | **5/6** | 0.98 | 5/5 | 4.4 / 4.2 | 0.17 |
| **Round 2, final** | **0.95 / 0.90** | **6/6** | 0.96 / 0.98 | 5/5 | 4.1 / 3.9 | 0.18 / 0.17 |

1. **Medium thinking helped.** The baseline model names candidates without checking each profile.
   With thinking it does, and it also notices when a fact is missing. The price is about twice the
   cost.
2. **All pages did not help, and doubled the cost.** The profiles already list almost every
   skill, so missing text was not the main problem. More text made it easier to overlook someone.
3. **Keyword lines helped most for the price.** Code searches all resumes for the distinctive words
   of the question and gives the model the matching lines. Finding every "Docker" is a search task,
   which code does completely and at no cost.
4. **Role questions.** The job description is added to the search and the prompt says that such a
   question is answerable. The question is now answered instead of refused, but not with the labelled
   candidate (see error 5), so the score does not change.

**Round 2** fixed the errors that round 1 left open, together: the extraction prompt gained a location
field and stricter rules for project titles and skill levels; code sorts candidates by experience or
GPA when a question asks for it; two-condition questions also search the common word; and an answer
that quotes the computed experience is now cited with the job lines behind it. The hard questions
went from 7 to 8 of 9. On the main set, the last "which candidates" question is now right in both
runs, but the overall gain over round 1 (0.90) is within the variation between runs.

Both rounds were designed after seeing errors on the main questions, so their scores are optimistic.
The held-out questions are the fairer check: 9 of 9 answerable and 3 of 3 unanswerable in both
rounds, against 7 of 9 and 3 of 3 for the baseline. Twelve questions are still a small sample.

## 5. Error analysis

| # | Input | Output | Cause | Status |
|---|---|---|---|---|
| 1 | "Which candidates know Docker?" (10 candidates) | Baseline: 8 names. Two do not list Docker, four are missing | The model does not check every profile. Both wrong candidates list Podman, a similar tool | Fixed by keyword lines |
| 2 | Same question, medium thinking only | Adrian Vale Mercer is missing | Docker appears only in a project on page 2. It is not in the extracted skills, and that page was not among the top 8 | Fixed by keyword lines |
| 3 | "Which candidates are based in Vietnam?" | Đặng Gia Khôi and Vũ Linh Duy are missing | Their resumes say "TP. Hồ Chí Minh" and "Đà Nẵng, Việt Nam". Location is not an extracted field, and exact search for "Vietnam" cannot match them | Fixed in round 2 by the location field |
| 4 | "In which year did Ashley Cummings graduate from ETH Zurich?" | Baseline: "in an unspecified year", marked as answerable | The text is right but the flag is wrong | Fixed by thinking |
| 5 | Best candidate for the intern role | Adrian Vail Mercer. Label: Đặng Gia Khôi | Both meet the requirements: a recent graduate and a final-year student looking for an internship. One fixed answer is too strict here | **Open.** Accept a ranked list |
| 6 | cv_18, projects | "Vector Search API (R, Go, Julia)" instead of "Vector Search API" (3 projects) | The technology list is printed next to the title, and the prompt does not say to leave it out | Fixed in round 2 |
| 7 | cv_20, projects | "Kaggle Competition" extracted as a project | It is printed in the education section without explanation | Fixed in round 2 |
| 8 | cv_18, scanned | "ResumeAl" (lower-case L) instead of "ResumeAI", in one extraction run | The two letters look the same in this font | **Open.** Differs between runs |
| 9 | "Who has the most years of work experience?" | Round 1: refused | The model named the right person but quoted the years computed by code. That is not resume text, so the citation check rejected the answer | Fixed in round 2 |
| 10 | "Which candidates know both Python and Docker?" | Arif Faris Salleh is missing | His only mention of Python is "Job Category: Python Development", which the model does not count as knowing it | **Open.** The label is debatable |
| 11 | "Who started their first listed job earlier?" | Wrong in one of two final runs: compares the jobs at the top of each resume | "First listed" can mean the first on the page | **Open.** The question is ambiguous |

## 6. Limitations

- **Synthetic, clean data.** Real resumes are messier. Expect lower scores on them, especially on
  real photos, since ours are simulated.
- **Small label sets,** partly used for development. One answer changes correctness by 5 points, and one refusal by 20.
- **Strict answer rules.** A correct answer phrased unusually can be marked wrong.
- **Quotes from scans** are checked against the model's own transcript, so a misread word can pass.
- **Scale.** All profiles are in the prompt, up to 120 candidates. Beyond that, only the best ranked
  are included, and "which candidates" answers may be incomplete.
- **Results vary slightly between runs,** and the free tier can pause a run for up to a minute.
