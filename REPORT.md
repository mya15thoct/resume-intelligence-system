# Resume Intelligence System: report

**Result.** On 8 resumes that were added after the system was finished, it extracts all 268 labelled values
correctly and gets all 12 questions right. On the main set it answers 19 of 20 answerable questions correctly
(first version: 15) and refuses all 5 unanswerable ones. The weakest part was listing every
candidate who meets a condition. Section 4 shows what fixed it and what did not.

## 1. Architecture

```
PDF / JPG / PNG -> page images + text layer -> Gemini -> normalize, validate -> JSON per resume
                                                 |-> transcript of scanned pages
page texts -> chunks -> BM25 + embeddings -> page ranking
question -> all profiles + top 8 pages + keyword lines + rankings -> Gemini -> quotes checked -> answer
```

| Choice | Why |
|---|---|
| Every page is sent as an image, text PDFs also with their text layer | The image shows columns and layout, the text layer gives exact spelling |
| One call returns the fields and, for scans, a transcript | Half the calls. Citations of scans are checked against the transcript |
| Code normalizes dates and GPA, removes duplicates and validates the JSON | The output is valid whatever the model returns |
| Hybrid search: BM25 and embeddings, merged by reciprocal rank | Keywords suit skills and names, embeddings suit paraphrases and Vietnamese questions |
| The model sees a short profile of every candidate, not only the top pages | "Who knows X?" depends on all resumes, not on the best 8 pages |
| Each quote must be found in the page text, otherwise it is dropped. No valid quote, no answer | A quote cannot be invented |

Model: `gemini-3.5-flash-lite`, with `gemini-embedding-001` for search. It reads images directly and has a
free tier, so no GPU or OCR installation is needed.

## 2. Data and labels

**Resumes.** 35 synthetic resumes, because real ones may only be used with consent: 23 from the EraMatch
dataset and 7 from Smart Resume DMS (both CC0 on Kaggle), and 5 generated with ChatGPT to add Vietnamese
text, a missing phone number, facts found only on page 2 and two nearly identical names. 17 text PDFs, 9
scanned PDFs, 9 images; 14 single-column, 14 multi-column, 7 designed. Three scans and six images are
simulated (skew, blur, noise, shadow). Some contradict themselves: cv_20 and cv_29 say "Fresher" next to 7
and 13 years of experience. They were kept, and code computes experience from the job dates instead.
`data/sources.csv` lists every origin.

**Extraction labels.** 13 resumes, 505 values. The ground truth of the datasets was not used: 47 of its
values, in 20 of 30 files, are not printed on the resumes. The labels contain only what is visible, and were
compared with the PDF text or, for scans, with a separate OCR run and a zoomed view. Skills come only
from the skills section, spoken languages are not skills, volunteering is not experience, and professional
development courses count as certifications.

**Questions.** Four sets, 58 questions. *Main* (25): 9 on one candidate, 6 on several, 4 comparisons, 1 on the
role in `job_description.md`, 5 unanswerable. *Hard* (9): counts, highest GPA, two conditions; used to find
errors. *Held-out* (12): new questions on the same resumes, never used for changes. *Unseen* (12): questions on
**8 new resumes** with 268 labelled values, added after the system was finished, including a student with no
work experience and no phone number. Seven of the eight come from the same two datasets, so they are new
people and partly new layouts, not a new source.

After a review of the labels, five questions with two possible readings were reworded (q13, q18, h06, x01,
x03), for example "know" became "mention anywhere in their resume". The expected answers did not change.
With the old wording the final system had 8 of 9 on the hard set and missed q18 in one of two runs.
Every number below was measured after that.

## 3. Evaluation

`python run.py eval --labels labels/ --output metrics.json` computes this section, and `--experiments` adds
section 4. **No LLM judge is used**, only rules in `resume_intel/evaluate.py`.

| Metric | How it is computed | Main | Held-out | Hard | **Unseen resumes** |
|---|---|---|---|---|---|
| Extraction F1 | One unit per non-empty value. List items are paired by best match. A wrong value counts as FP and FN | 1.000 | - | - | 1.000 |
| Precision, recall | From the same counts | 1.000, 1.000 | - | - | 1.000, 1.000 |
| Recall@5, @10 | Share of the labelled source pages among the first K | 0.84, 0.92 | 0.88, 0.98 | 0.61, 0.70 | 0.87, 1.00 |
| MRR | 1 / rank of the first source page | 0.93 | 0.94 | 0.71 | 0.91 |
| Answers correct | All required facts stated. For lists, exactly the right names | 19/20 | 9/9 | 9/9 | 9/9 |
| Citation accuracy | Share of cited pages that are labelled source pages | 0.98 | 1.00 | 1.00 | 1.00 |
| Correct refusals | Unanswerable questions marked as such | 5/5 | 3/3 | - | 3/3 |

**Testing the scorer itself.** A metric is only as good as the rules behind it, so `eval` also scores 64
hand-written answers: 41 wrong ones that look right, such as "not packaged with Docker" or two GPAs swapped,
and 23 correct ones in unusual wording. The first scorer accepted 27 of the 41 wrong answers and rejected 3
correct ones. The current one also checks denials, opposites, and which person a value belongs to, and gets all
64 right. 21 of the wrong answers guided this rewrite, the other 20 were written afterwards. The traps
are in `scorer_checks.jsonl` next to each question file.

**Extraction.** The first prompt already scored 0.993 on the main set and 0.994 on the unseen resumes. The weakest
field was projects (0.79), all others were 1.00. Images scored 1.00, scans 0.98 and text PDFs 1.00. The final
prompt fixed errors seen on the main set, so the 1.000 there is optimistic, while the unseen resumes played no part in it.
Recall@5 is limited where a question has more than five source pages.

**From scratch.** After these results were fixed, a fresh clone ran the same `eval` with nothing cached
(`experiments/fresh_run.json`). Correct answers and refusals were the same on all four sets. Extraction F1 on the main
set was 0.997 instead of 1.000, because of error 11. Recall@5 was 0.86 on the main set and 0.57 on the hard set.

**Cost.** USD 0 on the free tier. At the paid price, extraction would cost USD 0.10 for 35 resumes (0.09 for 30) and the
25 questions about USD 0.19, without embeddings.

## 4. Experiments

**Weakest part of the first version:** questions about several candidates, 2 of 6, against 9 of 9 for a
single candidate. Experiments 1 to 4 each change one thing against the same baseline. Each row was run twice, and two values mean that the runs differ.

| Configuration | Correct | Several candidates | Citation accuracy | Refusals | Seconds per call | USD per 25 questions |
|---|---|---|---|---|---|---|
| Baseline | 0.75 | 2/6 | 0.96, 0.95 | 4/5, 3/5 | 2.1, 4.8 | 0.10 |
| 1. Medium thinking | 0.80 | 3/6 | 1.00 | 5/5 | 4.7, 7.3 | 0.18, 0.21 |
| 2. All pages, not the top 8 | 0.80, 0.75 | 2/6, 1/6 | 0.96, 0.85 | 4/5, 5/5 | 1.9, 2.5 | 0.20 |
| 3. Keyword lines | 0.85, 0.90 | 4/6, 5/6 | 1.00 | 4/5, 3/5 | 2.2, 4.1 | 0.10 |
| 4. Role questions | 0.75 | 2/6 | 0.93 | 4/5, 3/5 | 2.1, 4.7 | 0.10 |
| **Round 1: 1 + 3 + 4** | 0.90 | 5/6 | 0.98 | 5/5 | 4.4, 6.6 | 0.17, 0.18 |
| **Round 2, final** | 0.95 | 6/6 | 0.98 | 5/5 | 6.4, 6.2 | 0.19, 0.17 |

1. **Medium thinking helped.** Without it, the model names candidates without checking each profile. It
   also notices more often that a fact is missing. The price is almost twice the cost and time.
2. **All pages hardly helped and doubled the cost.** The profiles already list almost every skill, so
   missing text was not the main problem.
3. **Keyword lines helped most for the price.** Code searches all resumes for the distinctive words of the
   question and gives the model the matching lines. Finding every "Docker" is a search task, which code does
   completely and at no cost.
4. **Role questions.** The job description is added to the search, and the prompt says that such a question is
   answerable. It is now answered instead of refused, but not with the labelled candidate (error 5).

**Round 2** changed several things together: a location field, stricter rules for project titles, rankings by
experience or GPA computed in code, and job lines cited for computed experience. Its gain over round 1 is one
question, the same in both runs, but still only one question.

| Other sets, answers correct | Baseline | Round 1 | Final |
|---|---|---|---|
| Held-out (9 answerable) | 7 | 9 | 9 |
| Hard (9), used for round 2 | - | 7 | 9 |
| Unseen resumes (9 answerable) | 7 | - | 9 |

All unanswerable questions of these sets were refused. The unseen set was run twice with the same scores. The sets are small, so a difference
of one question means little.

## 5. Error analysis

| # | Input | Output | Cause | Status |
|---|---|---|---|---|
| 1 | "Which candidates know Docker?" (10 candidates) | Baseline: 12 names. Three do not mention Docker, one is missing | The model does not check every profile | Fixed by keyword lines |
| 2 | Same, with thinking only | Adrian Vale Mercer is missing | Docker appears only in a project on page 2, which was not among the top 8 pages | Fixed by keyword lines |
| 3 | "Which candidates are based in Vietnam?" | Two are missing | Their resumes say "TP. Hồ Chí Minh" and "Đà Nẵng, Việt Nam", which exact search cannot match | Fixed by the location field |
| 4 | "In which year did Ashley Cummings graduate from ETH Zurich?" | Baseline: "without a graduation year", but marked as answerable | The text is right, the flag is wrong | Fixed by thinking |
| 5 | Best candidate for the intern role | Adrian Vail Mercer. Label: Đặng Gia Khôi | The role requires PyTorch used in a project or internship. Khôi's resume states it. The other only lists it as a skill | **Open** |
| 6 | cv_18, projects | "Vector Search API (R, Go, Julia)" | The technology list is printed next to the title | Fixed in the prompt |
| 7 | cv_18, scanned | "ResumeAl" (lower-case L) instead of "ResumeAI", in one run | The letters look the same in this font | **Open** |
| 8 | "Who has the most years of work experience?" | Round 1: refused | The model quoted the years computed by code, which is not resume text | Fixed: the job lines are cited |
| 9 | "Who started their current job earlier, Karla Grant or Deborah Miller?" (unseen) | Baseline: Karla Grant | Wrong comparison of two dates, May and February 2025 | Correct in the final system |
| 10 | new_03, skills (unseen, scanned) | First prompt: "Firebase" and "Firestore" instead of "Firebase Firestore" | One table cell was split into two skills | Correct with the final prompt, but not targeted by it |
| 11 | cv_13, certifications (image) | A publication (EMNLP, 2024) listed as a certificate, only in the run from scratch | It stands under "Additional" without a heading of its own. The prompt excludes publications, but the model did not follow it this time | **Open** |

## 6. Limitations

- **Synthetic data.** Results on real resumes were not measured and may be lower.
- **Small label sets.** One answer changes correctness by 5 points on the main set.
- **A real quote can be irrelevant.** The program checks that a quote exists, not that it supports the
  answer. Only the evaluation measures that, through citation accuracy.
- **Quotes from scans** are checked against the model's own transcript, so a misread word can pass.
- **Scale.** All profiles are in the prompt, up to 120 candidates. Beyond that, lists may be incomplete.
- **Runs differ slightly,** and the free tier is limited to 500 requests per day.
