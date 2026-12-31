"""Compute every reported metric from the labels. No LLM judge is used: all checks are rules."""
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from . import config, llm
from .ask import answer_all, question_vectors, read_questions, search_text
from .documents import find_documents, load_pages
from .index import Index, fold, run_index

RESUMES_DIR = config.ROOT / "data" / "resumes"
EVAL_DATE = date(2026, 12, 31)
RECALL_AT = (1, 3, 5, 10)
PRICE = {"input": 0.30, "output": 2.50}  # USD per 1M tokens, gemini-3.5-flash-lite, paid tier
# The item key used to pair a predicted item with a labelled one, then the fields compared
ITEMS = {
    "education": ("institution", "degree", "start_date", "end_date", "gpa"),
    "experience": ("company", "title", "start_date", "end_date"),
    "projects": ("name",),
    "certifications": ("name", "issuer", "date"),
}


def run_eval(labels_dir: Path, output_path: Path) -> int:
    ie_path, qa_path = labels_dir / "ie_gold.json", labels_dir / "qa_gold.jsonl"
    if not qa_path.is_file():
        print(f"error: label file not found: {qa_path}", file=sys.stderr)
        return 2
    if not ie_path.is_file():  # the held-out set has questions only
        print(f"note: no {ie_path.name}, extraction is not scored", file=sys.stderr)
    config.AS_OF = EVAL_DATE

    index_path = config.CACHE_DIR / f"eval_index_{config.RETRIEVAL}.json"  # do not replace the user's own index
    code = run_index(RESUMES_DIR, index_path)
    if code:
        return code
    index = Index.load(index_path)
    extraction_usage, llm.used[:] = list(llm.used), []

    questions = read_questions(qa_path)
    vectors = question_vectors(index, questions)
    rankings = [index.search(search_text(index, q["question"]), v) for q, v in zip(questions, vectors)]
    answers, failed = answer_all(index, questions)
    if failed:
        print(f"error: {failed} questions failed, no metrics written", file=sys.stderr)
        return 1

    metrics = {
        "settings": {"model": config.MODEL, "embedding_model": config.EMBED_MODEL,
                     "retrieval": config.RETRIEVAL, "top_k": config.TOP_K,
                     "ask_thinking": config.ASK_THINKING or "default", "run": config.ASK_RUN or "1",
                     "ask_features": sorted(config.ASK_FEATURES - {"none"}),
                     "as_of": EVAL_DATE.isoformat()},
        "extraction": (score_extraction(json.loads(ie_path.read_text(encoding="utf-8")), index)
                       if ie_path.is_file() else None),
        "retrieval": score_retrieval(questions, rankings),
        "qa": score_answers(questions, answers, index),
        "usage": {"extract": _usage(extraction_usage), "ask": _usage(llm.used)},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ie, qa = metrics["extraction"], metrics["qa"]
    print(f"extraction F1 {ie['micro']['f1'] if ie else 'n/a'} | recall@5 {metrics['retrieval']['recall@5']} "
          f"MRR {metrics['retrieval']['mrr']} | correct {qa['answer_correctness']} "
          f"citations {qa['citation_accuracy']} refusals {qa['correct_refusal_rate']} -> {output_path}")
    return 0


# --- extraction ---------------------------------------------------------------------------

def score_extraction(gold: dict, index: Index) -> dict:
    """Micro precision, recall and F1. One non-empty value is one unit."""
    documents = find_documents(RESUMES_DIR)
    per_field, per_type, errors = defaultdict(Counter), defaultdict(Counter), {}
    for resume_id, expected in gold.items():
        if resume_id not in index.resumes:  # extraction failed: everything is missing
            predicted = {**{k: None for k in ("name", "email", "phone")}, "skills": [],
                         **{k: [] for k in ITEMS}}
        else:
            predicted = index.resumes[resume_id]["resume"]
        kind = _input_type(documents[resume_id])
        for field, want, got in _compare(expected, predicted):
            if want is None and got is None:
                continue
            if want is not None and got is not None and _same(field, want, got):
                counts = {"tp": 1}
            else:  # a wrong value is both a false positive and a false negative
                counts = {"fp": int(got is not None), "fn": int(want is not None)}
                errors.setdefault(resume_id, []).append({"field": field, "expected": want, "got": got})
            per_field[field.split(".")[0]].update(counts)
            per_type[kind].update(counts)
    total = sum(per_field.values(), Counter())
    fields = {name: _prf(counts) for name, counts in per_field.items()}
    return {"resumes": len(gold), "micro": _prf(total),
            "macro_f1": round(sum(f["f1"] for f in fields.values()) / len(fields), 4),
            "by_field": fields, "by_input_type": {k: _prf(c) for k, c in sorted(per_type.items())},
            "errors": errors}


def _compare(expected: dict, predicted: dict):
    """Yield (field, labelled value, predicted value) for every value on either side."""
    for field in ("name", "email", "phone"):
        yield field, expected[field], predicted[field]
    got = {_norm(s): s for s in predicted["skills"]}
    want = {_norm(s): s for s in expected["skills"]}
    for key in want | got:
        yield "skills", want.get(key), got.get(key)
    for section, fields in ITEMS.items():
        left = list(predicted[section])
        for item in expected[section]:
            def shared(other):
                return sum(bool(item[f]) and _norm(item[f]) == _norm(other.get(f)) for f in fields)
            match = max(left, key=shared, default=None)
            if match is not None and (shared(match) or len(fields) == 1 and
                                      len(predicted[section]) == len(expected[section])):
                left.remove(match)
            else:
                match = {}
            for f in fields:
                yield f"{section}.{f}", item[f], match.get(f)
        for item in left:
            for f in fields:
                yield f"{section}.{f}", None, item.get(f)


def _norm(value) -> str:
    return " ".join(str(value or "").casefold().split())


def _same(field: str, a: str, b: str) -> bool:
    if field == "phone":
        return re.sub(r"[^\dx+]", "", a.lower()) == re.sub(r"[^\dx+]", "", b.lower())
    return _norm(a) == _norm(b)


def _prf(c: Counter) -> dict:
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "tp": c["tp"], "fp": c["fp"], "fn": c["fn"]}


def _input_type(path: Path) -> str:
    if path.suffix.lower() != ".pdf":
        return "image"
    return "text_pdf" if all(page.text for page in load_pages(path)) else "scanned_pdf"


# --- retrieval ----------------------------------------------------------------------------

def score_retrieval(questions: list[dict], rankings: list[list]) -> dict:
    """Unit: a resume page. Only questions with a source page count."""
    rows = []
    for question, ranking in zip(questions, rankings):
        gold = {(s["resume_id"], s["page"]) for s in question["sources"]}
        if gold:
            first = next((r for r, key in enumerate(ranking, start=1) if key in gold), None)
            rows.append({"type": question["type"], "mrr": 1 / first if first else 0.0,
                         **{f"recall@{k}": len(gold & set(ranking[:k])) / len(gold) for k in RECALL_AT}})

    def mean(selected):
        return {"questions": len(selected), **{
            key: round(sum(r[key] for r in selected) / len(selected), 4)
            for key in [f"recall@{k}" for k in RECALL_AT] + ["mrr"]}}

    types = dict.fromkeys(row["type"] for row in rows)
    return {**mean(rows), "by_type": {t: mean([r for r in rows if r["type"] == t]) for t in types}}


# --- answers ------------------------------------------------------------------------------

def score_answers(questions: list[dict], answers: list[dict], index: Index) -> dict:
    names = {i: fold(r["resume"]["name"] or i) for i, r in index.resumes.items()}
    details, by_type = [], defaultdict(list)
    cited_total = cited_right = gold_total = gold_found = 0
    for question, answer in zip(questions, answers):
        problem = _problem(question, answer, names)
        gold = {(s["resume_id"], s["page"]) for s in question["sources"]}
        cited = {(c["resume_id"], c["page"]) for c in answer["citations"]}
        if question["answerable"]:
            cited_total += len(cited)
            cited_right += len(cited & gold)
            gold_total += len(gold)
            gold_found += len(cited & gold)
        by_type[question["type"]].append(problem is None)
        details.append({"id": question["id"], "type": question["type"], "correct": problem is None,
                        "problem": problem, "question": question["question"],
                        "expected": question["answer"], "answer": answer["answer"],
                        "wrong_citations": sorted(map(list, cited - gold)),
                        "missing_citations": sorted(map(list, gold - cited))})
    answerable = [d["correct"] for d, q in zip(details, questions) if q["answerable"]]
    refused = [not a["answerable"] for a, q in zip(answers, questions) if not q["answerable"]]
    wrongly_refused = [not a["answerable"] for a, q in zip(answers, questions) if q["answerable"]]
    return {
        "questions": len(questions),
        "answer_correctness": _rate(answerable),
        "citation_accuracy": round(cited_right / cited_total, 4) if cited_total else 0.0,
        "citation_recall": round(gold_found / gold_total, 4) if gold_total else 0.0,
        "correct_refusal_rate": _rate(refused),
        "wrong_refusal_rate": _rate(wrongly_refused),
        "correct_by_type": {t: f"{sum(v)}/{len(v)}" for t, v in by_type.items()},
        "details": details,
    }


def _problem(question: dict, answer: dict, names: dict[str, str]) -> str | None:
    """None if the answer is correct, otherwise the reason why it is not."""
    if not question["answerable"]:
        return "answered an unanswerable question" if answer["answerable"] else None
    if not answer["answerable"]:
        return "refused an answerable question"
    text = _answer_text(answer["answer"])
    for options in question.get("must_include", []):
        if not any(_answer_text(option) in text for option in options):
            return f"missing: {options[0]}"
    if "expected_candidates" in question:
        wanted = set(question["expected_candidates"])
        found = {i for i, name in names.items() if name in text}
        if found != wanted:
            return f"extra candidates: {sorted(found - wanted)}, missing: {sorted(wanted - found)}"
    if "winner" in question and not _names_winner(text, question):
        return f"does not clearly name {question['winner']}"
    return None


def _answer_text(text: str) -> str:
    """Folded, and with 3,53 (Vietnamese decimal comma) written as 3.53. 9,300 is not changed."""
    return re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", fold(" ".join(text.split())))


def _names_winner(text: str, question: dict) -> bool:
    """The conclusion must be about the winner: only the winner is named, or 'X has/is/started...'
    in a sentence where the winner comes first and the comparison word is present."""
    winner, loser = fold(question["winner"]), fold(question["loser"])
    if winner in text and loser not in text:
        return True
    marks = r"higher|lower|earlier|later|first|cao hon|thap hon|som hon|lists|does not|no mention|not list"
    for sentence in re.split(r"(?<=[.;!?])\s+|\n", text):
        if re.search(marks, sentence) and winner in sentence:
            if loser not in sentence or sentence.index(winner) < sentence.index(loser):
                return True
    return False


def _rate(values: list[bool]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _usage(records: list[dict]) -> dict:
    """Tokens and time of the calls behind the answers, with the cost at the paid price."""
    if not records:
        return {"calls": 0}
    tokens_in = sum(r["input_tokens"] or 0 for r in records)
    tokens_out = sum((r["output_tokens"] or 0) + (r["thought_tokens"] or 0) for r in records)
    cost = (tokens_in * PRICE["input"] + tokens_out * PRICE["output"]) / 1e6
    return {"calls": len(records), "input_tokens": tokens_in, "output_tokens": tokens_out,
            "mean_seconds": round(sum(r["seconds"] for r in records) / len(records), 2),
            "cost_usd_at_paid_price": round(cost, 4)}
