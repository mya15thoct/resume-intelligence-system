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


# The experiments of the report: settings and label set. "" is the main set, None means the defaults.
FIRST = {"EXTRACT_PROMPT": "v1", "ASK_THINKING": "", "ASK_FEATURES": {"none"}}  # the baseline
ROUND_1 = {"EXTRACT_PROMPT": "v1", "ASK_FEATURES": {"keywords", "jobfit"}}
EXPERIMENTS = {
    "00_baseline": (FIRST, ""),
    "01_thinking_medium": ({**FIRST, "ASK_THINKING": "medium"}, ""),
    "02_all_pages": ({**FIRST, "TOP_K": 1000}, ""),
    "03_keywords": ({**FIRST, "ASK_FEATURES": {"keywords"}}, ""),
    "04_jobfit": ({**FIRST, "ASK_FEATURES": {"jobfit"}}, ""),
    "05_round1": (ROUND_1, ""),
    "06_final": ({}, ""),
    "10_heldout_baseline": (FIRST, "heldout"),
    "11_heldout_round1": (ROUND_1, "heldout"),
    "12_heldout_final": ({}, "heldout"),
    "20_hard_round1": (ROUND_1, "hard"),
    "21_hard_final": ({}, "hard"),
    "30_unseen_baseline": (FIRST, "unseen"),
    "31_unseen_final": ({}, "unseen"),
}
REPEATED = [name for name, (_, labels) in EXPERIMENTS.items() if labels in ("", "unseen")]  # run twice


def run_eval(labels_dir: Path, output_path: Path, experiments: bool = False) -> int:
    """Score labels_dir and every label set in its subfolders; optionally also all experiments."""
    if not (labels_dir / "qa_gold.jsonl").is_file():
        print(f"error: label file not found: {labels_dir / 'qa_gold.jsonl'}", file=sys.stderr)
        return 2
    metrics = evaluate_set(labels_dir)
    if metrics is None:
        return 1
    _write(output_path, metrics)
    complete = True
    for folder in sorted(p.parent for p in labels_dir.glob("*/qa_gold.jsonl")):
        result = evaluate_set(folder)
        complete &= result is not None
        metrics.setdefault("other_label_sets", {})[folder.name] = result
        _write(output_path, metrics)
    checks = [m["scorer_checks"] for m in [metrics, *metrics.get("other_label_sets", {}).values()]
              if m and m["scorer_checks"]]
    for key in ("wrong_answers_rejected", "correct_answers_accepted"):
        right, total = (sum(int(c[key].split("/")[i]) for c in checks) for i in (0, 1))
        print(f"scorer check, {key.replace('_', ' ')}: {right}/{total}")
    if experiments:
        rows = metrics["experiments"] = {}
        plan = [(name, "") for name in EXPERIMENTS] + [(name, "2") for name in REPEATED]
        for name, run in plan:
            settings, labels = EXPERIMENTS[name]
            key = name + (f"_run{run}" if run else "")
            result = evaluate_set(labels_dir / labels, {**settings, "ASK_RUN": run})
            complete &= result is not None
            rows[key] = _summary(result) if result else None
            if result:
                _write(output_path.parent / "experiments" / f"{key}.json", result)
            _write(output_path, metrics)
    if not complete:
        print("warning: some parts failed and are null in the output. Run the same command again: "
              "finished answers are kept", file=sys.stderr)
    print(f"-> {output_path}")
    return 0


def evaluate_set(labels_dir: Path, settings: dict | None = None) -> dict | None:
    """All metrics of one label folder, or None if the model could not be reached."""
    before = {key: getattr(config, key) for key in settings or {}}
    for key, value in (settings or {}).items():
        setattr(config, key, value)
    try:
        return _evaluate(labels_dir)
    finally:
        for key, value in before.items():
            setattr(config, key, value)


def _evaluate(labels_dir: Path) -> dict | None:
    config.AS_OF = EVAL_DATE
    ie_path = labels_dir / "ie_gold.json"  # optional: some sets have questions only
    # a label folder can bring its own resumes (labels/unseen), otherwise data/resumes is used
    own = labels_dir / "resumes"
    resumes_dir = own if own.is_dir() else RESUMES_DIR
    llm.used.clear()

    index_path = config.CACHE_DIR / f"eval_index_{config.RETRIEVAL}.json"  # do not replace the user's own index
    if run_index(resumes_dir, index_path):
        return None
    index = Index.load(index_path)
    unread = sorted(set(find_documents(resumes_dir)) - set(index.resumes))
    extraction_usage, llm.used[:] = list(llm.used), []

    questions = read_questions(labels_dir / "qa_gold.jsonl")
    vectors = question_vectors(index, questions)
    rankings = [index.search(search_text(index, q["question"]), v) for q, v in zip(questions, vectors)]
    answers, failed = answer_all(index, questions)
    if failed:
        print(f"error: {failed} questions of {labels_dir} failed, no metrics for this set", file=sys.stderr)
        return None

    metrics = {
        "settings": {"model": config.MODEL, "embedding_model": config.EMBED_MODEL,
                     "retrieval": config.RETRIEVAL, "top_k": config.TOP_K,
                     "extract_prompt": config.EXTRACT_PROMPT,
                     "ask_thinking": config.ASK_THINKING or "default", "run": config.ASK_RUN or "1",
                     "ask_features": sorted(config.ASK_FEATURES - {"none"}),
                     "as_of": EVAL_DATE.isoformat()},
        "unreadable_resumes": unread,
        "extraction": (score_extraction(json.loads(ie_path.read_text(encoding="utf-8")), index, resumes_dir)
                       if ie_path.is_file() else None),
        "retrieval": score_retrieval(questions, rankings),
        "qa": score_answers(questions, answers, index),
        "scorer_checks": check_scorer(labels_dir / "scorer_checks.jsonl", questions, index),
        "usage": {"extract": _usage(extraction_usage), "ask": _usage(llm.used)},
    }
    print(f"{labels_dir} run {config.ASK_RUN or 1}: " + ", ".join(f"{k} {v}" for k, v in _summary(metrics).items()))
    return metrics


def _summary(metrics: dict) -> dict:
    ie, retrieval, qa, usage = (metrics[k] for k in ("extraction", "retrieval", "qa", "usage"))
    return {"extraction_f1": ie["micro"]["f1"] if ie else None, "recall@5": retrieval["recall@5"],
            "mrr": retrieval["mrr"], "correct": qa["answer_correctness"],
            "correct_by_type": qa["correct_by_type"], "citation_accuracy": qa["citation_accuracy"],
            "refusals": qa["correct_refusal_rate"], "seconds_per_call": usage["ask"].get("mean_seconds"),
            "usd_questions": usage["ask"].get("cost_usd_at_paid_price")}


def _write(path: Path, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# --- extraction ---------------------------------------------------------------------------

def score_extraction(gold: dict, index: Index, resumes_dir: Path = RESUMES_DIR) -> dict:
    """Micro precision, recall and F1. One non-empty value is one unit."""
    documents = find_documents(resumes_dir)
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
    raw, asked = answer["answer"], question["question"]
    text = _answer_text(raw)
    # Facts count only where they are stated, not where they are denied ("not packaged with Docker").
    # A question that is itself negative ("who has no work experience?") is exempt.
    exempt = NEGATION.search(asked) is not None
    clauses = [text] if exempt else _stated(raw, CLAUSE)
    sentences = [text] if exempt else _stated(raw, SENTENCE)

    places = []
    for options in question.get("must_include", []):
        if not any(_find(clause, option) is not None for clause in clauses for option in options):
            return f"missing or denied: {options[0]}"
        found = [place for option in options if (place := _find(text, option)) is not None]
        places.append(min(found, default=0))
    if question.get("in_order") and places != sorted(places):
        return "right values in the wrong order"
    if asked.lower().startswith("how many"):
        number = re.search(r"\d+", text)
        if number and _find(number.group(), question["must_include"][0][0]) is None:
            return f"the count is {number.group()}"
    if _opposite(asked, text):
        return "states the opposite"
    if "expected_candidates" in question:
        wanted = set(question["expected_candidates"])
        found = {i for i, name in names.items() if any(_has_name(s, name) for s in sentences)}
        if found != wanted:
            return f"extra candidates: {sorted(found - wanted)}, missing: {sorted(wanted - found)}"
    if question["type"] == "job_fit":  # the candidate named first is taken as the choice
        order = sorted((text.index(name), name) for name in names.values() if name in text)
        if not order or order[0][1] != _answer_text(question["must_include"][0][0]):
            return f"chose {order[0][1] if order else 'nobody'}"
    if "winner" in question:
        winner, loser = fold(question["winner"]), fold(question["loser"])
        if not _names_winner(asked, text, clauses, winner, loser):
            return f"does not clearly name {question['winner']}"
        if len(question.get("must_include", [])) == 2 and not _values_match(text, question, winner, loser):
            return "values given to the wrong candidate"
    return None


NEGATION = re.compile(r"\b(not|no|never|none|neither|nor|cannot|without|left|không|chưa|chẳng)\b|n't\b", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.;!?])\s+|\n")
CLAUSE = re.compile(r"(?<=[.;,!?])\s+|\n|\b(?:but|while|whereas|nhưng|còn|trong khi)\b")
DIRECTIONS = [(r"highest|higher|cao hon|cao nhat", r"lowest|lower|thap hon|thap nhat"),
              (r"earliest|earlier|som hon|som nhat|before", r"latest|later|muon hon|after"),
              (r"most", r"least|fewest")]


def _stated(raw: str, separator: re.Pattern) -> list[str]:
    """The parts of an answer that contain no negation."""
    return [_answer_text(part) for part in separator.split(raw) if part and not NEGATION.search(part)]


def _has_name(text: str, name: str) -> bool:
    """Also with the family name first: 'Thomas Stephanie' for Stephanie Thomas."""
    *given, family = name.split() or [""]
    return name in text or bool(given) and f"{family} {' '.join(given)}" in text


def _find(text: str, wanted: str) -> int | None:
    """Position of a value. Whole numbers only: 7 is not found in 17 or 7.5."""
    wanted = _answer_text(wanted)
    before = r"(?<!\d)(?<!\d\.)" if wanted[:1].isdigit() else ""
    after = r"(?!\d|\.\d)" if wanted[-1:].isdigit() else ""
    match = re.search(before + re.escape(wanted) + after, text)
    return match.start() if match else None


def _answer_text(text: str) -> str:
    """Folded, and with 3,53 (Vietnamese decimal comma) written as 3.53. 9,300 is not changed."""
    return re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", fold(" ".join(text.split())))


def _direction(asked: str) -> tuple[str, str] | None:
    return next(((rf"\b({same})\b", rf"\b({opposite})\b") for same, opposite in DIRECTIONS
                 if re.search(rf"\b({same})\b", fold(asked))), None)


def _opposite(asked: str, text: str) -> bool:
    """Asked for the highest, but the answer only speaks of the lowest."""
    words = _direction(asked)
    return bool(words and re.search(r"est\b|nhat\b|\bmost\b", re.search(words[0], fold(asked)).group())
                and re.search(words[1], text) and not re.search(words[0], text))


def _names_winner(asked: str, text: str, clauses: list[str], winner: str, loser: str) -> bool:
    """The conclusion must be about the winner: 'W has the higher ...' or 'L has a lower ... than W'."""
    words = _direction(asked)
    if not words:  # "who lists X?": the winner is named in a part without a negation
        return any(winner in clause for clause in clauses)
    for sentence in re.split(SENTENCE.pattern + r"|, (?:so|therefore|thus|nen|vi vay)\b(?! voi)", text):
        same, opposite = re.search(words[0], sentence), re.search(words[1], sentence)
        if not (same or opposite) or not (winner in sentence or loser in sentence):
            continue
        order = sorted((sentence.index(n), n) for n in (winner, loser) if n in sentence)
        subject = order[0][1]
        return subject == winner if same else subject == loser and len(order) == 2
    return winner in text and loser not in text


def _values_match(text: str, question: dict, winner: str, loser: str) -> bool:
    """must_include holds the winner's value, then the loser's. Each must be given to the right person:
    either in the order in which the names appear, or directly after the name."""
    values = [min(p for option in options if (p := _find(text, option)) is not None)
              for options in question["must_include"]]
    if winner not in text or loser not in text:
        return True
    if (text.index(winner) < text.index(loser)) == (values[0] < values[1]):
        return True
    return all(max((winner, loser), key=lambda name: text.rfind(name, 0, place)) == owner
               for place, owner in zip(values, (winner, loser)))


def check_scorer(path: Path, questions: list[dict], index: Index) -> dict | None:
    """Score the scorer: hand-written wrong answers must be rejected and correct ones accepted."""
    if not path.is_file():
        return None
    names = {i: fold(r["resume"]["name"] or i) for i, r in index.resumes.items()}
    by_id = {q["id"]: q for q in questions}
    totals, mistakes = {True: [0, 0], False: [0, 0]}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        check = json.loads(line)
        problem = _problem(by_id[check["id"]], {"answer": check["answer"], "answerable": True}, names)
        right = (problem is None) == check["accept"]
        totals[check["accept"]][0] += right
        totals[check["accept"]][1] += 1
        if not right:
            mistakes.append({**check, "problem": problem})
    return {"wrong_answers_rejected": "{}/{}".format(*totals[False]),
            "correct_answers_accepted": "{}/{}".format(*totals[True]), "mistakes": mistakes}


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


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
