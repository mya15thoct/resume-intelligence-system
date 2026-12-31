"""Build the search index and rank resume pages for a question."""
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from operator import mul
from pathlib import Path

from . import config
from .documents import find_documents, load_pages
from .extract import VALIDATOR, extract_resume
from .llm import LLMError, embed

INDEX_PATH = config.CACHE_DIR / "index.json"
CHUNK_CHARS = 800
RRF_K = 60
COMMON_WORDS = set("""a about all an and any are as at been best between by can candidate candidates
compare did do does ever for from give had has have he her his hold holds how in is it know knows list
many me more most name of on or people person resume resumes she show than that the their them they
this to used uses using was were what when where which who whom whose with work worked working would
ai anh ban biet cac cho co cua da dang duoc gi hay ho khong la lam mot nao nguoi nhung o tai tim trong
tu tung ung va ve vien voi""".split())


def run_index(input_dir: Path, index_path: Path = INDEX_PATH) -> int:
    if not input_dir.is_dir():
        print(f"error: input folder not found: {input_dir}", file=sys.stderr)
        return 2
    resumes = _load_folder(input_dir)
    if not resumes:  # e.g. a parent folder that holds the resumes in a subfolder
        for folder in sorted(p for p in input_dir.rglob("*") if p.is_dir()):
            for resume_id, record in _load_folder(folder).items():
                resumes.setdefault(resume_id, record)
    if not resumes:
        print(f"error: no resumes or extracted JSON files in {input_dir}", file=sys.stderr)
        return 2

    chunks = [chunk for resume_id, record in resumes.items() for chunk in _chunks(resume_id, record)]
    vectors = None
    if config.RETRIEVAL != "bm25":
        try:
            vectors = embed([chunk["text"] for chunk in chunks])
        except LLMError as error:
            print(f"warning: no embeddings, keyword search only: {error}", file=sys.stderr)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(
        {"embed_model": config.EMBED_MODEL, "resumes": resumes, "chunks": chunks, "vectors": vectors},
        ensure_ascii=False), encoding="utf-8")
    print(f"indexed {len(resumes)} resumes, {len(chunks)} chunks")
    return 0


def _load_folder(folder: Path) -> dict[str, dict]:
    """resume_id -> {"resume": extracted JSON, "pages": {page number: text}}

    The folder may hold the original files or the output of 'extract'.
    """
    documents = find_documents(folder)
    if documents:
        with ThreadPoolExecutor(config.MAX_WORKERS) as pool:
            records = pool.map(_from_document, documents.items())
            return {resume_id: r for resume_id, r in zip(documents, records) if r}
    resumes = {}
    for path in sorted(folder.glob("*.json")):
        try:
            resume = json.loads(path.read_text(encoding="utf-8-sig"))
        except ValueError:
            continue
        if VALIDATOR.is_valid(resume):
            resumes[path.stem] = {"resume": resume, "pages": _saved_pages(path.stem, resume)}
    return resumes


def _from_document(item: tuple[str, Path]) -> dict | None:
    resume_id, path = item
    try:  # answered from the cache when 'extract' already ran on this file
        resume, texts = extract_resume(load_pages(path))
    except Exception as error:
        print(f"[{resume_id}] skipped: {error}", file=sys.stderr)
        return None
    return {"resume": resume, "pages": {str(n): text for n, text in texts.items()}}


def _saved_pages(resume_id: str, resume: dict) -> dict[str, str]:
    path = config.CACHE_DIR / "pages" / f"{resume_id}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return {str(page["page"]): page["text"] for page in saved["pages"]}
    print(f"[{resume_id}] page text not found, using the extracted fields only", file=sys.stderr)
    return {"1": profile(resume)}


def _chunks(resume_id: str, record: dict) -> list[dict]:
    """Split every page into groups of lines. The candidate's name is added to each chunk."""
    name = record["resume"]["name"] or resume_id
    chunks = []
    for page, text in record["pages"].items():
        group, size = [], 0
        for line in [*text.splitlines(), None]:
            if group and (line is None or size + len(line) > CHUNK_CHARS):
                chunks.append({"resume_id": resume_id, "page": int(page),
                               "text": f"{name}\n" + "\n".join(group)})
                group, size = [], 0
            if line and line.strip():
                group.append(line.strip())
                size += len(line)
    return chunks


def profile(resume: dict) -> str:
    """The extracted fields as compact text."""
    def join(items, form):
        return "; ".join(form(item) for item in items) or "none"

    def period(item):
        return f"{item['start_date'] or '?'} to {item['end_date'] or '?'}"

    location = f" | location: {resume['location']}" if resume.get("location") else ""
    return "\n".join([
        f"name: {resume['name']} | email: {resume['email']} | phone: {resume['phone']}{location}",
        "experience: " + join(resume["experience"], lambda e: f"{e['title']} at {e['company']} ({period(e)})"),
        "education: " + join(resume["education"], lambda e: f"{e['degree']}, {e['institution']} "
                             f"({period(e)}{', GPA ' + e['gpa'] if e['gpa'] else ''})"),
        "skills: " + (", ".join(resume["skills"]) or "none"),
        "projects: " + join(resume["projects"], lambda p: p["name"]),
        "certifications: " + join(resume["certifications"], lambda c: ", ".join(
            str(c[k]) for k in ("name", "issuer", "date") if c[k])),
    ])


def fold(text: str) -> str:
    """Lower case without accents, so 'Dang Gia Khoi' finds 'Đặng Gia Khôi'."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in text if not unicodedata.combining(c))


def tokens(text: str) -> list[str]:
    return re.findall(r"\w[\w+#]*", fold(text))


class Index:
    def __init__(self, data: dict):
        self.resumes = data["resumes"]
        self.chunks = data["chunks"]
        self.vectors = data["vectors"]
        self.counts = [Counter(tokens(chunk["text"])) for chunk in self.chunks]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = sum(self.lengths) / max(1, len(self.lengths))
        self.frequency = Counter(word for count in self.counts for word in count)

    @classmethod
    def load(cls, index_path: Path = INDEX_PATH) -> "Index":
        return cls(json.loads(index_path.read_text(encoding="utf-8")))

    def search(self, question: str, vector: list[float] | None) -> list[tuple[str, int]]:
        """All pages as (resume_id, page), best first."""
        rankings = []
        if config.RETRIEVAL != "dense" or vector is None or self.vectors is None:
            rankings.append(self._bm25(question))
        if config.RETRIEVAL != "bm25" and vector is not None and self.vectors is not None:
            rankings.append([sum(map(mul, vector, v)) for v in self.vectors])

        scores = defaultdict(float)
        for ranking in rankings:  # reciprocal rank fusion of the best chunk of every page
            best = {}
            for chunk, score in zip(self.chunks, ranking):
                key = (chunk["resume_id"], chunk["page"])
                best[key] = max(score, best.get(key, -math.inf))
            for rank, key in enumerate(sorted(best, key=best.get, reverse=True), start=1):
                scores[key] += 1 / (RRF_K + rank)
        named = self.named(question)
        return sorted(scores, key=lambda key: (key[0] in named, scores[key]), reverse=True)

    def named(self, question: str) -> set[str]:
        """Resumes whose candidate (or id) is mentioned in the question."""
        words = f" {' '.join(tokens(question))} "
        capitalized = {fold(w) for w in re.findall(r"\w+", question) if w[0].isupper()}
        names = {i: tokens(r["resume"]["name"] or "") for i, r in self.resumes.items()}
        full = {i for i, name in names.items()
                if (name and f" {' '.join(name)} " in words) or f" {fold(i)} " in words}
        if full:
            return full
        owners = Counter(word for name in names.values() for word in set(name))
        # "Marcus" alone is enough when only one candidate has that name
        return {i for i, name in names.items()
                if any(owners[w] == 1 and len(w) > 2 and w in capitalized for w in name)}

    def keyword_lines(self, question: str) -> list[tuple[str, int, str]]:
        """Every resume line that contains a distinctive word of the question."""
        words = {w for w in tokens(question) if len(w) > 1 and w not in COMMON_WORDS}
        lines, owners = [], defaultdict(set)
        for resume_id, record in self.resumes.items():
            for page, text in record["pages"].items():
                for line in text.splitlines():
                    found = words & set(tokens(line))
                    if found:
                        lines.append((resume_id, int(page), " ".join(line.split())[:300], found))
                        for word in found:
                            owners[word].add(resume_id)
        # a word that half of the resumes contain says nothing about who qualifies
        rare = {w for w, ids in owners.items() if len(ids) <= max(3, len(self.resumes) / 2)}
        if "allwords" in config.ASK_FEATURES:
            # "Python and Docker": for resumes with Docker, show the Python lines as well
            matched = {i for i, _, _, found in lines if found & rare}
            return [(i, page, line) for i, page, line, _ in lines if i in matched]
        return [(i, page, line) for i, page, line, found in lines if found & rare]

    def _bm25(self, question: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        total = len(self.chunks)
        scores = [0.0] * total
        for word in set(tokens(question)):
            found = self.frequency.get(word, 0)
            if not found:
                continue
            idf = math.log(1 + (total - found + 0.5) / (found + 0.5))
            for i, count in enumerate(self.counts):
                if count[word]:
                    norm = k1 * (1 - b + b * self.lengths[i] / self.average)
                    scores[i] += idf * count[word] * (k1 + 1) / (count[word] + norm)
        return scores
