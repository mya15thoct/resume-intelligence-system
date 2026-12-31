"""Settings, read from the environment or from .env in the project root."""
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "").strip() or "gemini-embedding-001"
# hybrid = BM25 + embeddings, or one of them alone
RETRIEVAL = os.getenv("RETRIEVAL", "").strip().lower() or "hybrid"
EXTRACT_PROMPT = os.getenv("EXTRACT_PROMPT", "").strip().lower() or "v2"  # v1 = first version, for comparison
TOP_K = int(os.getenv("TOP_K", "").strip() or 8)  # pages given to the model per question
# minimal|low|medium|high, or "default" for the model's own default
ASK_THINKING = (os.getenv("ASK_THINKING", "").strip().lower() or "medium").replace("default", "")
# Extra steps of ask:
#   keywords  exact word search over all resumes     allwords  also search the common words of a question
#   jobfit    special handling of role questions     repair    recover quotes that were slightly reworded
#   ranking   sort candidates by experience or GPA in code when the question is about that
ASK_FEATURES = set((os.getenv("ASK_FEATURES", "").strip() or "keywords,jobfit,allwords,repair,ranking").lower().replace(",", " ").split())
ASK_RUN = os.getenv("ASK_RUN", "").strip()  # any label; a new one repeats the answers without the cache
MAX_WORKERS = max(1, int(os.getenv("MAX_WORKERS", "").strip() or 4))

# "Present" means this day. eval fixes it so that the metrics do not change over time.
AS_OF = date.today()

SCHEMA_PATH = ROOT / "resume.schema.json"
JOB_DESCRIPTION_PATH = ROOT / "job_description.md"
CACHE_DIR = ROOT / ".cache"
