import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
).strip()
GEMINI_IMAGE_MODEL = os.getenv(
    "GEMINI_IMAGE_MODEL", "gemini-3.1-flash-lite-image"
).strip()
ACADEMY_KB_PATH = PROJECT_DIR / "knowledge" / "raphia_academy_knowledge_base.txt"

_database_path = Path(os.getenv("DATABASE_PATH", "./data/raphia_academy.sqlite3"))
DATABASE_PATH = (
    _database_path if _database_path.is_absolute() else PROJECT_DIR / _database_path
)
