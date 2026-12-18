from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "vector_store"
PDF_PATH = DATA_DIR / "Invest Telangana Global Summit 2026 Report.pdf"
PDF_URL = (
    "https://raw.githubusercontent.com/list-tuple/Dec2026_Internship/"
    "main/Invest%20Telangana%20Global%20Summit%202026%20Report.pdf"
)
CHUNK_SIZE = 900       # characters
CHUNK_OVERLAP = 150    # characters
TOP_K = 5
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
