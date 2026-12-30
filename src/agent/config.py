"""Ustawienia agenta. Model można zmienić w pliku .env bez ruszania kodu."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # ten sam co w 03_Embeddings
RAG_DIR = ROOT / "data" / "rag"
