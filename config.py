import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
# DOWNLOADS_FOLDER = Path.home() / "Downloads"
DOWNLOADS_FOLDER = BASE_DIR / "data_files"
CHROMA_DB_PATH  = str(BASE_DIR / "chroma_db")
OPENCLAW_DIR    = Path.home() / ".openclaw"
OPENCLAW_CONFIG = OPENCLAW_DIR / "config.json"
OPENCLAW_WORKSPACE = OPENCLAW_DIR / "workspace"

# ─── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# ─── OpenClaw ────────────────────────────────────────────────────────────────
# The model ID as registered in openclaw config  (provider/model-id)
OPENCLAW_MODEL_PRIMARY = f"ollama/{OLLAMA_MODEL}"

# ─── Embeddings ───────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ─── ChromaDB collections ─────────────────────────────────────────────────────
COLLECTIONS = {
    "files":      "personal_files",
    "sports":     "sports_news",
    "finance":    "finance_news",
    "technology": "tech_news",
}

# ─── News RSS feeds (no API key required) ─────────────────────────────────────
NEWS_FEEDS = {
    "sports": [
        "https://news.google.com/rss/search?q=sports&hl=en-IN&gl=IN&ceid=IN:en",
        "https://feeds.bbci.co.uk/sport/rss.xml",
    ],
    "finance": [
        "https://news.google.com/rss/search?q=finance+stock+market&hl=en-IN&gl=IN&ceid=IN:en",
        "https://feeds.finance.yahoo.com/rss/2.0/headline",
    ],
    "technology": [
        "https://news.google.com/rss/search?q=technology+AI&hl=en-IN&gl=IN&ceid=IN:en",
        "https://feeds.feedburner.com/TechCrunch",
    ],
}

# ─── File parsing ─────────────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".xlsx", ".pptx", ".md", ".json"}

# ─── RAG settings ─────────────────────────────────────────────────────────────
CHUNK_SIZE    = 500     # words per chunk
CHUNK_OVERLAP = 50
TOP_K_RESULTS = 5

# ─── Inference mode ───────────────────────────────────────────────────────────
# False (default): call Ollama HTTP directly for inference — avoids OpenClaw
#   spawning a second model process which doubles RAM and causes OOM errors.
# True: route inference through `openclaw agent --agent X --message Y`
#   Only enable this if you have 32GB+ RAM or are on a remote Ollama instance.
USE_OPENCLAW_INFERENCE = os.getenv("USE_OPENCLAW_INFERENCE", "false").lower() == "true"