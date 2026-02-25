"""
parsers/file_parser.py
Converts PDF, DOCX, TXT, CSV, XLSX, PPTX, JSON, MD → plain text.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class FileParser:

    _PARSERS = {}   # filled after class body

    def parse(self, file_path: str) -> Optional[str]:
        path = Path(file_path)
        ext  = path.suffix.lower()
        fn   = self._PARSERS.get(ext)
        if fn is None:
            logger.warning("Unsupported extension: %s", ext)
            return None
        try:
            text = fn(self, file_path)
            logger.info("Parsed %s → %d chars", path.name, len(text or ""))
            return text
        except Exception as exc:
            logger.error("Parse error on %s: %s", path.name, exc)
            return None

    # ─── Parsers ──────────────────────────────────────────────────────────────

    def _pdf(self, path: str) -> str:
        import PyPDF2
        parts = []
        with open(path, "rb") as fh:
            for page in PyPDF2.PdfReader(fh).pages:
                t = page.extract_text()
                if t:
                    parts.append(t)
        return "\n".join(parts)

    def _docx(self, path: str) -> str:
        from docx import Document
        return "\n".join(p.text for p in Document(path).paragraphs if p.text.strip())

    def _txt(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()

    def _json(self, path: str) -> str:
        with open(path) as fh:
            return json.dumps(json.load(fh), indent=2)

    def _csv(self, path: str) -> str:
        return pd.read_csv(path).to_string(index=False)

    def _xlsx(self, path: str) -> str:
        xl = pd.ExcelFile(path)
        return "\n\n".join(
            f"=== Sheet: {s} ===\n{xl.parse(s).to_string(index=False)}"
            for s in xl.sheet_names
        )

    def _pptx(self, path: str) -> str:
        from pptx import Presentation
        slides = []
        for i, slide in enumerate(Presentation(path).slides, 1):
            texts = [f"--- Slide {i} ---"]
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    texts.append(shape.text)
            slides.append("\n".join(texts))
        return "\n\n".join(slides)


# Register parsers
FileParser._PARSERS = {
    ".pdf":  FileParser._pdf,
    ".docx": FileParser._docx,
    ".txt":  FileParser._txt,
    ".md":   FileParser._txt,
    ".json": FileParser._json,
    ".csv":  FileParser._csv,
    ".xlsx": FileParser._xlsx,
    ".pptx": FileParser._pptx,
}
