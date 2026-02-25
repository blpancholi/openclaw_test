"""
watchers/folder_watcher.py
Monitors ~/Downloads for new files, parses them, stores in ChromaDB 'files' collection.
"""

import logging
import time
from datetime import datetime
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from config import DOWNLOADS_FOLDER, SUPPORTED_EXTENSIONS
from parsers.file_parser import FileParser
from vector_store.chroma_manager import ChromaManager

logger = logging.getLogger(__name__)


class _Handler(FileSystemEventHandler):
    def __init__(self):
        self.parser  = FileParser()
        self.chroma  = ChromaManager()
        self._active: set = set()   # dedup in-flight

    # ── watchdog callbacks ────────────────────────────────────────────────────

    def on_created(self, event):
        if not event.is_directory:
            self._ingest(event.src_path)

    def on_moved(self, event):        # covers "download complete" renames
        if not event.is_directory:
            self._ingest(event.dest_path)

    # ── core logic ────────────────────────────────────────────────────────────

    def _ingest(self, file_path: str):
        path = Path(file_path)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return
        if file_path in self._active:
            return
        self._active.add(file_path)
        try:
            self._wait_stable(file_path)
            if self.chroma.document_exists("files", file_path):
                logger.info("Already indexed, skipping: %s", path.name)
                return
            text = self.parser.parse(file_path)
            if not text or len(text.strip()) < 30:
                logger.warning("Too little content: %s", path.name)
                return
            meta = {
                "source":     file_path,
                "filename":   path.name,
                "extension":  path.suffix.lower(),
                "indexed_at": datetime.now().isoformat(),
                "type":       "file",
            }
            n = self.chroma.add_document("files", text, meta, file_path)
            logger.info("✅ Indexed %s → %d chunks", path.name, n)
        except Exception as exc:
            logger.error("Ingest error for %s: %s", path.name, exc)
        finally:
            self._active.discard(file_path)

    @staticmethod
    def _wait_stable(path: str, timeout: int = 15):
        """Block until the file size stops changing (download complete)."""
        prev = -1
        for _ in range(timeout):
            try:
                cur = Path(path).stat().st_size
                if cur == prev and cur > 0:
                    return
                prev = cur
            except FileNotFoundError:
                pass
            time.sleep(1)


class FolderWatcher:
    def __init__(self):
        self._handler  = _Handler()
        self._observer = Observer()

    def start(self):
        DOWNLOADS_FOLDER.mkdir(parents=True, exist_ok=True)
        self._observer.schedule(self._handler, str(DOWNLOADS_FOLDER), recursive=False)
        self._observer.start()
        logger.info("👁️  Watching %s", DOWNLOADS_FOLDER)

    def stop(self):
        self._observer.stop()
        self._observer.join()

    def index_existing(self):
        """Index every supported file already in Downloads on startup."""
        logger.info("Scanning existing files in %s …", DOWNLOADS_FOLDER)
        count = 0
        for fp in DOWNLOADS_FOLDER.iterdir():
            if fp.is_file() and fp.suffix.lower() in SUPPORTED_EXTENSIONS:
                self._handler._ingest(str(fp))
                count += 1
        logger.info("Startup scan complete — %d file(s) processed", count)
