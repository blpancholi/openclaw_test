"""
schedulers/news_scheduler.py
Fetches sports / finance / technology news daily (07:00 AM) via RSS
and stores new articles in their respective ChromaDB collections.
"""

import logging
import threading
import time
from datetime import datetime

import schedule

from config import COLLECTIONS
from parsers.news_fetcher import NewsFetcher
from vector_store.chroma_manager import ChromaManager

logger = logging.getLogger(__name__)

NEWS_CATEGORIES = ["sports", "finance", "technology"]


class NewsScheduler:
    def __init__(self):
        self.fetcher  = NewsFetcher()
        self.chroma   = ChromaManager()
        self._running = False
        self._thread: threading.Thread | None = None

    # ─── Public API ───────────────────────────────────────────────────────────

    def fetch_category(self, category: str) -> int:
        """Fetch & store one category. Returns number of new articles stored."""
        logger.info("📰 Fetching %s news …", category)
        articles = self.fetcher.fetch_category(category)
        stored = 0
        for article in articles:
            text, meta = self.fetcher.format_for_storage(article)
            src_id = meta["source"]
            if not self.chroma.document_exists(category, src_id):
                self.chroma.add_document(category, text, meta, src_id)
                stored += 1
        skipped = len(articles) - stored
        logger.info("✅ %s: +%d new  |  %d duplicates skipped", category, stored, skipped)
        return stored

    def fetch_all(self) -> dict:
        """Fetch all categories. Returns {category: count} summary."""
        logger.info("🔄 Running news fetch at %s", datetime.now().strftime("%Y-%m-%d %H:%M"))
        summary = {}
        for cat in NEWS_CATEGORIES:
            try:
                summary[cat] = self.fetch_category(cat)
            except Exception as exc:
                logger.error("Fetch failed for %s: %s", cat, exc)
                summary[cat] = 0
        return summary

    def start(self, run_immediately: bool = True, daily_at: str = "07:00"):
        """
        Start background scheduler thread.
        Optionally runs a fetch immediately before scheduling daily runs.
        """
        if run_immediately:
            self.fetch_all()

        schedule.every().day.at(daily_at).do(self.fetch_all)
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True, name="NewsScheduler")
        self._thread.start()
        logger.info("📅 News scheduler started — daily at %s", daily_at)

    def stop(self):
        self._running = False
        schedule.clear()

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _loop(self):
        while self._running:
            schedule.run_pending()
            time.sleep(30)
