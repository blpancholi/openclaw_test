"""
parsers/news_fetcher.py
Fetches news via Google News RSS + category-specific RSS feeds.
No API key required.
"""

import logging
from datetime import datetime
from typing import Dict, List, Tuple

import feedparser
from bs4 import BeautifulSoup

from config import NEWS_FEEDS

logger = logging.getLogger(__name__)


class NewsFetcher:

    def fetch_category(self, category: str) -> List[Dict]:
        feeds = NEWS_FEEDS.get(category, [])
        articles: List[Dict] = []
        for url in feeds:
            try:
                batch = self._parse_feed(url, category)
                articles.extend(batch)
                logger.info("Fetched %d articles from %s", len(batch), url)
            except Exception as exc:
                logger.error("Feed error %s: %s", url, exc)

        # Deduplicate by title
        seen: set = set()
        unique = []
        for a in articles:
            if a["title"] not in seen:
                seen.add(a["title"])
                unique.append(a)
        return unique

    def _parse_feed(self, url: str, category: str) -> List[Dict]:
        feed = feedparser.parse(url)
        results = []
        for entry in feed.entries[:20]:
            summary = entry.get("summary", entry.get("description", ""))
            if summary:
                summary = BeautifulSoup(summary, "html.parser").get_text()
            results.append(
                {
                    "title":      entry.get("title", "No Title"),
                    "summary":    summary[:1000],
                    "link":       entry.get("link", ""),
                    "published":  entry.get("published", datetime.now().isoformat()),
                    "category":   category,
                    "source":     entry.get("source", {}).get("title", url),
                    "fetched_at": datetime.now().isoformat(),
                }
            )
        return results

    def format_for_storage(self, article: Dict) -> Tuple[str, Dict]:
        """Convert article dict → (text_for_embedding, metadata_dict)."""
        text = f"Title: {article['title']}\n\n{article['summary']}"
        metadata = {
            "title":      article["title"],
            "source":     article["link"] or article["source"],
            "category":   article["category"],
            "published":  article["published"],
            "fetched_at": article["fetched_at"],
            "type":       "news",
        }
        return text, metadata
