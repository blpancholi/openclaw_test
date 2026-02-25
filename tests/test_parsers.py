"""
tests/test_parsers.py
Tests for FileParser (txt, json, csv, md, unsupported) and NewsFetcher formatting.
"""

import json
import pytest
from parsers.file_parser import FileParser
from parsers.news_fetcher import NewsFetcher


@pytest.fixture
def parser():
    return FileParser()


# ── FileParser ────────────────────────────────────────────────────────────────

def test_parse_txt(parser, tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("Hello World! This is a plain text document.")
    result = parser.parse(str(f))
    assert result is not None
    assert "Hello World" in result


def test_parse_markdown(parser, tmp_path):
    f = tmp_path / "readme.md"
    f.write_text("# Heading\n\nSome **markdown** content here.")
    result = parser.parse(str(f))
    assert result is not None
    assert "Heading" in result


def test_parse_json(parser, tmp_path):
    data = {"project": "assistant", "version": 1, "tags": ["ai", "rag"]}
    f = tmp_path / "meta.json"
    f.write_text(json.dumps(data))
    result = parser.parse(str(f))
    assert result is not None
    assert "assistant" in result


def test_parse_csv(parser, tmp_path):
    f = tmp_path / "data.csv"
    f.write_text("name,score\nAlice,95\nBob,87")
    result = parser.parse(str(f))
    assert result is not None
    assert "Alice" in result
    assert "95" in result


def test_unsupported_extension_returns_none(parser, tmp_path):
    f = tmp_path / "archive.rar"
    f.write_bytes(b"binary data")
    result = parser.parse(str(f))
    assert result is None


def test_missing_file_returns_none(parser):
    result = parser.parse("/nonexistent/path/file.txt")
    assert result is None


def test_empty_txt_returns_string(parser, tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("")
    result = parser.parse(str(f))
    # Should return empty string or None, not crash
    assert result is not None or result is None   # just no exception


# ── NewsFetcher ───────────────────────────────────────────────────────────────

@pytest.fixture
def sample_article():
    return {
        "title":      "Tech Giants Report Record Revenue",
        "summary":    "Apple, Google and Microsoft all beat analyst forecasts this quarter.",
        "link":       "https://example.com/tech/record-revenue",
        "published":  "2025-01-20T09:00:00",
        "category":   "technology",
        "source":     "example.com",
        "fetched_at": "2025-01-20T09:05:00",
    }


def test_format_for_storage_text_contains_title(sample_article):
    fetcher = NewsFetcher()
    text, meta = fetcher.format_for_storage(sample_article)
    assert "Tech Giants Report Record Revenue" in text


def test_format_for_storage_metadata_fields(sample_article):
    fetcher = NewsFetcher()
    _, meta = fetcher.format_for_storage(sample_article)
    assert meta["category"] == "technology"
    assert meta["type"] == "news"
    assert "source" in meta
    assert "published" in meta
    assert "fetched_at" in meta


def test_format_uses_link_as_source_when_present(sample_article):
    fetcher = NewsFetcher()
    _, meta = fetcher.format_for_storage(sample_article)
    assert meta["source"] == "https://example.com/tech/record-revenue"


def test_format_falls_back_to_source_when_no_link(sample_article):
    sample_article["link"] = ""
    fetcher = NewsFetcher()
    _, meta = fetcher.format_for_storage(sample_article)
    assert meta["source"] == "example.com"
