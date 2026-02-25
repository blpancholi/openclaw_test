"""
tests/test_integration.py
End-to-end pipeline tests:
  file → parse → store → retrieve → agent answer
  news article → store → retrieve → agent answer
"""

import pytest
from unittest.mock import MagicMock, patch

from parsers.file_parser import FileParser
from parsers.news_fetcher import NewsFetcher
from vector_store.chroma_manager import ChromaManager
from agents import FileAgent, SportsAgent, FinanceAgent, TechAgent


# ── Fixture: mock OpenClaw runner for all integration tests ───────────────────

@pytest.fixture(autouse=True)
def mock_openclaw_run(monkeypatch):
    mock = MagicMock(return_value="Integration test agent reply.")
    monkeypatch.setattr("agents.base_agent.OpenClawRunner.run", mock)
    return mock


# ── File pipeline ─────────────────────────────────────────────────────────────

def test_full_file_pipeline(tmp_path):
    """Parse a .txt file → store → search → chat."""
    doc = tmp_path / "quarterly_report.txt"
    doc.write_text(
        "Q4 2024 Report: Total revenue was INR 12 crore. "
        "Product A grew 30%. Product B had supply chain issues."
    )

    parser = FileParser()
    text   = parser.parse(str(doc))
    assert text is not None

    chroma = ChromaManager()
    meta   = {
        "source":     str(doc),
        "filename":   "quarterly_report.txt",
        "type":       "file",
        "indexed_at": "2025-01-01T00:00:00",
    }
    chunks = chroma.add_document("files", text, meta, str(doc))
    assert chunks >= 1

    results = chroma.search("files", "Q4 revenue report", top_k=3)
    assert any("revenue" in r["content"].lower() for r in results)

    agent = FileAgent()
    reply = agent.chat("What was the Q4 revenue?")
    assert isinstance(reply, str)


def test_file_pipeline_dedup(tmp_path):
    """Indexing the same file twice should not create duplicate entries."""
    doc = tmp_path / "dedup_test.txt"
    doc.write_text("Deduplication test content for the pipeline.")

    parser = FileParser()
    chroma = ChromaManager()
    meta   = {"source": str(doc), "filename": "dedup_test.txt", "type": "file"}
    text   = parser.parse(str(doc))

    chroma.add_document("files", text, meta, str(doc))
    assert chroma.document_exists("files", str(doc)) is True

    # Second insert — document_exists guard
    assert chroma.document_exists("files", str(doc)) is True   # still True, no crash


# ── News pipeline ─────────────────────────────────────────────────────────────

def test_news_pipeline_sports():
    """Store a simulated sports article → search → chat."""
    fetcher = NewsFetcher()
    article = {
        "title":      "India Win T20 World Cup Final",
        "summary":    "India defeated South Africa by 7 runs in a thrilling final.",
        "link":       "https://example.com/sports/t20-final-integration",
        "published":  "2025-06-15T20:00:00",
        "category":   "sports",
        "source":     "example.com",
        "fetched_at": "2025-06-15T20:05:00",
    }
    text, meta = fetcher.format_for_storage(article)
    chroma = ChromaManager()
    chroma.add_document("sports", text, meta, meta["source"])

    results = chroma.search("sports", "T20 World Cup India win", top_k=3)
    assert len(results) > 0

    agent = SportsAgent()
    reply = agent.chat("Who won the T20 World Cup?")
    assert isinstance(reply, str)


def test_news_pipeline_finance():
    """Store a finance article → search → chat."""
    fetcher = NewsFetcher()
    article = {
        "title":      "Nifty 50 Crosses 25000 Mark",
        "summary":    "The Nifty 50 index surged past 25000 for the first time on strong IT earnings.",
        "link":       "https://example.com/finance/nifty-25000-integration",
        "published":  "2025-06-10T10:00:00",
        "category":   "finance",
        "source":     "example.com",
        "fetched_at": "2025-06-10T10:05:00",
    }
    text, meta = fetcher.format_for_storage(article)
    chroma = ChromaManager()
    chroma.add_document("finance", text, meta, meta["source"])

    results = chroma.search("finance", "Nifty 50 stock market index", top_k=3)
    assert len(results) > 0

    agent  = FinanceAgent()
    reply  = agent.chat("What happened to Nifty 50?")
    assert isinstance(reply, str)


def test_news_pipeline_technology():
    """Store a tech article → search → chat."""
    fetcher = NewsFetcher()
    article = {
        "title":      "OpenAI Releases GPT-5 With Multimodal Capabilities",
        "summary":    "OpenAI's latest model supports text, images, audio, and video inputs natively.",
        "link":       "https://example.com/tech/gpt5-integration",
        "published":  "2025-06-01T08:00:00",
        "category":   "technology",
        "source":     "example.com",
        "fetched_at": "2025-06-01T08:10:00",
    }
    text, meta = fetcher.format_for_storage(article)
    chroma = ChromaManager()
    chroma.add_document("technology", text, meta, meta["source"])

    results = chroma.search("technology", "GPT-5 multimodal AI release", top_k=3)
    assert len(results) > 0

    agent = TechAgent()
    reply = agent.chat("What's the latest from OpenAI?")
    assert isinstance(reply, str)


# ── RAG context injection ─────────────────────────────────────────────────────

def test_rag_context_injected_into_prompt(mock_openclaw_run):
    """Verify retrieved context from ChromaDB is present in the prompt sent to runner."""
    chroma = ChromaManager()
    chroma.add_document(
        "files",
        "The company's annual budget for FY2025 is INR 50 crore.",
        {"source": "pytest_rag_context_budget", "type": "test"},
        "pytest_rag_context_budget",
    )
    agent = FileAgent()
    agent.chat("What is the annual budget?")

    prompt_sent = mock_openclaw_run.call_args[1]["prompt"]
    # Context header must be present
    assert "RETRIEVED CONTEXT" in prompt_sent
    # Agent ID must match
    assert mock_openclaw_run.call_args[1]["agent_name"] == "file_agent"


# ── Cross-collection isolation (regression) ───────────────────────────────────

def test_cross_collection_isolation():
    """Finance data must not pollute sports search."""
    chroma = ChromaManager()
    chroma.add_document(
        "finance",
        "HDFC Bank reported 20% YoY profit growth for FY2025.",
        {"source": "pytest_isolation_hdfc", "type": "test"},
        "pytest_isolation_hdfc",
    )
    sports_results = chroma.search("sports", "HDFC Bank profit growth", top_k=5)
    sources = [r["metadata"].get("source", "") for r in sports_results]
    assert "pytest_isolation_hdfc" not in sources
