"""
tests/test_vector_store.py
Tests for ChromaDB collections: add, search, dedup, chunking, stats.
"""

import pytest
from vector_store.chroma_manager import ChromaManager


@pytest.fixture(scope="module")
def chroma():
    return ChromaManager()


# ── Collection initialisation ─────────────────────────────────────────────────

def test_all_collections_exist(chroma):
    stats = chroma.get_stats()
    for key in ("files", "sports", "finance", "technology"):
        assert key in stats, f"Missing collection: {key}"


# ── Add + Search round-trip ───────────────────────────────────────────────────

def test_add_and_search(chroma):
    text = "Python is a high-level programming language known for readability."
    meta = {"source": "pytest_add_search", "type": "test", "filename": "test.txt"}
    chroma.add_document("files", text, meta, "pytest_add_search")

    results = chroma.search("files", "Python programming language", top_k=3)
    assert len(results) > 0
    assert any("Python" in r["content"] for r in results)


def test_relevance_scores_in_range(chroma):
    chroma.add_document(
        "sports",
        "India defeated Australia in the cricket final by 5 wickets.",
        {"source": "pytest_cricket", "type": "test"},
        "pytest_cricket",
    )
    results = chroma.search("sports", "cricket India Australia", top_k=3)
    for r in results:
        assert 0.0 <= r["relevance_score"] <= 1.0, f"Score out of range: {r['relevance_score']}"


# ── Duplicate detection ───────────────────────────────────────────────────────

def test_document_exists_after_insert(chroma):
    src = "pytest_dup_check"
    chroma.add_document(
        "files",
        "Duplicate detection test content.",
        {"source": src, "type": "test"},
        src,
    )
    assert chroma.document_exists("files", src) is True


def test_nonexistent_source_returns_false(chroma):
    assert chroma.document_exists("files", "source_that_will_never_exist_xyz123") is False


# ── Chunking ──────────────────────────────────────────────────────────────────

def test_large_document_is_chunked(chroma):
    big_text = " ".join(["word"] * 2000)
    count = chroma.add_document(
        "technology",
        big_text,
        {"source": "pytest_large_doc", "type": "test"},
        "pytest_large_doc",
    )
    assert count > 1, "Expected multiple chunks for a 2000-word document"


# ── Stats ─────────────────────────────────────────────────────────────────────

def test_stats_returns_non_negative(chroma):
    stats = chroma.get_stats()
    for key, count in stats.items():
        assert count >= 0, f"Negative count for {key}"


# ── Multi-collection isolation ────────────────────────────────────────────────

def test_collections_are_isolated(chroma):
    """A document added to 'finance' should NOT appear in 'sports'."""
    chroma.add_document(
        "finance",
        "The Sensex rose 500 points on strong quarterly earnings.",
        {"source": "pytest_isolation_finance", "type": "test"},
        "pytest_isolation_finance",
    )
    finance_results = chroma.search("finance", "Sensex earnings", top_k=3)
    sports_results  = chroma.search("sports",  "Sensex earnings", top_k=3)

    finance_sources = [r["metadata"].get("source", "") for r in finance_results]
    sports_sources  = [r["metadata"].get("source", "") for r in sports_results]

    assert "pytest_isolation_finance" in finance_sources
    assert "pytest_isolation_finance" not in sports_sources
