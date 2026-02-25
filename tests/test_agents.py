"""
tests/test_agents.py
Tests for BaseAgent + four specialized agents.
OpenClaw runner and Ollama calls are mocked throughout.
"""

import pytest
from unittest.mock import MagicMock, patch

from agents.specialized_agents import FileAgent, SportsAgent, FinanceAgent, TechAgent
from vector_store.chroma_manager import ChromaManager


# ── Shared mock fixture ───────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_runner(monkeypatch):
    """Replace OpenClawRunner.run so no subprocess / HTTP calls are made."""
    mock = MagicMock(return_value="Mocked agent response.")
    monkeypatch.setattr(
        "agents.base_agent.OpenClawRunner.run",
        mock,
    )
    return mock


# ── Initialization ────────────────────────────────────────────────────────────

def test_file_agent_collection():
    assert FileAgent().collection_key == "files"

def test_sports_agent_collection():
    assert SportsAgent().collection_key == "sports"

def test_finance_agent_collection():
    assert FinanceAgent().collection_key == "finance"

def test_tech_agent_collection():
    assert TechAgent().collection_key == "technology"

def test_openclaw_agent_ids():
    mapping = {
        FileAgent:    "file_agent",
        SportsAgent:  "sports_agent",
        FinanceAgent: "finance_agent",
        TechAgent:    "tech_agent",
    }
    for AgentClass, expected_id in mapping.items():
        assert AgentClass().openclaw_agent_id == expected_id


# ── chat() ────────────────────────────────────────────────────────────────────

def test_chat_returns_string(mock_runner):
    agent = FileAgent()
    reply = agent.chat("What files do I have?")
    assert isinstance(reply, str)
    assert len(reply) > 0


def test_chat_calls_runner_with_agent_id(mock_runner):
    agent = SportsAgent()
    agent.chat("Latest cricket scores?")
    call_kwargs = mock_runner.call_args
    assert call_kwargs[1]["agent_name"] == "sports_agent"


def test_chat_injects_rag_context_in_prompt(mock_runner):
    """The prompt passed to runner should contain retrieved context."""
    chroma = ChromaManager()
    chroma.add_document(
        "finance",
        "RBI raised interest rates by 25 basis points in Q1.",
        {"source": "pytest_finance_context", "type": "test"},
        "pytest_finance_context",
    )
    agent = FinanceAgent()
    agent.chat("What did RBI do recently?")

    prompt_sent = mock_runner.call_args[1]["prompt"]
    assert "RETRIEVED CONTEXT" in prompt_sent


# ── Conversation history ──────────────────────────────────────────────────────

def test_history_accumulates(mock_runner):
    agent = FileAgent()
    agent.chat("First question")
    agent.chat("Second question")
    assert len(agent.history) == 4   # 2 user + 2 assistant


def test_clear_history(mock_runner):
    agent = FileAgent()
    agent.chat("Some question")
    assert len(agent.history) > 0
    agent.clear_history()
    assert agent.history == []


def test_history_capped_at_12(mock_runner):
    agent = TechAgent()
    for i in range(10):
        agent.chat(f"Question {i}")
    assert len(agent.history) <= 12


# ── stats() ───────────────────────────────────────────────────────────────────

def test_stats_structure(mock_runner):
    stats = FileAgent().stats()
    assert "agent"      in stats
    assert "collection" in stats
    assert "documents"  in stats
    assert isinstance(stats["documents"], int)
