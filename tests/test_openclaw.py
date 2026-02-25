"""
tests/test_openclaw.py
Tests for OpenClaw config generation and agent runner (with mocked subprocess).
"""

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from openclaw.config_generator import build_openclaw_config
from openclaw.agent_runner import OpenClawRunner
from config import OLLAMA_MODEL, OLLAMA_BASE_URL


# ── Config generation ─────────────────────────────────────────────────────────

def test_config_has_required_top_level_keys():
    cfg = build_openclaw_config()
    assert "models"  in cfg
    assert "agents"  in cfg
    assert "tools"   in cfg


def test_config_ollama_provider_correct():
    cfg = build_openclaw_config()
    provider = cfg["models"]["providers"]["ollama"]
    assert provider["baseUrl"] == f"{OLLAMA_BASE_URL}/v1"
    assert provider["api"] == "openai-completions"
    assert len(provider["models"]) == 1
    assert provider["models"][0]["id"] == OLLAMA_MODEL


def test_config_primary_model_matches_ollama_model():
    cfg = build_openclaw_config()
    primary = cfg["agents"]["defaults"]["model"]["primary"]
    assert primary == f"ollama/{OLLAMA_MODEL}"


def test_config_all_four_agents_defined():
    cfg = build_openclaw_config()
    for agent_key in ("file_agent", "sports_agent", "finance_agent", "tech_agent"):
        assert agent_key in cfg["agents"], f"Missing agent: {agent_key}"


def test_config_agents_have_system_prompts():
    cfg = build_openclaw_config()
    for key in ("file_agent", "sports_agent", "finance_agent", "tech_agent"):
        assert "systemPrompt" in cfg["agents"][key], f"No systemPrompt for {key}"


def test_config_model_cost_is_zero():
    cfg = build_openclaw_config()
    cost = cfg["models"]["providers"]["ollama"]["models"][0]["cost"]
    assert all(v == 0 for v in cost.values())


def test_config_tools_web_fetch_enabled():
    cfg = build_openclaw_config()
    assert cfg["tools"]["web"]["fetch"]["enabled"] is True


def test_config_web_search_disabled_by_default():
    cfg = build_openclaw_config()
    assert cfg["tools"]["web"]["search"]["enabled"] is False


def test_write_config_creates_file(tmp_path, monkeypatch):
    """write_config should create ~/.openclaw/config.json."""
    from openclaw import config_generator as cg
    fake_dir    = tmp_path / ".openclaw"
    fake_ws     = fake_dir / "workspace"
    fake_config = fake_dir / "config.json"

    monkeypatch.setattr(cg, "OPENCLAW_DIR",       fake_dir)
    monkeypatch.setattr(cg, "OPENCLAW_CONFIG",     fake_config)
    monkeypatch.setattr(cg, "OPENCLAW_WORKSPACE",  fake_ws)

    cfg = build_openclaw_config()
    cg.write_config(cfg)

    assert fake_config.exists()
    loaded = json.loads(fake_config.read_text())
    assert "models" in loaded
    # sub-workspaces should be created
    for sub in ("file_agent", "sports_agent", "finance_agent", "tech_agent"):
        assert (fake_ws / sub).exists()


# ── Agent runner ──────────────────────────────────────────────────────────────

@patch("openclaw.agent_runner._openclaw_available", return_value=False)
@patch("openclaw.agent_runner._openclaw_configured", return_value=False)
def test_runner_falls_back_to_ollama_when_not_installed(mock_cfg, mock_avail):
    runner = OpenClawRunner()
    assert runner.use_openclaw is False
    assert runner.status()["mode"] == "ollama-direct"


@patch("openclaw.agent_runner._openclaw_available", return_value=True)
@patch("openclaw.agent_runner._openclaw_configured", return_value=True)
def test_runner_uses_openclaw_when_available(mock_cfg, mock_avail):
    runner = OpenClawRunner()
    assert runner.use_openclaw is True
    assert runner.status()["mode"] == "openclaw"


@patch("openclaw.agent_runner._openclaw_available", return_value=True)
@patch("openclaw.agent_runner._openclaw_configured", return_value=True)
@patch("subprocess.run")
def test_runner_openclaw_parses_json_response(mock_sub, mock_cfg, mock_avail):
    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = json.dumps({"response": "Here is the answer from OpenClaw."})
    mock_sub.return_value = mock_result

    runner = OpenClawRunner()
    reply  = runner.run("file_agent", "What is in my documents?")
    assert "Here is the answer from OpenClaw." in reply


@patch("openclaw.agent_runner._openclaw_available", return_value=True)
@patch("openclaw.agent_runner._openclaw_configured", return_value=True)
@patch("subprocess.run")
@patch("requests.post")
def test_runner_falls_back_on_openclaw_error(mock_post, mock_sub, mock_cfg, mock_avail):
    """If openclaw run returns non-zero exit, fall back to direct Ollama."""
    mock_sub.return_value = MagicMock(returncode=1, stderr="error", stdout="")

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"message": {"content": "Ollama fallback reply"}}
    mock_resp.raise_for_status = MagicMock()
    mock_post.return_value = mock_resp

    runner = OpenClawRunner()
    reply  = runner.run("file_agent", "Tell me something")
    assert "Ollama fallback reply" in reply


@patch("openclaw.agent_runner._openclaw_available", return_value=False)
@patch("openclaw.agent_runner._openclaw_configured", return_value=False)
@patch("requests.post")
def test_ollama_fallback_called_correctly(mock_post, mock_cfg, mock_avail):
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"message": {"content": "Direct Ollama answer"}}
    mock_resp.raise_for_status = MagicMock()
    mock_post.return_value = mock_resp

    runner = OpenClawRunner()
    reply  = runner.run("sports_agent", "Latest match scores?", system_prompt="You are a sports agent.")
    assert "Direct Ollama answer" in reply
    # Verify the right endpoint was called
    call_url = mock_post.call_args[0][0]
    assert "/api/chat" in call_url
