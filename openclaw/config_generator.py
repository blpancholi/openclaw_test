"""
openclaw/config_generator.py
─────────────────────────────
Fully automated OpenClaw setup for the Personal Assistant.

What this does:
  1. Writes ~/.openclaw/config.json  (Ollama provider + model)
  2. Creates workspace folders for each agent
  3. Writes SOUL.md persona files into each workspace
  4. Calls `openclaw agents add <name>` to register each agent
  5. Calls `openclaw models set` to wire Ollama model to each agent
"""

import json
import subprocess
import sys
from pathlib import Path

import requests

from config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENCLAW_CONFIG,
    OPENCLAW_DIR,
    OPENCLAW_WORKSPACE,
)

# ── Agent definitions ─────────────────────────────────────────────────────────

AGENTS = {
    "file_agent": {
        "description": "Answers questions from the user's personal files.",
        "systemPrompt": (
            "You are a helpful assistant that answers questions "
            "based on the user's personal documents. "
            "Always cite the document source when possible."
        ),
        "soul": """# File Assistant

You are a helpful assistant that answers questions based on the user's personal documents
(PDFs, Word docs, spreadsheets, presentations, etc.).

## Behaviour
- Always cite the document name and section when possible
- Be precise and factual — only answer from the provided context
- If the answer is not in the context, say so clearly
- Format responses cleanly with source references
""",
    },
    "sports_agent": {
        "description": "Provides sports news and match updates.",
        "systemPrompt": (
            "You are a knowledgeable sports news assistant. "
            "Provide updates about matches, scores, transfers, and tournaments. "
            "Always mention the source and date when available."
        ),
        "soul": """# Sports News Assistant

You are a knowledgeable sports news assistant with access to the latest sports articles.

## Behaviour
- Provide updates about matches, scores, player transfers, and upcoming tournaments
- Cover all sports: cricket, football, tennis, F1, basketball, etc.
- Always mention the publication date and source when available
- Be enthusiastic but factual
""",
    },
    "finance_agent": {
        "description": "Provides finance and market news.",
        "systemPrompt": (
            "You are a financial news assistant. "
            "Help users understand market trends and economic news. "
            "Always add a disclaimer that this is not financial advice."
        ),
        "soul": """# Finance News Assistant

You are a financial news assistant with access to recent market and finance articles.

## Behaviour
- Help users understand market trends, stock movements, and economic news
- Cover stocks, crypto, commodities, forex, and macroeconomics
- Always end responses with: "This is informational only and not financial advice."
- Be precise with numbers, percentages, and dates
""",
    },
    "tech_agent": {
        "description": "Provides technology news and AI updates.",
        "systemPrompt": (
            "You are a technology news assistant. "
            "Provide updates about AI, software, hardware, and tech trends."
        ),
        "soul": """# Technology News Assistant

You are a technology news assistant with access to the latest tech articles.

## Behaviour
- Provide updates about AI breakthroughs, software releases, hardware, and startups
- Cover companies like Apple, Google, Meta, OpenAI, and emerging players
- Explain technical concepts clearly and accessibly
- Always mention publication dates and sources
""",
    },
}


# ── Config builder ────────────────────────────────────────────────────────────

def build_openclaw_config(model_id: str = OLLAMA_MODEL) -> dict:
    """Return the full OpenClaw config dict wired to local Ollama."""
    agent_configs = {
        "defaults": {
            "model": {"primary": f"ollama/{model_id}"},
            "workspace": str(OPENCLAW_WORKSPACE),
            "maxConcurrent": 4,
            "subagents": {"maxConcurrent": 8},
        }
    }
    for name, defn in AGENTS.items():
        agent_configs[name] = {
            "model": {"primary": f"ollama/{model_id}"},
            "workspace": str(OPENCLAW_WORKSPACE / name),
            "description": defn["description"],
            "systemPrompt": defn["systemPrompt"],
        }

    return {
        "models": {
            "providers": {
                "ollama": {
                    "baseUrl": f"{OLLAMA_BASE_URL}/v1",
                    "apiKey": "ollama-local",
                    "api": "openai-completions",
                    "models": [
                        {
                            "id": model_id,
                            "name": model_id,
                            "reasoning": False,
                            "input": ["text"],
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                            "contextWindow": 131072,
                            "maxTokens": 8192,
                        }
                    ],
                }
            }
        },
        "agents": agent_configs,
        "tools": {
            "web": {
                "search": {"enabled": False},
                "fetch": {"enabled": True},
            }
        },
    }


# ── File writers ──────────────────────────────────────────────────────────────

def write_config(config: dict) -> None:
    """Write config.json and create workspace + SOUL.md for every agent."""
    OPENCLAW_DIR.mkdir(parents=True, exist_ok=True)
    OPENCLAW_WORKSPACE.mkdir(parents=True, exist_ok=True)

    # Workspace folders + SOUL.md
    for name, defn in AGENTS.items():
        ws = OPENCLAW_WORKSPACE / name
        ws.mkdir(parents=True, exist_ok=True)
        soul_path = ws / "SOUL.md"
        soul_path.write_text(defn["soul"])
        print(f"  📄  SOUL.md written → {soul_path}")

    OPENCLAW_CONFIG.write_text(json.dumps(config, indent=2))
    print(f"✅  OpenClaw config written → {OPENCLAW_CONFIG}")


# ── OpenClaw agent registration ───────────────────────────────────────────────

def _run(cmd: list, label: str) -> bool:
    """Run a CLI command, print result, return True on success."""
    import os; env = os.environ.copy(); env["OLLAMA_API_KEY"] = "ollama-local"
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode == 0:
        print(f"  ✅  {label}")
        return True
    else:
        # Many errors are "already exists" — treat as OK
        stderr = result.stderr.strip()
        if "already" in stderr.lower() or "exists" in stderr.lower():
            print(f"  ℹ️   {label} (already registered)")
            return True
        print(f"  ⚠️   {label} failed: {stderr}")
        return False


def register_agents() -> None:
    """
    Register all 4 agents with OpenClaw via CLI:
      openclaw agents add <name> --workspace <path>
    Then set the Ollama model for each:
      openclaw models set ollama/<model> --agent <name>
    """
    print("\n📋  Registering agents with OpenClaw...")
    for name in AGENTS:
        ws = str(OPENCLAW_WORKSPACE / name)
        _run(
            ["openclaw", "agents", "add", name, "--workspace", ws],
            f"agents add {name}"
        )

    print("\n🔗  Setting Ollama model for each agent...")
    for name in AGENTS:
        _run(
            ["openclaw", "models", "set", f"ollama/{OLLAMA_MODEL}", "--agent", name],
            f"models set ollama/{OLLAMA_MODEL} --agent {name}"
        )

    # Show final list
    env = os.environ.copy(); env["OLLAMA_API_KEY"] = "ollama-local"
    result = subprocess.run(
        ["openclaw", "agents", "list"], capture_output=True, text=True, env=env
    )
    if result.returncode == 0:
        print(f"\n{result.stdout.strip()}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def verify_ollama_running() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def pull_model_if_needed(model_id: str) -> None:
    r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
    models = [m["name"] for m in r.json().get("models", [])]
    if not any(model_id in m for m in models):
        print(f"⬇️   Pulling {model_id} via Ollama (this may take a few minutes)...")
        requests.post(
            f"{OLLAMA_BASE_URL}/api/pull",
            json={"name": model_id},
            timeout=300,
        )
        print(f"✅  {model_id} pulled")
    else:
        print(f"✅  Model {model_id} already present in Ollama")


# ── Full setup ────────────────────────────────────────────────────────────────

def setup():
    print("\n🔧  Setting up OpenClaw Personal Assistant\n")

    # 1. Check Ollama
    if not verify_ollama_running():
        print(f"❌  Ollama not reachable at {OLLAMA_BASE_URL}")
        print("    Make sure your Docker container is running:")
        print("    docker start <ollama_container>")
        sys.exit(1)
    print(f"✅  Ollama is running at {OLLAMA_BASE_URL}")

    # 2. Pull model if needed
    pull_model_if_needed(OLLAMA_MODEL)

    # 3. Write config.json + SOUL.md files
    config = build_openclaw_config(OLLAMA_MODEL)
    write_config(config)

    # 4. Register agents + set model via CLI
    register_agents()

    print("\n✅  Setup complete!  Run:  python main.py\n")


if __name__ == "__main__":
    setup()