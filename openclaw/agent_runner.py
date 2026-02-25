"""
openclaw/agent_runner.py
─────────────────────────
Hybrid approach:
  - OpenClaw is used for agent REGISTRATION and IDENTITY
    (config.json, agents add, SOUL.md)
  - Ollama is called DIRECTLY for inference via HTTP
    (avoids OpenClaw spawning a second model process which doubles RAM usage)

Why direct Ollama for inference?
  When `openclaw agent --agent X --message Y` is called, OpenClaw spawns
  its own model process alongside the already-running one, consuming double
  the RAM. On 16GB Macs this pushes llama3.2:3b over the 15.5GB threshold.
  Direct Ollama HTTP reuses the already-loaded model with no overhead.

To re-enable OpenClaw inference (e.g. on a machine with 32GB+):
  Set USE_OPENCLAW_INFERENCE = True in config.py
"""

import json
import os
import subprocess
import logging
import requests
from typing import Optional

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OPENCLAW_CONFIG, USE_OPENCLAW_INFERENCE

logger = logging.getLogger(__name__)


def _openclaw_available() -> bool:
    try:
        r = subprocess.run(
            ["openclaw", "--version"], capture_output=True, text=True, timeout=5
        )
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _openclaw_configured() -> bool:
    return OPENCLAW_CONFIG.exists()


def _openclaw_env() -> dict:
    env = os.environ.copy()
    env.setdefault("OLLAMA_API_KEY", "ollama-local")
    return env


class OpenClawRunner:
    def __init__(self):
        self.openclaw_available = _openclaw_available() and _openclaw_configured()
        # Inference mode: direct Ollama by default (avoids double RAM usage)
        self.use_openclaw_inference = USE_OPENCLAW_INFERENCE and self.openclaw_available

        if self.openclaw_available:
            if self.use_openclaw_inference:
                logger.info("✅ OpenClaw: routing + inference via openclaw agent")
            else:
                logger.info(
                    "✅ OpenClaw: routing only — inference via direct Ollama HTTP "
                    "(set USE_OPENCLAW_INFERENCE=True in config.py to change)"
                )
        else:
            logger.warning("⚠️  OpenClaw not found — using direct Ollama HTTP")

    def run(
        self,
        agent_name: str,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Parameters
        ----------
        agent_name   : e.g. "finance_agent" — used as label; routing goes to Ollama
        prompt       : full RAG-enriched prompt from base_agent.py
        system_prompt: injected as system message in direct Ollama calls
        """
        if self.use_openclaw_inference:
            return self._run_via_openclaw(agent_name, prompt)
        # Default: direct Ollama (fast, no double-load RAM issue)
        return self._run_via_ollama(prompt, system_prompt or "")

    # ── OpenClaw inference path (optional, needs 32GB+) ──────────────────────

    def _run_via_openclaw(self, agent_name: str, prompt: str) -> str:
        try:
            cmd = [
                "openclaw", "agent",
                "--agent", agent_name,
                "--message", prompt,
            ]
            logger.debug(f"OpenClaw cmd: openclaw agent --agent {agent_name} --message <prompt>")

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=180,
                env=_openclaw_env(),
            )
            stdout = result.stdout.strip()
            stderr = result.stderr.strip()

            if result.returncode != 0:
                logger.error(f"OpenClaw error (rc={result.returncode}): {stderr}")
                logger.info("Falling back to direct Ollama...")
                return self._run_via_ollama(prompt, "")

            if not stdout:
                logger.warning("OpenClaw empty response — falling back to Ollama")
                return self._run_via_ollama(prompt, "")

            try:
                data = json.loads(stdout)
                return (
                    data.get("response")
                    or data.get("content")
                    or data.get("text")
                    or data.get("message")
                    or stdout
                )
            except json.JSONDecodeError:
                return stdout

        except subprocess.TimeoutExpired:
            logger.error("OpenClaw timed out — falling back to Ollama")
            return self._run_via_ollama(prompt, "")
        except FileNotFoundError:
            logger.error("openclaw binary not found — falling back to Ollama")
            return self._run_via_ollama(prompt, "")

    # ── Direct Ollama (default inference path) ────────────────────────────────

    def _run_via_ollama(self, prompt: str, system_prompt: str) -> str:
        """
        Calls Ollama HTTP API directly.
        Reuses the already-loaded model — no extra RAM consumption.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_ctx": 4096,
            },
        }
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json=payload,
                timeout=300,  # 5 min — file agent prompts can be large
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except requests.exceptions.HTTPError as e:
            logger.error(f"Ollama API error {e.response.status_code}: {e.response.text}")
            raise
        except requests.exceptions.ConnectionError:
            logger.error(f"Cannot reach Ollama at {OLLAMA_BASE_URL} — is Docker running?")
            raise

    # ── Utility ───────────────────────────────────────────────────────────────

    def status(self) -> dict:
        return {
            "openclaw_available": self.openclaw_available,
            "openclaw_configured": _openclaw_configured(),
            "inference_mode": "openclaw" if self.use_openclaw_inference else "ollama-direct",
            "model": OLLAMA_MODEL,
        }