"""
agents/base_agent.py
────────────────────
RAG agent: retrieve → build prompt → call Ollama via OpenClawRunner
"""

import logging
from typing import Dict, List, Optional

from config import TOP_K_RESULTS
from openclaw.agent_runner import OpenClawRunner
from vector_store.chroma_manager import ChromaManager

logger = logging.getLogger(__name__)

# Max characters of RAG context to include in prompt.
# File chunks can be large — cap prevents timeout on Ollama.
MAX_CONTEXT_CHARS  = 3000   # ~750 tokens of context
MAX_HISTORY_CHARS  = 800    # ~200 tokens of history


class BaseAgent:
    def __init__(
        self,
        collection_key: str,
        agent_name: str,
        openclaw_agent_id: str,
        system_prompt: str,
    ):
        self.collection_key    = collection_key
        self.agent_name        = agent_name
        self.openclaw_agent_id = openclaw_agent_id
        self.system_prompt     = system_prompt
        self.chroma            = ChromaManager()
        self.runner            = OpenClawRunner()
        self.history: List[Dict] = []

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = TOP_K_RESULTS) -> List[Dict]:
        return self.chroma.search(self.collection_key, query, top_k=top_k)

    def _format_context(self, results: List[Dict]) -> str:
        if not results:
            return "No relevant information found in the knowledge base."

        parts = []
        total_chars = 0
        for i, r in enumerate(results, 1):
            meta    = r["metadata"]
            source  = meta.get("title") or meta.get("filename") or meta.get("source", "—")
            score   = r["relevance_score"]
            # Truncate each individual chunk if it's huge
            content = r["content"][:1000]
            chunk   = f"[{i}] Source: {source} | Relevance: {score}\n{content}"

            # Stop adding chunks once we hit the context cap
            if total_chars + len(chunk) > MAX_CONTEXT_CHARS:
                parts.append(f"[...{len(results) - i + 1} more results truncated to stay within context limit]")
                break

            parts.append(chunk)
            total_chars += len(chunk)

        return "\n\n---\n\n".join(parts)

    # ── Chat ──────────────────────────────────────────────────────────────────

    def chat(self, user_query: str, top_k: int = TOP_K_RESULTS) -> str:
        context_hits = self.retrieve(user_query, top_k=top_k)
        context      = self._format_context(context_hits)
        history_text = self._history_text()

        # Log prompt size so you can debug if timeouts recur
        prompt_preview_len = len(self.system_prompt) + len(context) + len(history_text) + len(user_query)
        logger.debug(f"Prompt size estimate: ~{prompt_preview_len} chars")
        if prompt_preview_len > 6000:
            logger.warning(f"Large prompt ({prompt_preview_len} chars) — may be slow")

        rag_prompt = (
            f"SYSTEM INSTRUCTION:\n{self.system_prompt}\n\n"
            f"RETRIEVED CONTEXT:\n{context}\n\n"
            f"CONVERSATION HISTORY:\n{history_text}\n\n"
            f"USER: {user_query}\n\nASSISTANT:"
        )

        response = self.runner.run(
            agent_name=self.openclaw_agent_id,
            prompt=rag_prompt,
            system_prompt=self.system_prompt,
        )

        self.history.append({"role": "user",      "content": user_query})
        self.history.append({"role": "assistant",  "content": response})
        if len(self.history) > 12:
            self.history = self.history[-12:]

        return response

    def _history_text(self) -> str:
        if not self.history:
            return "(none)"
        recent = self.history[-4:]  # last 2 turns only (saves tokens)
        lines  = []
        for m in recent:
            # Truncate long history entries
            content = m["content"][:400] + "..." if len(m["content"]) > 400 else m["content"]
            lines.append(f"{m['role'].upper()}: {content}")
        text = "\n".join(lines)
        # Hard cap on history section
        return text[:MAX_HISTORY_CHARS]

    # ── Utility ───────────────────────────────────────────────────────────────

    def clear_history(self):
        self.history = []

    def stats(self) -> Dict:
        col    = self.chroma.get_collection(self.collection_key)
        status = self.runner.status()
        return {
            "agent":          self.agent_name,
            "collection":     self.collection_key,
            "documents":      col.count() if col else 0,
            "inference_mode": status.get("inference_mode", "ollama-direct"),
        }