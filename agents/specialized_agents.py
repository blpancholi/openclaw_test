"""
agents/file_agent.py  –  answers questions from the user's local files
agents/sports_agent.py  –  sports news
agents/finance_agent.py  –  finance / market news
agents/tech_agent.py  –  technology news

All four are collected here for brevity; each class stays tiny
because the heavy lifting lives in BaseAgent + OpenClawRunner.
"""

from agents.base_agent import BaseAgent


class FileAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            collection_key="files",
            agent_name="File Assistant",
            openclaw_agent_id="file_agent",   # matches key in ~/.openclaw/config.json
            system_prompt=(
                "You are a helpful assistant that answers questions based on "
                "the user's personal documents (PDFs, Word docs, spreadsheets, etc.). "
                "Always cite the document name and section when possible. "
                "Be precise and factual."
            ),
        )


class SportsAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            collection_key="sports",
            agent_name="Sports News Assistant",
            openclaw_agent_id="sports_agent",
            system_prompt=(
                "You are a knowledgeable sports news assistant. "
                "Provide updates about matches, scores, player transfers, "
                "and upcoming tournaments. Always mention the source date when available."
            ),
        )


class FinanceAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            collection_key="finance",
            agent_name="Finance News Assistant",
            openclaw_agent_id="finance_agent",
            system_prompt=(
                "You are a financial news assistant. "
                "Help users understand market trends, stock movements, "
                "and economic news. Always add a disclaimer: "
                "this is informational only and not financial advice."
            ),
        )


class TechAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            collection_key="technology",
            agent_name="Technology News Assistant",
            openclaw_agent_id="tech_agent",
            system_prompt=(
                "You are a technology news assistant. "
                "Provide updates about AI breakthroughs, software releases, "
                "hardware announcements, and startup news. "
                "Help users stay informed about the latest developments in tech."
            ),
        )
