#!/usr/bin/env python3
"""
main.py  –  Personal AI Assistant CLI
─────────────────────────────────────
Start-up sequence
  1. Verify / write OpenClaw config
  2. Start Downloads folder watcher (also indexes existing files)
  3. Start daily news scheduler (runs an immediate fetch on first launch)
  4. Open interactive menu

OpenClaw agents are used for inference; ChromaDB for vector storage.
"""

import logging
import signal
import sys

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from agents.specialized_agents import FileAgent, FinanceAgent, SportsAgent, TechAgent
from openclaw.config_generator import build_openclaw_config, write_config
from openclaw.agent_runner import OpenClawRunner
from schedulers.news_scheduler import NewsScheduler
from vector_store.chroma_manager import ChromaManager
from watchers.folder_watcher import FolderWatcher

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("assistant.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
console = Console()

# ── Agent menu map ───────────────────────────────────────────────────────────
AGENT_MAP = {
    "1": ("📁  File Agent",     FileAgent),
    "2": ("⚽  Sports Agent",   SportsAgent),
    "3": ("💹  Finance Agent",  FinanceAgent),
    "4": ("💻  Tech Agent",     TechAgent),
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def show_stats():
    chroma = ChromaManager()
    stats  = chroma.get_stats()
    runner = OpenClawRunner()
    t = Table(title="📊  Vector DB  +  Runner Status", show_lines=True)
    t.add_column("Collection", style="cyan")
    t.add_column("Documents",  style="green")
    for k, v in stats.items():
        t.add_row(k, str(v))
    console.print(t)
    mode = runner.status()
    console.print(
        f"[bold]Runner mode:[/bold] [yellow]{mode['mode']}[/yellow]  "
        f"([bold]model:[/bold] {mode['model']})"
    )


def chat_loop(label: str, agent):
    console.print(
        Panel(
            f"[bold]{label}[/bold]\n"
            "Type your question.  "
            "[dim]'exit'[/dim] → main menu  |  [dim]'clear'[/dim] → reset history  |  "
            "[dim]'stats'[/dim] → collection info",
            style="cyan",
        )
    )
    while True:
        query = Prompt.ask("\n[bold blue]You[/bold blue]").strip()
        if not query:
            continue
        if query.lower() == "exit":
            break
        if query.lower() == "clear":
            agent.clear_history()
            console.print("[yellow]Conversation history cleared.[/yellow]")
            continue
        if query.lower() == "stats":
            s = agent.stats()
            console.print(s)
            continue

        console.print(f"\n[bold green]{label}[/bold green]:")
        with console.status("[dim]Thinking…[/dim]"):
            reply = agent.chat(query)
        console.print(reply)


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    console.print(Panel("🤖  Personal AI Assistant  (OpenClaw + Ollama + ChromaDB)", style="bold magenta"))

    # ── 1. OpenClaw config ───────────────────────────────────────────────────
    console.print("[yellow]Ensuring OpenClaw config …[/yellow]")
    try:
        cfg = build_openclaw_config()
        write_config(cfg)
        console.print("[green]✅  OpenClaw config ready.[/green]")
    except Exception as exc:
        console.print(f"[red]⚠️  OpenClaw config warning: {exc}[/red]")

    runner_status = OpenClawRunner().status()
    console.print(
        f"[dim]Runner mode:[/dim] [bold]{runner_status['inference_mode']}[/bold]  "
        f"[dim]model:[/dim] {runner_status['model']}"
    )

    # ── 2. Folder watcher ────────────────────────────────────────────────────
    console.print("[yellow]Starting Downloads watcher …[/yellow]")
    watcher = FolderWatcher()
    watcher.index_existing()
    watcher.start()
    console.print("[green]✅  Folder watcher active.[/green]")

    # ── 3. News scheduler ────────────────────────────────────────────────────
    console.print("[yellow]Starting news scheduler (immediate first fetch) …[/yellow]")
    scheduler = NewsScheduler()
    scheduler.start(run_immediately=True)
    console.print("[green]✅  News scheduler active (daily 07:00 AM).[/green]")

    # ── 4. Graceful shutdown handler ─────────────────────────────────────────
    def _shutdown(sig, frame):
        console.print("\n[red]Shutting down …[/red]")
        watcher.stop()
        scheduler.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # ── 5. Main menu loop ────────────────────────────────────────────────────
    while True:
        console.print("\n[bold]── Main Menu ──────────────────[/bold]")
        for k, (label, _) in AGENT_MAP.items():
            console.print(f"  {k}. {label}")
        console.print("  5. 📊  View Stats")
        console.print("  6. 🔄  Fetch News Now")
        console.print("  0. 🚪  Exit")

        choice = Prompt.ask("Select", choices=["0","1","2","3","4","5","6"])

        if choice == "0":
            _shutdown(None, None)
        elif choice == "5":
            show_stats()
        elif choice == "6":
            with console.status("Fetching all news …"):
                summary = scheduler.fetch_all()
            console.print(summary)
        else:
            label, AgentClass = AGENT_MAP[choice]
            chat_loop(label, AgentClass())


if __name__ == "__main__":
    main()
