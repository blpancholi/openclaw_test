# 🤖 Personal AI Assistant
**OpenClaw · Ollama (Llama 3B) · ChromaDB · Python**

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     Personal AI Assistant                        │
├─────────────────┬────────────────────┬───────────────────────────┤
│  Downloads      │  Daily News        │  CLI / main.py            │
│  Folder Watcher │  Scheduler (RSS)   │                           │
│  (watchdog)     │  (schedule)        │  ┌──────┬──────┬────────┐ │
│       │         │        │           │  │File  │Sport │Finance │ │
│       ▼         │        ▼           │  │Agent │Agent │Agent   │ │
│  FileParser     │   NewsFetcher      │  └──────┴──────┴────────┘ │
│       │         │        │           │        │                  │
│       └────────►│◄───────┘           │   OpenClawRunner          │
│                 ▼                    │   (openclaw run --agent)  │
│          ChromaDB (4 collections)    │        │                  │
│          files / sports /            │        ▼                  │
│          finance / technology        │   Ollama → Llama 3B       │
└──────────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Setup

### Step 1 — Install OpenClaw

```bash
curl -fsSL https://openclaw.ai/install.sh | bash
openclaw onboard          # Interactive first-run wizard
```

### Step 2 — Ensure Ollama + Llama 3B is running

```bash
# If Ollama is in Docker:
docker start <ollama_container>
docker exec -it ollama_test ollama pull llama3.2:3b

# Verify
curl http://localhost:11434/api/tags
```

### Step 3 — Clone / create the project

```bash
mkdir personal-assistant && cd personal-assistant
python -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 4 — Configure OpenClaw for Ollama

```bash
python -m openclaw.config_generator
```

This writes `~/.openclaw/config.json` with:
- Ollama provider wired to `http://localhost:11434/v1`
- `llama3.2:3b` registered as the model
- Four named agents: `file_agent`, `sports_agent`, `finance_agent`, `tech_agent`

**Generated `~/.openclaw/config.json`:**
```json
{
  "models": {
    "providers": {
      "ollama": {
        "baseUrl": "http://localhost:11434/v1",
        "apiKey": "ollama-local",
        "api": "openai-completions",
        "models": [{
          "id": "llama3.2:3b",
          "name": "llama3.2:3b",
          "reasoning": false,
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 131072,
          "maxTokens": 8192
        }]
      }
    }
  },
  "agents": {
    "defaults": {
      "model": { "primary": "ollama/llama3.2:3b" },
      "workspace": "~/.openclaw/workspace",
      "maxConcurrent": 4,
      "subagents": { "maxConcurrent": 8 }
    },
    "file_agent":    { "systemPrompt": "...", ... },
    "sports_agent":  { "systemPrompt": "...", ... },
    "finance_agent": { "systemPrompt": "...", ... },
    "tech_agent":    { "systemPrompt": "...", ... }
  },
  "tools": {
    "web": { "search": { "enabled": false }, "fetch": { "enabled": true } }
  }
}
```

### Step 5 — Run the assistant

```bash
python main.py
```

On first launch it will:
1. Write OpenClaw config
2. Scan and index existing files in `~/Downloads`
3. Fetch today's sports/finance/tech news
4. Open the interactive menu

### Step 6 — Run tests

```bash
pytest tests/ -v                          # all tests
pytest tests/test_openclaw.py -v          # OpenClaw config + runner
pytest tests/test_vector_store.py -v      # ChromaDB
pytest tests/test_parsers.py -v           # file parsers + news
pytest tests/test_agents.py -v            # agents
pytest tests/test_integration.py -v       # end-to-end

# With coverage
pip install pytest-cov
pytest tests/ --cov=. --cov-report=term-missing
```

---

## How OpenClaw is used

| Where | What |
|---|---|
| `openclaw/config_generator.py` | Generates `~/.openclaw/config.json` with all four agents + Ollama provider |
| `openclaw/agent_runner.py` | Calls `openclaw run --agent <name> --input <file>` for inference |
| `agents/base_agent.py` | Retrieves RAG context from ChromaDB, builds enriched prompt, calls `OpenClawRunner.run()` |
| **Fallback** | If OpenClaw is not installed, `OpenClawRunner` falls back to direct Ollama HTTP |

---

## Project structure

```
personal-assistant/
├── config.py                        # All settings
├── main.py                          # CLI entry point
├── requirements.txt
├── pytest.ini
├── openclaw/
│   ├── config_generator.py          # Writes ~/.openclaw/config.json
│   └── agent_runner.py              # Calls `openclaw run`; falls back to Ollama
├── vector_store/
│   └── chroma_manager.py            # 4 ChromaDB collections, chunking, search
├── parsers/
│   ├── file_parser.py               # PDF, DOCX, TXT, CSV, XLSX, PPTX, JSON, MD
│   └── news_fetcher.py              # RSS-based news (sports/finance/tech)
├── agents/
│   ├── base_agent.py                # RAG pipeline + OpenClawRunner
│   └── specialized_agents.py        # FileAgent, SportsAgent, FinanceAgent, TechAgent
├── watchers/
│   └── folder_watcher.py            # ~/Downloads monitor (watchdog)
├── schedulers/
│   └── news_scheduler.py            # Daily 07:00 AM RSS fetch
└── tests/
    ├── test_openclaw.py             # Config generation + runner (mocked)
    ├── test_vector_store.py         # ChromaDB operations
    ├── test_parsers.py              # File + news parsers
    ├── test_agents.py               # Agent logic (mocked runner)
    └── test_integration.py          # Full end-to-end pipelines
```

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2:3b` | Model to use |

---

## Test use cases

| # | Scenario | How to test |
|---|---|---|
| 1 | Add PDF to Downloads | Copy any PDF to `~/Downloads` → auto-indexed in seconds |
| 2 | Query your documents | Agent 1 → "What does my resume say about skills?" |
| 3 | Sports news | Agent 2 → "Latest cricket match result?" |
| 4 | Finance news | Agent 3 → "How is Nifty performing today?" |
| 5 | Tech news | Agent 4 → "Any new AI model releases?" |
| 6 | Multi-turn chat | Ask follow-up questions — context is maintained |
| 7 | Duplicate file check | Add same file twice → indexed only once |
| 8 | Large file chunking | Add 100-page PDF → split into chunks, all searchable |
| 9 | News dedup | Run fetch twice → no duplicate articles stored |
| 10 | OpenClaw fallback | Rename/uninstall openclaw binary → Ollama called directly |
