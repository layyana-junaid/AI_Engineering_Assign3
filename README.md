# Assignment 3: Wandering Kettle Knowledge Assistant (MCP • RAG • ReAct)

A café knowledge assistant built on MCP (Model Context Protocol), RAG (retrieval-augmented generation) and a hand-written ReAct agent. It runs fully locally: ChromaDB for vectors, Ollama for the LLM, no API keys.

The starting code comes from [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch). All new or changed code is marked `[ASSIGNMENT]` or lives in `assignment/`.

## What was done

| File | Work |
|---|---|
| `src/server/indexer.py` | **Retrieval improvement:** `chunk_document()` splits each café document into sections (one per ALL-CAPS heading). A second collection, `documents_chunks`, stores these chunks with metadata: `source`, `section`, `chunk_index`, `topic`. |
| `src/server/main.py` | `search` queries the chunk collection and cites `file > section`. `RAG_SEARCH_MODE=file` restores the original one-vector-per-file search. Validates `query` and `top_k`, and clamps `top_k` to the collection size. |
| `assignment/part_a_retrieval_eval.py` | Part A: relevance tests, baseline (whole files) vs. chunked comparison, effect of top-K, and semantic vs. keyword search. |
| `assignment/part_b_mcp_trace.py` | Part B: raw JSON-RPC trace of `initialize` → `tools/list` → `tools/call` (three tools plus an error case). |
| `assignment/part_c_llm_rag.py` | Part C: LLM + MCP + RAG on several questions, a step-by-step print-out of each stage, and safeguards against made-up answers. |
| `assignment/part_d_react_agent.py` | Part D: hand-written ReAct loop with validation, error handling, a step limit, repeat detection, answer checks and a JSON trace. |
| `assignment/common.py` | Shared MCP session setup and conversion of MCP tool schemas to the Ollama format. |

## Setup (Windows, without Docker)

```powershell
# 1. Python 3.11 or 3.12 and uv
py -3.12 -m pip install uv
py -3.12 -m uv sync --python 3.12            # creates .venv and installs dependencies

# 2. Ollama (local LLM, no API key)
winget install Ollama.Ollama
ollama pull qwen3:1.7b                       # default; set OLLAMA_MODEL to try another

# 3. Build the vector DB (whole files + section chunks)
py -3.12 -m uv run python -m server.indexer
```

With Docker: `docker compose up -d`, then prefix the commands below with `docker compose exec app`.

## Running each part

```powershell
# Part A: RAG pipeline
uv run python steps/01_chromadb.py
uv run python assignment/part_a_retrieval_eval.py          # -> assignment/outputs/part_a_results.md

# Part B: MCP
uv run python steps/02_mcp_raw.py                           # raw JSON-RPC (starter)
uv run python steps/03_mcp_sdk.py                           # official SDK (starter)
uv run python assignment/part_b_mcp_trace.py                # -> assignment/outputs/part_b_mcp_trace.json

# Part C: LLM + RAG
uv run python steps/04_rag.py                               # starter, one question
uv run python assignment/part_c_llm_rag.py                  # test topics + one unanswerable question
uv run python assignment/part_c_llm_rag.py --no-guard "Do you offer a student discount?"

# Part D: ReAct agent
uv run python assignment/part_d_react_agent.py              # challenge request (cat visit)
uv run python assignment/part_d_react_agent.py --simple     # single tool call, then stops
uv run python assignment/part_d_react_agent.py --selftest   # safeguards demo (no LLM)
```

Environment variables:

- `OLLAMA_MODEL` (default `qwen3:1.7b`)
- `AGENT_MAX_STEPS` (default `8`)
- `AGENT_THINK=0` (turns off the model's thinking output)
- `RAG_SEARCH_MODE=file|chunk` (default `chunk`)
- `RAG_DEBUG=1`

Each run saves its output to `assignment/outputs/` for the report.
