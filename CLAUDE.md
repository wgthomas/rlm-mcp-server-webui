# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RLM MCP Server (Web UI Edition) implements the Recursive Language Model approach from MIT CSAIL's paper (arxiv:2503.09590). It treats large contexts as external environments explored programmatically via Python code, rather than loading them entirely into an LLM's context window.

This is the **full-featured version** with a browser-based configuration interface. For the streamlined stdio-only version, see [rlm-mcp-server](https://github.com/wgthomas/rlm-mcp-server).

## Repository

- **GitHub**: https://github.com/wgthomas/rlm-mcp-server-webui
- **Container**: `ghcr.io/wgthomas/rlm-mcp-server-webui:latest`

## Build and Run Commands

### Docker (primary deployment method)

```bash
# Pull from GitHub Container Registry
docker pull ghcr.io/wgthomas/rlm-mcp-server-webui:latest

# Or build locally
cd rlm-mcp-server
docker build -t rlm-mcp-server-webui .

# Run with OpenAI
OPENAI_API_KEY=sk-xxx docker compose up -d

# Access Web UI at http://localhost:8766
# MCP server at http://localhost:8765

# Run with local llama.cpp (port 8080)
RLM_API_BASE=http://host.docker.internal:8080/v1 docker compose up -d
```

### Local Development

```bash
pip install -r requirements.txt

# Run MCP server
python src/server.py --transport http --port 8765

# Run Web UI (separate terminal)
python src/web_ui.py

# Run tests
pytest tests/
```

## Architecture

```
rlm-mcp-server/
├── src/
│   ├── server.py      # FastMCP server - MCP tools, session management
│   ├── rlm_core.py    # Core RLM engine - REPLEnvironment, LLMClient, query loop
│   └── web_ui.py      # Web UI - browser-based configuration panel
├── tests/
│   └── test_rlm.py    # Needle-in-haystack and session tests
├── config.json        # Persisted configuration (created by Web UI)
└── docker-compose.yaml
```

### Key Components

**REPLEnvironment** (`rlm_core.py:114-221`): Sandboxed Python execution with:
- `context` variable containing loaded text
- `llm_query(prompt, model=None)` for sub-LLM calls
- `llm_query_batched(prompts, model=None)` for parallel sub-calls
- `FINAL_VAR(var_name)` to return computed variables
- Pre-loaded: `re`, `json`, `Counter`, `defaultdict`

**RLM** (`rlm_core.py:300+`): Core query engine orchestrating explore-execute-iterate loop. Manages conversation with LLM, extracts ```` ```repl ```` code blocks, executes in REPL, continues until `FINAL(answer)`.

**Session Management** (`server.py:65-73`): In-memory storage keyed by session ID. Each session holds context text, type, and metadata.

**Web UI** (`web_ui.py`): Browser-based configuration at port 8766:
- 6 quick presets (OpenAI, llama.cpp, Ollama, vLLM, Hybrid)
- Endpoint connection testing
- Model discovery/listing
- Live config updates (no restart needed)
- API key masking for security

### MCP Tools

| Tool | Purpose |
|------|---------|
| `rlm_load_context` | Load text into a session |
| `rlm_completion` | Query loaded context with RLM |
| `rlm_list_sessions` | List active sessions |
| `rlm_session_info` | Get session details + preview |
| `rlm_delete_session` | Remove a session |

### Query Flow

1. User loads context via `rlm_load_context` → gets `session_id`
2. User calls `rlm_completion` with query
3. LLM receives system prompt + context metadata (not full content)
4. LLM writes Python code exploring `context` variable
5. Code executes in REPLEnvironment, output returned to LLM
6. LLM can call `llm_query()` for sub-analysis of chunks
7. Loop continues until `FINAL(answer)` or max iterations

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `RLM_MODEL` | `gpt-4o-mini` | Primary model |
| `RLM_SUB_MODEL` | same as RLM_MODEL | Model for sub-LLM calls |
| `RLM_MAX_ITERATIONS` | `15` | Max exploration cycles |
| `RLM_API_BASE` | OpenAI default | API endpoint for local models |
| `RLM_API_KEY` / `OPENAI_API_KEY` | - | API key |
| `RLM_SUB_API_BASE` | same as RLM_API_BASE | Separate endpoint for sub-model |
| `RLM_SUB_API_KEY` | same as RLM_API_KEY | Separate key for sub-model |

## Web UI Configuration

Access at **http://localhost:8766** after starting with docker compose.

### Quick Presets
- **OpenAI GPT-4o-mini**: Standard cloud setup
- **OpenAI GPT-4o**: Higher capability cloud
- **Local llama.cpp**: localhost:8080/v1
- **Local Ollama**: localhost:11434/v1
- **Hybrid**: Local root + OpenAI sub-model
- **vLLM**: localhost:8000/v1

### Features
- **Test Connection**: Verify endpoint works before saving
- **List Models**: Browse available models at any endpoint
- **Live Updates**: Changes apply immediately, no restart needed
- **Persisted Config**: Saved to `config.json`, survives container restarts

## Differences from Streamlined Version

| Feature | This Version | rlm-mcp-server |
|---------|--------------|----------------|
| Web UI | Yes (port 8766) | No |
| Configuration | Web UI + env vars | Env vars only |
| `llm_query_batched()` | Yes | No |
| `FINAL_VAR()` | Yes | No |
| Transport | HTTP (8765) + stdio | stdio only |
| Config persistence | config.json | None |
| Tool name | `rlm_completion` | `rlm_query` |

## Mojoverse (Offline Lab) Deployment

```bash
# Load from saved image
docker load -i rlm-mcp-server-webui-image.tar

# Run with local LLM
RLM_API_BASE=http://localhost:8080/v1 docker compose up -d

# Configure via Web UI at http://localhost:8766
```

## Claude Desktop Integration (Windows)

For HTTP transport (recommended with this version):
```json
{
  "mcpServers": {
    "rlm": {
      "url": "http://localhost:8765"
    }
  }
}
```

Or stdio via docker exec:
```json
{
  "mcpServers": {
    "rlm": {
      "command": "docker",
      "args": ["exec", "-i", "rlm-mcp-server", "python", "src/server.py", "--transport", "stdio"],
      "env": {
        "OPENAI_API_KEY": "your-key"
      }
    }
  }
}
```
