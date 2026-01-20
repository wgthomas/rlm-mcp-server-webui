# RLM MCP Server

> *"The difference between the Enterprise's computer and a Culture Mind is that the Mind doesn't try to hold everything in immediate consciousness—it knows how to efficiently explore vast data stores."*

A containerized MCP (Model Context Protocol) server that provides **Recursive Language Model** capabilities to any AI assistant. Based on the paper ["Recursive Language Models"](https://arxiv.org/abs/2512.24601) by Zhang et al. (MIT CSAIL, 2025).

## What is RLM?

Traditional LLMs suffer from "context rot"—performance degrades as context length increases, even within their maximum window. RLM solves this by treating large prompts as an **external environment** that the LLM can programmatically explore:

```
Traditional LLM:  [Query] + [HUGE CONTEXT] → Token Limit / Degradation
                           ↓
RLM Approach:     [Query] → REPL Environment ← [context as variable]
                              ↓
                         LLM writes code to:
                         • peek at context
                         • filter/search
                         • chunk intelligently  
                         • call sub-LLMs recursively
                              ↓
                         FINAL(answer)
```

**Results from the paper:**
- Handles inputs **2 orders of magnitude** beyond normal context windows (10M+ tokens)
- Often **cheaper** than stuffing everything into context
- Dramatically outperforms base LLMs on long-context tasks

## Quick Start

### 1. With OpenAI API (Cybertron)

```bash
# Clone and start
git clone <this-repo> rlm-mcp-server
cd rlm-mcp-server

# Start with your OpenAI key
OPENAI_API_KEY=sk-xxx docker compose up -d

# MCP server running at http://localhost:8765
# Web UI running at http://localhost:8766  <-- Configure models here!
```

### 2. Configure Models via Web UI

Open **http://localhost:8766** in your browser:

![Web UI Screenshot](docs/web-ui.png)

- **Quick Presets**: Click to load common configurations
- **Test Connection**: Verify your endpoints work
- **List Models**: See available models on an endpoint
- **Save**: Apply changes immediately (no restart needed)

### 3. With Local LLM (llama.cpp, vLLM, etc.)

```bash
# First, start your local LLM server (example with llama.cpp)
./llama-server -m your-model.gguf --port 8080

# Then start RLM pointing to it
RLM_API_BASE=http://host.docker.internal:8080/v1 \
RLM_MODEL=your-model-name \
docker compose up -d

# Or just configure via Web UI after starting!
```

### 4. Connect to Claude Desktop

Add to your Claude Desktop config (`~/.config/claude/claude_desktop_config.json` on Linux, `~/Library/Application Support/Claude/claude_desktop_config.json` on Mac):

```json
{
  "mcpServers": {
    "rlm": {
      "command": "docker",
      "args": ["exec", "-i", "rlm-mcp-server", "python", "src/server.py", "--transport", "stdio"],
      "env": {
        "OPENAI_API_KEY": "sk-xxx"
      }
    }
  }
}
```

Or for HTTP transport (if already running):

```json
{
  "mcpServers": {
    "rlm": {
      "url": "http://localhost:8765"
    }
  }
}
```

## Available Tools

### `rlm_load_context`
Load a massive context into a session for repeated querying.

```python
# Example: Load a 5MB codebase
result = rlm_load_context({
    "context": "<entire codebase as string>",
    "context_type": "code"
})
# Returns: {"session_id": "abc123", "stats": {"char_count": 5000000, ...}}
```

### `rlm_completion`
Run a query against loaded context using recursive LLM inference.

```python
# Query the loaded codebase
result = rlm_completion({
    "session_id": "abc123",
    "query": "Find all functions that handle authentication and explain the security model",
    "model": "gpt-4o-mini",
    "verbose": True  # Include trajectory details
})
```

### `rlm_list_sessions` / `rlm_session_info` / `rlm_delete_session`
Manage loaded context sessions.

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `RLM_MODEL` | `gpt-4o-mini` | Model for the root LLM |
| `RLM_SUB_MODEL` | Same as RLM_MODEL | Model for recursive sub-calls |
| `RLM_MAX_ITERATIONS` | `15` | Max REPL iterations |
| `RLM_API_BASE` | OpenAI | Custom API endpoint (for local models) |
| `RLM_API_KEY` | - | API key (or use OPENAI_API_KEY) |
| `OPENAI_API_KEY` | - | OpenAI API key |

### Using with Local Models

For **llama.cpp server**:
```bash
RLM_API_BASE=http://host.docker.internal:8080/v1 \
RLM_MODEL=local-model \
docker compose up
```

For **vLLM**:
```bash
RLM_API_BASE=http://host.docker.internal:8000/v1 \
RLM_MODEL=meta-llama/Llama-3.1-8B-Instruct \
docker compose up
```

For **Ollama** (with OpenAI compatibility):
```bash
RLM_API_BASE=http://host.docker.internal:11434/v1 \
RLM_MODEL=llama3.1 \
docker compose up
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     MCP Server (FastMCP)                        │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │ load_context│  │ completion  │  │ session management      │ │
│  └──────┬──────┘  └──────┬──────┘  └─────────────────────────┘ │
│         │                │                                      │
│         ▼                ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                    RLM Core                              │   │
│  │  ┌─────────────┐    ┌──────────────────────────────┐    │   │
│  │  │  Root LLM   │───▶│   Python REPL Environment    │    │   │
│  │  │ (GPT-4, etc)│    │  • context variable          │    │   │
│  │  └─────────────┘    │  • llm_query() function      │    │   │
│  │        ▲            │  • exec() code blocks        │    │   │
│  │        │            └────────────┬─────────────────┘    │   │
│  │        │                         │                       │   │
│  │        │            ┌────────────▼─────────────────┐    │   │
│  │        │            │       Sub-LLM Calls          │    │   │
│  │        │            │  (recursive queries on       │    │   │
│  │        │            │   context chunks)            │    │   │
│  │        │            └──────────────────────────────┘    │   │
│  │        │                                                 │   │
│  │  FINAL(answer) ◄─────────────────────────────────────────┤   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

## Example Use Cases

### 1. Codebase Analysis
```
Load: Entire repository (millions of lines)
Query: "Find all security vulnerabilities related to SQL injection"
```

### 2. Document Research
```
Load: 1000 research papers (10M+ tokens)
Query: "What are the main approaches to solving X problem, and which papers disagree?"
```

### 3. Data Processing
```
Load: Large CSV/JSON dataset
Query: "Find anomalies in the data and explain potential causes"
```

### 4. Multi-hop Reasoning
```
Load: Collection of related documents
Query: "Trace the chain of events from document A's claim to its ultimate source"
```

## Development

### Running Locally (without Docker)

```bash
# Install dependencies
pip install -r requirements.txt

# Run in stdio mode
python src/server.py --transport stdio

# Or HTTP mode
python src/server.py --transport http --port 8765
```

### Testing the RLM Core

```bash
# Test with a needle-in-haystack demo
python src/rlm_core.py -q "What is the magic number?"

# Test with a file
python src/rlm_core.py -q "Summarize this document" -c /path/to/huge/file.txt
```

## Roadmap / Future Work

- [ ] Add Redis backend for persistent sessions
- [ ] Support for file uploads (PDF, DOCX extraction)
- [ ] Streaming responses for long-running queries
- [ ] Docker sandbox for safer code execution
- [ ] Anthropic API backend support
- [ ] Mojoverse-compatible offline bundle

## References

- [Recursive Language Models Paper](https://arxiv.org/abs/2512.24601) (Zhang et al., 2025)
- [Official RLM Repository](https://github.com/alexzhang13/rlm)
- [RLM Minimal Implementation](https://github.com/alexzhang13/rlm-minimal)
- [MCP Specification](https://modelcontextprotocol.io/)

## License

MIT License - See LICENSE file for details.

---

*Built for exploring vast data stores like a Culture Mind, not a starship computer.*
