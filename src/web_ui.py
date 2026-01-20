#!/usr/bin/env python3
"""
RLM Configuration Web UI

A simple web interface for configuring root/sub models without rebuilding containers.
Runs alongside the MCP server.

Usage:
    python web_ui.py --port 8766
    
Then open http://localhost:8766 in your browser.
"""

import os
import json
import asyncio
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

import httpx
from aiohttp import web

# ============================================================================
# Configuration State
# ============================================================================

CONFIG_FILE = Path(__file__).parent.parent / "config.json"

@dataclass
class ModelEndpoint:
    """Configuration for a model endpoint."""
    name: str = ""
    api_base: str = ""
    api_key: str = ""
    model: str = ""
    
@dataclass  
class RLMConfiguration:
    """Full RLM configuration."""
    root: ModelEndpoint = None
    sub: ModelEndpoint = None
    max_iterations: int = 15
    
    def __post_init__(self):
        if self.root is None:
            self.root = ModelEndpoint(
                name="Root (Orchestrator)",
                api_base=os.getenv("RLM_API_BASE", ""),
                api_key=os.getenv("RLM_API_KEY", os.getenv("OPENAI_API_KEY", "")),
                model=os.getenv("RLM_MODEL", "gpt-4o-mini")
            )
        if self.sub is None:
            self.sub = ModelEndpoint(
                name="Sub (Worker)", 
                api_base=os.getenv("RLM_SUB_API_BASE", os.getenv("RLM_API_BASE", "")),
                api_key=os.getenv("RLM_SUB_API_KEY", os.getenv("RLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))),
                model=os.getenv("RLM_SUB_MODEL", os.getenv("RLM_MODEL", "gpt-4o-mini"))
            )

def load_config() -> RLMConfiguration:
    """Load configuration from file or defaults."""
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text())
            return RLMConfiguration(
                root=ModelEndpoint(**data.get("root", {})),
                sub=ModelEndpoint(**data.get("sub", {})),
                max_iterations=data.get("max_iterations", 15)
            )
        except Exception as e:
            print(f"Error loading config: {e}")
    return RLMConfiguration()

def save_config(config: RLMConfiguration):
    """Save configuration to file."""
    data = {
        "root": asdict(config.root),
        "sub": asdict(config.sub),
        "max_iterations": config.max_iterations
    }
    CONFIG_FILE.write_text(json.dumps(data, indent=2))

# Global config instance
_config = load_config()

def get_config() -> RLMConfiguration:
    """Get current configuration (used by server.py)."""
    global _config
    return _config

# ============================================================================
# API Endpoints
# ============================================================================

async def get_configuration(request):
    """GET /api/config - Get current configuration."""
    config = get_config()
    # Mask API keys for display
    data = {
        "root": {
            "name": config.root.name,
            "api_base": config.root.api_base,
            "api_key": "***" + config.root.api_key[-4:] if len(config.root.api_key) > 4 else "***",
            "api_key_set": bool(config.root.api_key),
            "model": config.root.model
        },
        "sub": {
            "name": config.sub.name,
            "api_base": config.sub.api_base,
            "api_key": "***" + config.sub.api_key[-4:] if len(config.sub.api_key) > 4 else "***",
            "api_key_set": bool(config.sub.api_key),
            "model": config.sub.model
        },
        "max_iterations": config.max_iterations
    }
    return web.json_response(data)

async def update_configuration(request):
    """POST /api/config - Update configuration."""
    global _config
    try:
        data = await request.json()
        
        # Update root config
        if "root" in data:
            if data["root"].get("api_base") is not None:
                _config.root.api_base = data["root"]["api_base"]
            if data["root"].get("api_key") and not data["root"]["api_key"].startswith("***"):
                _config.root.api_key = data["root"]["api_key"]
            if data["root"].get("model"):
                _config.root.model = data["root"]["model"]
        
        # Update sub config
        if "sub" in data:
            if data["sub"].get("api_base") is not None:
                _config.sub.api_base = data["sub"]["api_base"]
            if data["sub"].get("api_key") and not data["sub"]["api_key"].startswith("***"):
                _config.sub.api_key = data["sub"]["api_key"]
            if data["sub"].get("model"):
                _config.sub.model = data["sub"]["model"]
        
        if "max_iterations" in data:
            _config.max_iterations = int(data["max_iterations"])
        
        save_config(_config)
        return web.json_response({"status": "ok", "message": "Configuration updated"})
    
    except Exception as e:
        return web.json_response({"status": "error", "message": str(e)}, status=400)

async def test_endpoint(request):
    """POST /api/test - Test a model endpoint."""
    try:
        data = await request.json()
        api_base = data.get("api_base", "").rstrip("/") or "https://api.openai.com/v1"
        api_key = data.get("api_key", "")
        model = data.get("model", "gpt-4o-mini")
        
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        
        # Try a simple completion
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Say 'hello' and nothing else."}],
            "max_tokens": 10
        }
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{api_base}/chat/completions",
                headers=headers,
                json=payload
            )
            
            if response.status_code == 200:
                result = response.json()
                reply = result["choices"][0]["message"]["content"]
                return web.json_response({
                    "status": "ok",
                    "message": f"Connected! Model replied: {reply}",
                    "model": model
                })
            else:
                return web.json_response({
                    "status": "error",
                    "message": f"HTTP {response.status_code}: {response.text[:200]}"
                }, status=400)
                
    except httpx.ConnectError:
        return web.json_response({
            "status": "error", 
            "message": "Connection failed. Is the server running?"
        }, status=400)
    except Exception as e:
        return web.json_response({
            "status": "error",
            "message": str(e)
        }, status=400)

async def list_models(request):
    """POST /api/models - List available models from an endpoint."""
    try:
        data = await request.json()
        api_base = data.get("api_base", "").rstrip("/") or "https://api.openai.com/v1"
        api_key = data.get("api_key", "")
        
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{api_base}/models", headers=headers)
            
            if response.status_code == 200:
                result = response.json()
                models = [m["id"] for m in result.get("data", [])]
                return web.json_response({"status": "ok", "models": sorted(models)})
            else:
                return web.json_response({
                    "status": "error",
                    "message": f"HTTP {response.status_code}"
                }, status=400)
                
    except Exception as e:
        return web.json_response({"status": "error", "message": str(e)}, status=400)

async def get_presets(request):
    """GET /api/presets - Get common model presets."""
    presets = [
        {
            "name": "OpenAI (GPT-4o-mini)",
            "root": {"api_base": "", "model": "gpt-4o-mini"},
            "sub": {"api_base": "", "model": "gpt-4o-mini"}
        },
        {
            "name": "OpenAI (GPT-4o)",
            "root": {"api_base": "", "model": "gpt-4o"},
            "sub": {"api_base": "", "model": "gpt-4o"}
        },
        {
            "name": "Local llama.cpp (default port)",
            "root": {"api_base": "http://localhost:8080/v1", "model": "local-model"},
            "sub": {"api_base": "http://localhost:8080/v1", "model": "local-model"}
        },
        {
            "name": "Local Ollama",
            "root": {"api_base": "http://localhost:11434/v1", "model": "qwen2.5-coder:7b"},
            "sub": {"api_base": "http://localhost:11434/v1", "model": "llama3.1:70b"}
        },
        {
            "name": "Hybrid: Local Root + OpenAI Sub",
            "root": {"api_base": "http://localhost:8080/v1", "model": "qwen2.5-coder"},
            "sub": {"api_base": "", "model": "gpt-4o-mini"}
        },
        {
            "name": "vLLM Server",
            "root": {"api_base": "http://localhost:8000/v1", "model": "Qwen/Qwen2.5-Coder-7B-Instruct"},
            "sub": {"api_base": "http://localhost:8000/v1", "model": "meta-llama/Llama-3.1-70B-Instruct"}
        },
    ]
    return web.json_response(presets)

# ============================================================================
# HTML UI
# ============================================================================

HTML_UI = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RLM Configuration</title>
    <style>
        :root {
            --bg: #1a1a2e;
            --card: #16213e;
            --accent: #0f3460;
            --highlight: #e94560;
            --text: #eee;
            --text-dim: #888;
            --success: #4ade80;
            --error: #f87171;
        }
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 20px;
            min-height: 100vh;
        }
        .container {
            max-width: 900px;
            margin: 0 auto;
        }
        h1 {
            color: var(--highlight);
            margin-bottom: 10px;
        }
        .subtitle {
            color: var(--text-dim);
            margin-bottom: 30px;
        }
        .card {
            background: var(--card);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 20px;
        }
        .card h2 {
            margin-top: 0;
            color: var(--highlight);
            font-size: 1.1rem;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .form-group {
            margin-bottom: 16px;
        }
        label {
            display: block;
            margin-bottom: 6px;
            color: var(--text-dim);
            font-size: 0.9rem;
        }
        input, select {
            width: 100%;
            padding: 12px;
            border: 1px solid var(--accent);
            border-radius: 6px;
            background: var(--bg);
            color: var(--text);
            font-size: 1rem;
        }
        input:focus, select:focus {
            outline: none;
            border-color: var(--highlight);
        }
        .row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        @media (max-width: 600px) {
            .row { grid-template-columns: 1fr; }
        }
        button {
            padding: 12px 24px;
            border: none;
            border-radius: 6px;
            font-size: 1rem;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-primary {
            background: var(--highlight);
            color: white;
        }
        .btn-primary:hover {
            filter: brightness(1.1);
        }
        .btn-secondary {
            background: var(--accent);
            color: var(--text);
        }
        .btn-secondary:hover {
            filter: brightness(1.2);
        }
        .btn-small {
            padding: 8px 16px;
            font-size: 0.9rem;
        }
        .button-row {
            display: flex;
            gap: 10px;
            margin-top: 20px;
        }
        .status {
            padding: 12px;
            border-radius: 6px;
            margin-top: 10px;
            display: none;
        }
        .status.success {
            display: block;
            background: rgba(74, 222, 128, 0.2);
            border: 1px solid var(--success);
            color: var(--success);
        }
        .status.error {
            display: block;
            background: rgba(248, 113, 113, 0.2);
            border: 1px solid var(--error);
            color: var(--error);
        }
        .presets {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 20px;
        }
        .preset-btn {
            padding: 6px 12px;
            font-size: 0.85rem;
            background: var(--accent);
            border: 1px solid transparent;
        }
        .preset-btn:hover {
            border-color: var(--highlight);
        }
        .help {
            color: var(--text-dim);
            font-size: 0.85rem;
            margin-top: 4px;
        }
        .divider {
            height: 1px;
            background: var(--accent);
            margin: 20px 0;
        }
        .model-info {
            background: var(--bg);
            padding: 12px;
            border-radius: 6px;
            margin-top: 10px;
            font-size: 0.9rem;
        }
        .model-info code {
            color: var(--highlight);
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔄 RLM Configuration</h1>
        <p class="subtitle">Configure Root and Sub models for Recursive Language Model inference</p>
        
        <div class="card">
            <h2>Quick Presets</h2>
            <div class="presets" id="presets"></div>
        </div>
        
        <div class="row">
            <div class="card">
                <h2>🎯 Root Model (Orchestrator)</h2>
                <p class="help">Writes Python code to explore context. Needs good coding ability.</p>
                
                <div class="form-group">
                    <label>API Base URL</label>
                    <input type="text" id="root-api-base" placeholder="Leave empty for OpenAI default">
                    <p class="help">e.g., http://localhost:8080/v1 for llama.cpp</p>
                </div>
                
                <div class="form-group">
                    <label>API Key</label>
                    <input type="password" id="root-api-key" placeholder="sk-... or leave empty for local">
                </div>
                
                <div class="form-group">
                    <label>Model Name</label>
                    <input type="text" id="root-model" placeholder="gpt-4o-mini">
                </div>
                
                <button class="btn-secondary btn-small" onclick="testEndpoint('root')">Test Connection</button>
                <button class="btn-secondary btn-small" onclick="listModels('root')">List Models</button>
                <div class="status" id="root-status"></div>
            </div>
            
            <div class="card">
                <h2>📚 Sub Model (Worker)</h2>
                <p class="help">Analyzes context chunks. Needs good comprehension.</p>
                
                <div class="form-group">
                    <label>API Base URL</label>
                    <input type="text" id="sub-api-base" placeholder="Leave empty for OpenAI default">
                </div>
                
                <div class="form-group">
                    <label>API Key</label>
                    <input type="password" id="sub-api-key" placeholder="sk-... or leave empty for local">
                </div>
                
                <div class="form-group">
                    <label>Model Name</label>
                    <input type="text" id="sub-model" placeholder="gpt-4o-mini">
                </div>
                
                <button class="btn-secondary btn-small" onclick="testEndpoint('sub')">Test Connection</button>
                <button class="btn-secondary btn-small" onclick="listModels('sub')">List Models</button>
                <div class="status" id="sub-status"></div>
            </div>
        </div>
        
        <div class="card">
            <h2>⚙️ General Settings</h2>
            <div class="form-group">
                <label>Max Iterations</label>
                <input type="number" id="max-iterations" value="15" min="1" max="50">
                <p class="help">Maximum REPL iterations before forcing an answer (5-20 typical)</p>
            </div>
        </div>
        
        <div class="button-row">
            <button class="btn-primary" onclick="saveConfig()">💾 Save Configuration</button>
            <button class="btn-secondary" onclick="loadConfig()">🔄 Reload</button>
        </div>
        
        <div class="status" id="save-status"></div>
        
        <div class="card" style="margin-top: 30px;">
            <h2>📖 How It Works</h2>
            <div class="model-info">
                <p><strong>User Model</strong> (Claude Code, etc.) calls <code>rlm_completion()</code></p>
                <p>↓</p>
                <p><strong>Root Model</strong> writes Python to explore the context variable</p>
                <p>↓</p>
                <p><strong>Sub Model</strong> gets called via <code>llm_query()</code> to analyze chunks</p>
                <p>↓</p>
                <p>Answer returned to User Model</p>
            </div>
        </div>
    </div>
    
    <script>
        async function loadConfig() {
            const resp = await fetch('/api/config');
            const data = await resp.json();
            
            document.getElementById('root-api-base').value = data.root.api_base || '';
            document.getElementById('root-api-key').value = data.root.api_key_set ? '***hidden***' : '';
            document.getElementById('root-model').value = data.root.model || '';
            
            document.getElementById('sub-api-base').value = data.sub.api_base || '';
            document.getElementById('sub-api-key').value = data.sub.api_key_set ? '***hidden***' : '';
            document.getElementById('sub-model').value = data.sub.model || '';
            
            document.getElementById('max-iterations').value = data.max_iterations || 15;
        }
        
        async function saveConfig() {
            const config = {
                root: {
                    api_base: document.getElementById('root-api-base').value,
                    api_key: document.getElementById('root-api-key').value,
                    model: document.getElementById('root-model').value
                },
                sub: {
                    api_base: document.getElementById('sub-api-base').value,
                    api_key: document.getElementById('sub-api-key').value,
                    model: document.getElementById('sub-model').value
                },
                max_iterations: parseInt(document.getElementById('max-iterations').value)
            };
            
            const resp = await fetch('/api/config', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(config)
            });
            
            const result = await resp.json();
            showStatus('save-status', result.status === 'ok', result.message);
        }
        
        async function testEndpoint(which) {
            const apiBase = document.getElementById(`${which}-api-base`).value;
            const apiKey = document.getElementById(`${which}-api-key`).value;
            const model = document.getElementById(`${which}-model`).value;
            
            showStatus(`${which}-status`, null, 'Testing...');
            
            const resp = await fetch('/api/test', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({api_base: apiBase, api_key: apiKey, model: model})
            });
            
            const result = await resp.json();
            showStatus(`${which}-status`, result.status === 'ok', result.message);
        }
        
        async function listModels(which) {
            const apiBase = document.getElementById(`${which}-api-base`).value;
            const apiKey = document.getElementById(`${which}-api-key`).value;
            
            showStatus(`${which}-status`, null, 'Fetching models...');
            
            const resp = await fetch('/api/models', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({api_base: apiBase, api_key: apiKey})
            });
            
            const result = await resp.json();
            if (result.status === 'ok') {
                const models = result.models.slice(0, 10).join(', ');
                showStatus(`${which}-status`, true, `Available: ${models}${result.models.length > 10 ? '...' : ''}`);
            } else {
                showStatus(`${which}-status`, false, result.message);
            }
        }
        
        async function loadPresets() {
            const resp = await fetch('/api/presets');
            const presets = await resp.json();
            
            const container = document.getElementById('presets');
            container.innerHTML = presets.map((p, i) => 
                `<button class="btn-secondary preset-btn" onclick="applyPreset(${i})">${p.name}</button>`
            ).join('');
            
            window.presetData = presets;
        }
        
        function applyPreset(index) {
            const preset = window.presetData[index];
            
            document.getElementById('root-api-base').value = preset.root.api_base || '';
            document.getElementById('root-model').value = preset.root.model || '';
            
            document.getElementById('sub-api-base').value = preset.sub.api_base || '';
            document.getElementById('sub-model').value = preset.sub.model || '';
            
            showStatus('save-status', true, `Applied preset: ${preset.name}. Click Save to apply.`);
        }
        
        function showStatus(id, success, message) {
            const el = document.getElementById(id);
            el.className = 'status ' + (success === null ? '' : success ? 'success' : 'error');
            el.textContent = message;
            el.style.display = 'block';
        }
        
        // Load on page ready
        loadConfig();
        loadPresets();
    </script>
</body>
</html>
"""

async def serve_ui(request):
    """Serve the HTML UI."""
    return web.Response(text=HTML_UI, content_type='text/html')

# ============================================================================
# App Setup
# ============================================================================

def create_app():
    """Create the aiohttp application."""
    app = web.Application()
    app.router.add_get('/', serve_ui)
    app.router.add_get('/api/config', get_configuration)
    app.router.add_post('/api/config', update_configuration)
    app.router.add_post('/api/test', test_endpoint)
    app.router.add_post('/api/models', list_models)
    app.router.add_get('/api/presets', get_presets)
    return app

def main():
    import argparse
    parser = argparse.ArgumentParser(description="RLM Configuration Web UI")
    parser.add_argument("--port", type=int, default=8766, help="Port to run on")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    args = parser.parse_args()
    
    print(f"""
╔═══════════════════════════════════════════════════╗
║           RLM Configuration UI                    ║
║                                                   ║
║   Open http://localhost:{args.port} in browser      ║
╚═══════════════════════════════════════════════════╝
""")
    
    app = create_app()
    web.run_app(app, host=args.host, port=args.port, print=None)

if __name__ == "__main__":
    main()
