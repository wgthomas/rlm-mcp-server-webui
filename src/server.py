#!/usr/bin/env python3
"""
RLM MCP Server - Recursive Language Model as an MCP tool.

This server exposes RLM capabilities through the Model Context Protocol,
allowing any MCP-compatible AI assistant to process arbitrarily large
contexts by treating them as external environments.

Think of it like the difference between the Enterprise's computer (limited
context window) and a Culture Mind (programmatic access to vast data stores).
"""

import os
import json
import asyncio
import tempfile
import uuid
from typing import Optional, Dict, Any, List
from enum import Enum
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, ConfigDict

from rlm_core import RLM, RLMConfig, RLMResult

# ============================================================================
# Configuration (dynamic - can be changed via web UI)
# ============================================================================

def get_config():
    """Get current configuration - checks web_ui config first, falls back to env vars."""
    try:
        from web_ui import get_config as get_ui_config
        return get_ui_config()
    except ImportError:
        pass
    
    # Fallback to environment variables
    class FallbackConfig:
        class root:
            model = os.getenv("RLM_MODEL", "gpt-4o-mini")
            api_base = os.getenv("RLM_API_BASE", "")
            api_key = os.getenv("RLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))
        class sub:
            model = os.getenv("RLM_SUB_MODEL", os.getenv("RLM_MODEL", "gpt-4o-mini"))
            api_base = os.getenv("RLM_SUB_API_BASE", os.getenv("RLM_API_BASE", ""))
            api_key = os.getenv("RLM_SUB_API_KEY", os.getenv("RLM_API_KEY", os.getenv("OPENAI_API_KEY", "")))
        max_iterations = int(os.getenv("RLM_MAX_ITERATIONS", "15"))
    
    return FallbackConfig()

# For backward compatibility with code that uses these directly
DEFAULT_MODEL = os.getenv("RLM_MODEL", "gpt-4o-mini")
DEFAULT_SUB_MODEL = os.getenv("RLM_SUB_MODEL", DEFAULT_MODEL)
DEFAULT_MAX_ITERATIONS = int(os.getenv("RLM_MAX_ITERATIONS", "15"))
DEFAULT_API_BASE = os.getenv("RLM_API_BASE", None)
DEFAULT_API_KEY = os.getenv("RLM_API_KEY", os.getenv("OPENAI_API_KEY", ""))

# ============================================================================
# Session Storage (in-memory for now, could be Redis/etc for production)
# ============================================================================

@dataclass
class RLMSession:
    """Tracks an RLM session with loaded context."""
    session_id: str
    context: str
    context_type: str  # "text", "file", "documents"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
sessions: Dict[str, RLMSession] = {}

# ============================================================================
# Pydantic Models for Tool Inputs
# ============================================================================

class LLMBackend(str, Enum):
    """Supported LLM backends."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    LOCAL = "local"  # OpenAI-compatible local server (llama.cpp, vLLM, etc.)


class LoadContextInput(BaseModel):
    """Input for loading context into an RLM session."""
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    
    context: str = Field(
        ..., 
        description="The text content to load. Can be massive (millions of chars)."
    )
    context_type: str = Field(
        default="text",
        description="Type of context: 'text', 'code', 'documents', 'structured'"
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID to reuse. If not provided, a new session is created."
    )


class CompletionInput(BaseModel):
    """Input for RLM completion."""
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    
    query: str = Field(
        ...,
        description="The question or task to perform over the loaded context.",
        min_length=1
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID with pre-loaded context. If not provided, context must be supplied."
    )
    context: Optional[str] = Field(
        default=None,
        description="Direct context (alternative to using a session). For smaller contexts."
    )
    model: str = Field(
        default=DEFAULT_MODEL,
        description=f"Root LLM model to use. Default: {DEFAULT_MODEL}"
    )
    sub_model: Optional[str] = Field(
        default=None,
        description="Model for recursive sub-calls. Defaults to same as root model."
    )
    max_iterations: int = Field(
        default=DEFAULT_MAX_ITERATIONS,
        description="Maximum REPL iterations before forcing an answer.",
        ge=1,
        le=50
    )
    api_base: Optional[str] = Field(
        default=DEFAULT_API_BASE,
        description="Custom API base URL (for local models like llama.cpp server)."
    )
    verbose: bool = Field(
        default=False,
        description="Return detailed trajectory information."
    )


class ListSessionsInput(BaseModel):
    """Input for listing sessions."""
    model_config = ConfigDict(extra='forbid')
    
    include_stats: bool = Field(
        default=True,
        description="Include context size statistics."
    )


class SessionInfoInput(BaseModel):
    """Input for getting session info."""
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    
    session_id: str = Field(..., description="The session ID to query.")
    preview_length: int = Field(
        default=500,
        description="Number of characters to preview from context.",
        ge=0,
        le=5000
    )


class DeleteSessionInput(BaseModel):
    """Input for deleting a session."""
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    
    session_id: str = Field(..., description="The session ID to delete.")


# ============================================================================
# Lifespan Management
# ============================================================================

@asynccontextmanager
async def app_lifespan():
    """Initialize and cleanup resources."""
    # Could initialize connection pools, load config, etc.
    yield {"sessions": sessions}
    # Cleanup
    sessions.clear()


# ============================================================================
# MCP Server Definition
# ============================================================================

mcp = FastMCP("rlm_mcp", lifespan=app_lifespan)


# ============================================================================
# Tools
# ============================================================================

@mcp.tool(
    name="rlm_load_context",
    annotations={
        "title": "Load Context into RLM Session",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False
    }
)
async def rlm_load_context(params: LoadContextInput) -> str:
    """Load a large context into an RLM session for processing.
    
    Use this to pre-load massive documents, codebases, or datasets before
    querying them. The context is stored server-side and can be queried
    multiple times without re-uploading.
    
    Args:
        params: LoadContextInput with context text and metadata.
    
    Returns:
        JSON with session_id and context statistics.
    """
    session_id = params.session_id or str(uuid.uuid4())[:8]
    
    session = RLMSession(
        session_id=session_id,
        context=params.context,
        context_type=params.context_type,
        metadata={
            "char_count": len(params.context),
            "line_count": params.context.count('\n') + 1,
            "approx_tokens": len(params.context) // 4,  # Rough estimate
        }
    )
    sessions[session_id] = session
    
    return json.dumps({
        "status": "success",
        "session_id": session_id,
        "context_type": params.context_type,
        "stats": session.metadata,
        "message": f"Context loaded. Use session_id '{session_id}' for queries."
    }, indent=2)


@mcp.tool(
    name="rlm_completion",
    annotations={
        "title": "RLM Recursive Completion",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True  # Makes LLM API calls
    }
)
async def rlm_completion(params: CompletionInput) -> str:
    """Process a query using Recursive Language Model inference.
    
    The RLM treats the context as an external environment, allowing the LLM
    to programmatically examine, chunk, filter, and recursively query
    sub-portions of the data. This enables processing contexts far beyond
    the model's native context window (10M+ tokens possible).
    
    Like a Culture Mind, the model doesn't try to hold everything in
    immediate consciousness - it explores the data intelligently.
    
    Args:
        params: CompletionInput with query and context/session reference.
    
    Returns:
        JSON with the answer and optional trajectory details.
    """
    # Get context from session or direct input
    if params.session_id:
        if params.session_id not in sessions:
            return json.dumps({
                "status": "error",
                "error": f"Session '{params.session_id}' not found. Load context first with rlm_load_context."
            })
        context = sessions[params.session_id].context
        context_type = sessions[params.session_id].context_type
    elif params.context:
        context = params.context
        context_type = "text"
    else:
        return json.dumps({
            "status": "error",
            "error": "Either session_id or context must be provided."
        })
    
    # Get dynamic config
    cfg = get_config()
    
    # Use params if provided, otherwise fall back to config
    model = params.model if params.model != DEFAULT_MODEL else cfg.root.model
    sub_model = params.sub_model or cfg.sub.model
    api_base = params.api_base or cfg.root.api_base or None
    max_iterations = params.max_iterations if params.max_iterations != DEFAULT_MAX_ITERATIONS else cfg.max_iterations
    
    # Configure RLM
    config = RLMConfig(
        model=model,
        sub_model=sub_model,
        max_iterations=max_iterations,
        api_base=api_base,
        api_key=cfg.root.api_key or DEFAULT_API_KEY,
    )
    
    # Run RLM completion
    rlm = RLM(config)
    
    try:
        result = await rlm.completion(
            query=params.query,
            context=context,
            context_type=context_type
        )
        
        response = {
            "status": "success",
            "answer": result.answer,
            "iterations": result.iterations,
            "total_tokens": result.total_tokens,
        }
        
        if params.verbose:
            response["trajectory"] = result.trajectory
        
        return json.dumps(response, indent=2)
        
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error": str(e),
            "error_type": type(e).__name__
        }, indent=2)


@mcp.tool(
    name="rlm_list_sessions",
    annotations={
        "title": "List RLM Sessions",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False
    }
)
async def rlm_list_sessions(params: ListSessionsInput) -> str:
    """List all active RLM sessions with their context statistics.
    
    Args:
        params: ListSessionsInput options.
    
    Returns:
        JSON list of sessions with metadata.
    """
    session_list = []
    for sid, session in sessions.items():
        entry = {
            "session_id": sid,
            "context_type": session.context_type,
        }
        if params.include_stats:
            entry["stats"] = session.metadata
        session_list.append(entry)
    
    return json.dumps({
        "status": "success",
        "count": len(session_list),
        "sessions": session_list
    }, indent=2)


@mcp.tool(
    name="rlm_session_info",
    annotations={
        "title": "Get RLM Session Info",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False
    }
)
async def rlm_session_info(params: SessionInfoInput) -> str:
    """Get detailed information about an RLM session including context preview.
    
    Args:
        params: SessionInfoInput with session_id.
    
    Returns:
        JSON with session details and context preview.
    """
    if params.session_id not in sessions:
        return json.dumps({
            "status": "error",
            "error": f"Session '{params.session_id}' not found."
        })
    
    session = sessions[params.session_id]
    preview = session.context[:params.preview_length]
    if len(session.context) > params.preview_length:
        preview += f"\n... [{len(session.context) - params.preview_length} more characters]"
    
    return json.dumps({
        "status": "success",
        "session_id": params.session_id,
        "context_type": session.context_type,
        "stats": session.metadata,
        "preview": preview
    }, indent=2)


@mcp.tool(
    name="rlm_delete_session",
    annotations={
        "title": "Delete RLM Session",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False
    }
)
async def rlm_delete_session(params: DeleteSessionInput) -> str:
    """Delete an RLM session and free its memory.
    
    Args:
        params: DeleteSessionInput with session_id.
    
    Returns:
        JSON confirmation of deletion.
    """
    if params.session_id not in sessions:
        return json.dumps({
            "status": "error",
            "error": f"Session '{params.session_id}' not found."
        })
    
    del sessions[params.session_id]
    
    return json.dumps({
        "status": "success",
        "message": f"Session '{params.session_id}' deleted."
    })


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RLM MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport type (default: stdio)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for HTTP transport (default: 8765)"
    )
    args = parser.parse_args()

    if args.transport == "http":
        import uvicorn
        uvicorn.run(mcp.streamable_http_app(), host="0.0.0.0", port=args.port)
    else:
        mcp.run()
