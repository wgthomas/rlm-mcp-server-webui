#!/bin/bash
# run_local.sh - Run the RLM MCP server locally without Docker
#
# Usage:
#   # With OpenAI
#   OPENAI_API_KEY=sk-xxx ./run_local.sh
#
#   # With local LLM
#   RLM_API_BASE=http://localhost:8080/v1 ./run_local.sh
#
#   # Specific transport
#   ./run_local.sh stdio    # For Claude Desktop
#   ./run_local.sh http     # For HTTP clients

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check for virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Checking dependencies..."
pip install -q -r requirements.txt

# Parse transport argument
TRANSPORT="${1:-http}"

echo ""
echo "========================================"
echo "  RLM MCP Server"
echo "========================================"
echo "  Transport: $TRANSPORT"
echo "  Model: ${RLM_MODEL:-gpt-4o-mini}"
echo "  API Base: ${RLM_API_BASE:-OpenAI default}"
echo "========================================"
echo ""

# Run server
if [ "$TRANSPORT" = "stdio" ]; then
    python src/server.py --transport stdio
else
    PORT="${RLM_PORT:-8765}"
    echo "Starting HTTP server on port $PORT..."
    python src/server.py --transport http --port "$PORT"
fi
