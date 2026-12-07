# RLM MCP Server Container
# 
# This builds a containerized MCP server that exposes Recursive Language Model
# capabilities. Can run in stdio mode (for local use) or HTTP mode (for remote).

FROM python:3.11-slim

LABEL maintainer="wgthomas"
LABEL description="Recursive Language Model MCP Server"
LABEL version="1.0.0"

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN useradd -m -s /bin/bash rlm
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/

# Set ownership
RUN chown -R rlm:rlm /app

# Switch to non-root user
USER rlm

# Default environment variables (override at runtime)
ENV RLM_MODEL="gpt-4o-mini" \
    RLM_SUB_MODEL="gpt-4o-mini" \
    RLM_MAX_ITERATIONS="15" \
    RLM_API_BASE="" \
    RLM_API_KEY="" \
    OPENAI_API_KEY=""

# Expose port for HTTP transport and Web UI
EXPOSE 8765 8766

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8765/health || exit 1

# Default: run in HTTP mode
ENTRYPOINT ["python", "src/server.py"]
CMD ["--transport", "http", "--port", "8765"]
