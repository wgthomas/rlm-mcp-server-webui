#!/usr/bin/env python3
"""
RLM Core - Recursive Language Model Implementation

This is a simplified implementation of the RLM pattern from the paper
"Recursive Language Models" by Zhang et al. (MIT CSAIL, 2025).

The key insight: treat large prompts as part of an external environment
that the LLM can programmatically explore, rather than stuffing everything
into the context window.

Architecture:
    ┌─────────────────────────────────────────────────────────────┐
    │                      RLM Completion                         │
    │  ┌─────────┐    ┌──────────┐    ┌─────────────────────┐    │
    │  │  Query  │───▶│ Root LLM │───▶│ Python REPL + Code  │    │
    │  └─────────┘    └──────────┘    └──────────┬──────────┘    │
    │                       ▲                     │               │
    │                       │         ┌───────────▼───────────┐   │
    │                       │         │   llm_query(prompt)   │   │
    │                       │         │   (recursive sub-LLM) │   │
    │                       │         └───────────────────────┘   │
    │                       │                                     │
    │                 FINAL(answer) ◄─────────────────────────────┤
    └─────────────────────────────────────────────────────────────┘
"""

import os
import re
import json
import asyncio
import traceback
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from io import StringIO
import sys

import httpx


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class RLMConfig:
    """Configuration for RLM instance."""
    model: str = "gpt-4o-mini"
    sub_model: str = "gpt-4o-mini"
    max_iterations: int = 15
    max_output_length: int = 50000  # Truncate REPL output
    api_base: Optional[str] = None      # Root model API base
    api_key: str = ""                   # Root model API key
    sub_api_base: Optional[str] = None  # Sub model API base (defaults to api_base)
    sub_api_key: Optional[str] = None   # Sub model API key (defaults to api_key)
    timeout: float = 300.0


@dataclass
class RLMResult:
    """Result from RLM completion."""
    answer: str
    iterations: int
    total_tokens: int = 0
    trajectory: List[Dict[str, Any]] = field(default_factory=list)


# ============================================================================
# System Prompts
# ============================================================================

RLM_SYSTEM_PROMPT = """You are tasked with answering a query with associated context. You can access, transform, and analyze this context interactively in a REPL environment that can recursively query sub-LLMs, which you are strongly encouraged to use as much as possible. You will be queried iteratively until you provide a final answer.

Your context is a {context_type} with {context_total_length} total characters, and is broken up into chunks of char lengths: {context_lengths}.

The REPL environment is initialized with:
1. A `context` variable that contains extremely important information about your query. You should check the content of the `context` variable to understand what you are working with. Make sure you look through it sufficiently as you answer your query.
2. A `llm_query` function that allows you to query an LLM (that can handle around 500K chars) inside your REPL environment.
3. The ability to use `print()` statements to view the output of your REPL code and continue your reasoning.

You will only be able to see truncated outputs from the REPL environment, so you should use the query LLM function on variables you want to analyze. You will find this function especially useful when you have to analyze the semantics of the context. Use these variables as buffers to build up your final answer.

Make sure to explicitly look through the entire context in REPL before answering your query. An example strategy is to first look at the context and figure out a chunking strategy, then break up the context into smart chunks, and query an LLM per chunk with a particular question and save the answers to a buffer, then query an LLM with all the buffers to produce your final answer.

You can use the REPL environment to help you understand your context, especially if it is huge. Remember that your sub LLMs are powerful -- they can fit around 500K characters in their context window, so don't be afraid to put a lot of context into them. For example, a viable strategy is to feed 10 documents per sub-LLM query. Analyze your input data and see if it is sufficient to just fit it in a few sub-LLM calls!

When you want to execute Python code in the REPL environment, wrap it in triple backticks with 'repl' language identifier. For example:
```repl
chunk = context[:10000]
answer = llm_query(f"What is the magic number in the context? Here is the chunk: {{chunk}}")
print(answer)
```

When you have found your final answer, wrap it in FINAL(your final answer here) or use FINAL_VAR(variable_name) to return the value of a variable. For example:
- FINAL(The answer is 42)
- FINAL_VAR(my_computed_answer)

Important guidelines:
- Always explore the context structure first before diving deep
- Use regex, string methods, and Python to filter/search efficiently  
- Break large contexts into manageable chunks for sub-LLM analysis
- Store intermediate results in variables to build up your answer
- Be strategic about when to use sub-LLM calls vs pure Python
"""


SUB_LLM_SYSTEM_PROMPT = """You are a helpful assistant answering questions about provided content. Be concise and accurate. If you cannot find the answer in the provided content, say so clearly."""


# ============================================================================
# REPL Environment
# ============================================================================

class REPLEnvironment:
    """Sandboxed Python REPL with llm_query capability."""
    
    def __init__(self, context: str, sub_llm_client: "LLMClient", sub_model: str):
        self.context = context
        self.sub_llm_client = sub_llm_client
        self.sub_model = sub_model
        self.locals: Dict[str, Any] = {}
        self.sub_calls: List[Dict[str, Any]] = []
        self._setup_environment()
    
    def _setup_environment(self):
        """Initialize the REPL with context and llm_query function."""
        
        def llm_query(prompt: str, model: Optional[str] = None) -> str:
            """Query a sub-LLM from within the REPL environment."""
            use_model = model or self.sub_model
            try:
                # Run async in sync context
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # We're already in an async context, use a new thread
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(
                            asyncio.run,
                            self.sub_llm_client.completion(prompt, use_model, SUB_LLM_SYSTEM_PROMPT)
                        )
                        result = future.result()
                else:
                    result = loop.run_until_complete(
                        self.sub_llm_client.completion(prompt, use_model, SUB_LLM_SYSTEM_PROMPT)
                    )
                
                self.sub_calls.append({
                    "prompt_preview": prompt[:200] + "..." if len(prompt) > 200 else prompt,
                    "model": use_model,
                    "response_preview": result[:200] + "..." if len(result) > 200 else result,
                })
                return result
            except Exception as e:
                return f"Error querying LLM: {e}"
        
        def llm_query_batched(prompts: List[str], model: Optional[str] = None) -> List[str]:
            """Query multiple prompts in parallel."""
            return [llm_query(p, model) for p in prompts]
        
        # Store FINAL_VAR value
        self._final_var_value = None
        
        def FINAL_VAR(var_name: str) -> str:
            """Mark a variable as the final answer."""
            if var_name in self.locals:
                self._final_var_value = str(self.locals[var_name])
                return f"FINAL_VAR_SET: {var_name}"
            return f"Error: Variable '{var_name}' not found"
        
        self.locals = {
            "context": self.context,
            "llm_query": llm_query,
            "llm_query_batched": llm_query_batched,
            "FINAL_VAR": FINAL_VAR,
            "__builtins__": __builtins__,
        }
    
    def execute(self, code: str, max_output: int = 50000) -> Tuple[str, bool]:
        """
        Execute code in the REPL environment.
        
        Returns:
            Tuple of (output_string, had_error)
        """
        # Capture stdout
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = captured_out = StringIO()
        sys.stderr = captured_err = StringIO()
        
        had_error = False
        
        try:
            # Execute the code
            exec(code, self.locals, self.locals)
        except Exception as e:
            had_error = True
            print(f"Error: {type(e).__name__}: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        
        # Combine output
        output = captured_out.getvalue()
        errors = captured_err.getvalue()
        
        if errors:
            output = output + "\n" + errors if output else errors
        
        # Truncate if needed
        if len(output) > max_output:
            output = output[:max_output] + f"\n... [truncated, {len(output) - max_output} more chars]"
        
        return output, had_error
    
    def get_final_var_value(self) -> Optional[str]:
        """Get the value set via FINAL_VAR, if any."""
        return self._final_var_value


# ============================================================================
# LLM Client
# ============================================================================

class LLMClient:
    """Async client for LLM API calls (OpenAI-compatible)."""
    
    def __init__(self, config: RLMConfig):
        self.config = config
        self.total_tokens = 0
        
        # Determine base URL
        if config.api_base:
            self.base_url = config.api_base.rstrip('/')
        else:
            self.base_url = "https://api.openai.com/v1"
        
        self.headers = {
            "Content-Type": "application/json",
        }
        if config.api_key:
            self.headers["Authorization"] = f"Bearer {config.api_key}"
    
    async def completion(
        self, 
        prompt: str, 
        model: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """Make a completion request."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": 16000,
            "temperature": 0.7,
        }
        
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload
            )
            response.raise_for_status()
            data = response.json()
        
        # Track tokens
        if "usage" in data:
            self.total_tokens += data["usage"].get("total_tokens", 0)
        
        return data["choices"][0]["message"]["content"]


# ============================================================================
# Code Block Parsing
# ============================================================================

def extract_code_blocks(text: str) -> List[str]:
    """Extract ```repl code blocks from LLM response."""
    pattern = r'```repl\n(.*?)```'
    matches = re.findall(pattern, text, re.DOTALL)
    return matches


def find_final_answer(text: str) -> Optional[str]:
    """Look for FINAL(answer) pattern in text."""
    # Check for FINAL(...)
    pattern = r'FINAL\((.*?)\)'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # Check for FINAL_VAR_SET: 
    if "FINAL_VAR_SET:" in text:
        return None  # Will be handled via REPL environment
    
    return None


# ============================================================================
# Main RLM Class
# ============================================================================

class RLM:
    """Recursive Language Model inference engine."""
    
    def __init__(self, config: RLMConfig):
        self.config = config
        
        # Root model client
        self.root_client = LLMClient(config)
        
        # Sub model client (may use different endpoint)
        sub_config = RLMConfig(
            model=config.sub_model,
            api_base=config.sub_api_base or config.api_base,
            api_key=config.sub_api_key or config.api_key,
            timeout=config.timeout
        )
        self.sub_client = LLMClient(sub_config)
    
    async def completion(
        self, 
        query: str, 
        context: str,
        context_type: str = "text"
    ) -> RLMResult:
        """
        Run RLM completion on a query with context.
        
        Args:
            query: The question or task to perform
            context: The (potentially massive) context to process
            context_type: Type hint for the context ("text", "code", "documents")
        
        Returns:
            RLMResult with answer and metadata
        """
        # Initialize REPL environment with sub-model client
        repl = REPLEnvironment(context, self.sub_client, self.config.sub_model)
        
        # Build system prompt with context metadata
        context_lengths = self._compute_chunk_lengths(context)
        system_prompt = RLM_SYSTEM_PROMPT.format(
            context_type=context_type,
            context_total_length=len(context),
            context_lengths=context_lengths
        )
        
        # Build initial user message
        user_prompt = f"Query: {query}\n\nYou have access to a `context` variable with the full content. Start by exploring the context structure, then work towards answering the query."
        
        # Conversation history
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        trajectory = []
        final_answer = None
        
        for iteration in range(self.config.max_iterations):
            # Get LLM response
            response = await self._chat_completion(messages)
            
            trajectory.append({
                "iteration": iteration + 1,
                "response": response[:2000] + "..." if len(response) > 2000 else response,
                "code_blocks": [],
                "outputs": []
            })
            
            # Check for final answer in response
            final_answer = find_final_answer(response)
            if final_answer:
                break
            
            # Extract and execute code blocks
            code_blocks = extract_code_blocks(response)
            
            if not code_blocks:
                # No code to execute - prompt model to continue or finalize
                messages.append({"role": "assistant", "content": response})
                messages.append({
                    "role": "user", 
                    "content": "Please continue exploring the context or provide your final answer using FINAL(your answer)."
                })
                continue
            
            # Execute code blocks and collect outputs
            all_outputs = []
            for code in code_blocks:
                output, had_error = repl.execute(code, self.config.max_output_length)
                all_outputs.append(output)
                trajectory[-1]["code_blocks"].append(code[:500])
                trajectory[-1]["outputs"].append(output[:1000])
            
            # Check if FINAL_VAR was set
            final_var = repl.get_final_var_value()
            if final_var:
                final_answer = final_var
                break
            
            # Build next turn with execution results
            execution_feedback = "\n\n".join([
                f"[Code Block {i+1} Output]:\n{out}" 
                for i, out in enumerate(all_outputs)
            ])
            
            messages.append({"role": "assistant", "content": response})
            messages.append({
                "role": "user",
                "content": f"REPL Execution Results:\n\n{execution_feedback}\n\nContinue working towards the answer, or use FINAL(answer) when ready."
            })
        
        # If no final answer after max iterations, ask for one
        if not final_answer:
            messages.append({
                "role": "user",
                "content": "Maximum iterations reached. Please provide your best answer now using FINAL(your answer)."
            })
            response = await self._chat_completion(messages)
            final_answer = find_final_answer(response)
            
            if not final_answer:
                # Extract any answer-like content from the response
                final_answer = response.strip()
        
        return RLMResult(
            answer=final_answer or "Unable to determine answer",
            iterations=len(trajectory),
            total_tokens=self.root_client.total_tokens + self.sub_client.total_tokens,
            trajectory=trajectory
        )
    
    async def _chat_completion(self, messages: List[Dict[str, str]]) -> str:
        """Make a chat completion request."""
        payload = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": 16000,
            "temperature": 0.7,
        }
        
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            response = await client.post(
                f"{self.root_client.base_url}/chat/completions",
                headers=self.root_client.headers,
                json=payload
            )
            response.raise_for_status()
            data = response.json()
        
        if "usage" in data:
            self.root_client.total_tokens += data["usage"].get("total_tokens", 0)
        
        return data["choices"][0]["message"]["content"]
    
    def _compute_chunk_lengths(self, context: str, chunk_size: int = 50000) -> str:
        """Compute chunk length summary for context."""
        chunks = []
        for i in range(0, len(context), chunk_size):
            chunk = context[i:i+chunk_size]
            chunks.append(len(chunk))
        
        if len(chunks) <= 5:
            return str(chunks)
        else:
            return f"{chunks[:3]} ... ({len(chunks)} chunks total) ... {chunks[-2:]}"


# ============================================================================
# CLI for testing
# ============================================================================

async def main():
    """Test the RLM implementation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test RLM Core")
    parser.add_argument("--query", "-q", required=True, help="Query to process")
    parser.add_argument("--context-file", "-c", help="File containing context")
    parser.add_argument("--context", help="Direct context string")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model to use")
    args = parser.parse_args()
    
    if args.context_file:
        with open(args.context_file, 'r') as f:
            context = f.read()
    elif args.context:
        context = args.context
    else:
        # Demo: needle in haystack
        import random
        import string
        
        magic_number = random.randint(1000, 9999)
        haystack = []
        for _ in range(10000):
            line = ' '.join([''.join(random.choices(string.ascii_lowercase, k=5)) for _ in range(10)])
            haystack.append(line)
        
        # Insert needle somewhere in the middle
        needle_pos = random.randint(4000, 6000)
        haystack[needle_pos] = f"The magic number is {magic_number}. Remember this."
        
        context = '\n'.join(haystack)
        print(f"Demo mode: Looking for magic number {magic_number} in {len(context)} chars")
    
    config = RLMConfig(
        model=args.model,
        sub_model=args.model,
        api_key=os.getenv("OPENAI_API_KEY", ""),
    )
    
    rlm = RLM(config)
    result = await rlm.completion(args.query, context)
    
    print(f"\n{'='*60}")
    print(f"Answer: {result.answer}")
    print(f"Iterations: {result.iterations}")
    print(f"Total Tokens: {result.total_tokens}")


if __name__ == "__main__":
    asyncio.run(main())
