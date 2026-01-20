#!/usr/bin/env python3
"""
Test script for RLM MCP Server

This runs a simple needle-in-haystack test to verify the RLM implementation
is working correctly.

Usage:
    # Test with OpenAI
    OPENAI_API_KEY=sk-xxx python tests/test_rlm.py
    
    # Test with local LLM
    RLM_API_BASE=http://localhost:8080/v1 python tests/test_rlm.py
"""

import os
import sys
import asyncio
import random
import string

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rlm_core import RLM, RLMConfig


def generate_haystack(num_lines: int = 10000, needle_value: int = None) -> tuple[str, int]:
    """Generate a haystack with a hidden needle."""
    if needle_value is None:
        needle_value = random.randint(1000, 9999)
    
    lines = []
    for i in range(num_lines):
        # Generate random words
        words = [''.join(random.choices(string.ascii_lowercase, k=random.randint(3, 8))) 
                 for _ in range(random.randint(5, 15))]
        lines.append(' '.join(words))
    
    # Insert needle somewhere in the middle third
    needle_pos = random.randint(num_lines // 3, 2 * num_lines // 3)
    lines[needle_pos] = f"IMPORTANT: The secret magic number you are looking for is {needle_value}. Remember this number."
    
    return '\n'.join(lines), needle_value


async def test_needle_in_haystack():
    """Test finding a needle in a haystack."""
    print("=" * 60)
    print("RLM Needle-in-Haystack Test")
    print("=" * 60)
    
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("RLM_API_KEY")
    api_base = os.getenv("RLM_API_BASE")
    
    if not api_key and not api_base:
        print("\nERROR: No API key found!")
        print("Set OPENAI_API_KEY or RLM_API_KEY environment variable")
        print("Or set RLM_API_BASE for a local LLM server")
        return False
    
    # Generate test data
    print("\n1. Generating haystack...")
    haystack, needle = generate_haystack(5000)  # 5000 lines
    print(f"   - Generated {len(haystack):,} characters")
    print(f"   - Hidden needle value: {needle}")
    
    # Configure RLM
    config = RLMConfig(
        model=os.getenv("RLM_MODEL", "gpt-4o-mini"),
        sub_model=os.getenv("RLM_SUB_MODEL", os.getenv("RLM_MODEL", "gpt-4o-mini")),
        api_base=api_base,
        api_key=api_key,
        max_iterations=10,
    )
    
    print(f"\n2. Running RLM completion...")
    print(f"   - Model: {config.model}")
    print(f"   - API Base: {config.api_base or 'OpenAI default'}")
    
    rlm = RLM(config)
    query = "Find the secret magic number hidden in the context. Return only the number."
    
    try:
        result = await rlm.completion(
            query=query,
            context=haystack,
            context_type="text"
        )
        
        print(f"\n3. Results:")
        print(f"   - Answer: {result.answer}")
        print(f"   - Iterations: {result.iterations}")
        print(f"   - Total tokens: {result.total_tokens}")
        
        # Check if answer contains the needle
        found_needle = str(needle) in result.answer
        print(f"\n4. Verification:")
        print(f"   - Expected: {needle}")
        print(f"   - Found in answer: {'✓ YES' if found_needle else '✗ NO'}")
        
        if result.trajectory:
            print(f"\n5. Trajectory summary:")
            for step in result.trajectory[:3]:  # Show first 3 steps
                print(f"   - Iteration {step['iteration']}: {len(step.get('code_blocks', []))} code blocks")
        
        return found_needle
        
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_session_management():
    """Test the MCP server session management."""
    print("\n" + "=" * 60)
    print("RLM Session Management Test")
    print("=" * 60)
    
    # Import server components
    try:
        from server import rlm_load_context, rlm_list_sessions, rlm_session_info, rlm_delete_session
        from server import LoadContextInput, ListSessionsInput, SessionInfoInput, DeleteSessionInput
    except ImportError:
        print("Skipping session test (run from src directory)")
        return True
    
    # Test loading context
    print("\n1. Loading context...")
    result = await rlm_load_context(LoadContextInput(
        context="This is a test context with some important information.",
        context_type="text"
    ))
    print(f"   Result: {result[:100]}...")
    
    # Test listing sessions
    print("\n2. Listing sessions...")
    result = await rlm_list_sessions(ListSessionsInput())
    print(f"   Result: {result[:100]}...")
    
    print("\nSession management tests passed!")
    return True


async def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("  RLM MCP Server Test Suite")
    print("=" * 60)
    
    results = []
    
    # Test 1: Needle in haystack
    results.append(("Needle-in-Haystack", await test_needle_in_haystack()))
    
    # Test 2: Session management (if in src directory)
    # results.append(("Session Management", await test_session_management()))
    
    # Summary
    print("\n" + "=" * 60)
    print("  Test Summary")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {name}: {status}")
    
    all_passed = all(r[1] for r in results)
    print("\n" + ("All tests passed!" if all_passed else "Some tests failed."))
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
