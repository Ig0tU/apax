"""Ollama auto-detect and cloud model example.

This example demonstrates how to auto-detect downloaded local Ollama models
and populate a list of capable Ollama Cloud models, then setup a reasoning
pipeline using the selected model.

Run this example:
    uv run python examples/ollama_auto_detect.py
"""

import asyncio
import json
import urllib.error
import urllib.request
import sys

from midori_ai_agent_base import get_agent
from midori_ai_compactor import ThinkingCompactor
from midori_ai_reranker import DocumentReranker as RerankerPipeline
from midori_ai_reranker import get_ollama_embeddings

from midori_ai_agents_demo import PipelineConfig
from midori_ai_agents_demo import PipelineRequest
from midori_ai_agents_demo import ReasoningPipeline

OLLAMA_LOCAL_URL = "http://localhost:11434"
OLLAMA_CLOUD_URL = "https://api.ollama.cloud/v1" # Example/Mock cloud URL based on Ollama docs

# Hardcoded list of current, capable cloud-based models for Ollama Cloud
OLLAMA_CLOUD_MODELS = [
    "qwen3.5:379b-cloud",
    "llama3.1:405b",
    "opus-4.5-gguf",
    "mistral-large:latest"
]

def get_local_models():
    """Fetch the list of downloaded local Ollama models."""
    try:
        req = urllib.request.Request(f"{OLLAMA_LOCAL_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=3.0) as response:
            data = json.loads(response.read().decode())
            return [model['name'] for model in data.get('models', [])]
    except (urllib.error.URLError, json.JSONDecodeError):
        return []

async def main():
    """Run the auto-detect pipeline example."""
    print("=" * 80)
    print("Ollama Auto-Detect & Cloud Models Example")
    print("=" * 80)
    print()

    print("Detecting local Ollama models...")
    local_models = get_local_models()

    if not local_models:
        print("  No local models detected or Ollama server is not running.")
    else:
        for i, model in enumerate(local_models, 1):
            print(f"  {i}. {model} (Local)")

    print("\nAvailable Ollama Cloud models:")
    start_idx = len(local_models) + 1
    for i, model in enumerate(OLLAMA_CLOUD_MODELS, start_idx):
        print(f"  {i}. {model} (Cloud)")

    all_models = [("local", m) for m in local_models] + [("cloud", m) for m in OLLAMA_CLOUD_MODELS]

    print()
    try:
        selection_str = input(f"Select a model (1-{len(all_models)}) [default: {start_idx}]: ").strip()
        if not selection_str:
            selection = start_idx
        else:
            selection = int(selection_str)
            if not 1 <= selection <= len(all_models):
                print("Invalid selection.")
                return
    except ValueError:
        print("Invalid selection.")
        return

    # Or for testing automatically just pick one without prompt if stdin is not a tty
    if not sys.stdin.isatty() and not selection_str:
         selection = start_idx

    selected_type, selected_model = all_models[selection - 1]

    print(f"\nSelected: {selected_model} ({selected_type})")

    # Configure the base URL based on selection type
    if selected_type == "local":
        # The langchain/openai adapters usually expect /v1 for openai-compatible endpoints
        base_url = f"{OLLAMA_LOCAL_URL}/v1"
        api_key = "ollama" # api_key is required by LangChain but ignored by local Ollama
    else:
        base_url = OLLAMA_CLOUD_URL
        api_key = "dummy_cloud_key" # In a real scenario, this would be loaded from env vars
        print("Note: Using dummy API key for Ollama Cloud. In production, provide a valid API key.")

    print("\nCreating agent...")

    # Using the OpenAI adapter since it's an OpenAI compatible endpoint
    # Alternately could use Langchain backend.
    try:
        agent = await get_agent(
            backend="langchain",
            model=selected_model,
            api_key=api_key,
            base_url=base_url
        )
        print("✓ Agent created successfully")
    except Exception as e:
        print(f"✗ Failed to create agent: {e}")
        return

    print("\nConfiguring reasoning pipeline...")
    compactor = ThinkingCompactor(agent=agent)
    from midori_ai_reranker.embeddings import get_openai_embeddings
    embeddings = get_ollama_embeddings(base_url=base_url) if selected_type == "local" else get_openai_embeddings(api_key=api_key, base_url=base_url)
    reranker = RerankerPipeline(embeddings=embeddings) if embeddings else None
    config = PipelineConfig(
        enable_preprocessing=True,
        enable_working_awareness=True,
        enable_compaction=True,
        enable_reranking=True,
        parallel_execution=True,
        enable_metrics=True,
        log_level="INFO"
    )

    pipeline = ReasoningPipeline(agent=agent, config=config, compactor=compactor, reranker=reranker)
    print("✓ Pipeline created")

    request = PipelineRequest(prompt="Explain what makes a large language model capable of reasoning. Keep it concise.")
    print(f"\nRequest: {request.prompt}")
    print("\nProcessing...")

    # We will simulate the process here if it's a dummy key to avoid real connection errors in demo
    if api_key == "dummy_cloud_key":
         print("\n(Demo Mode: Cloud execution skipped due to dummy API key)")
         print("To run against the real cloud API, set a valid API key.")
         return

    try:
        result = await pipeline.process(request)
        print("\n" + "=" * 80)
        print("FINAL RESULT")
        print("=" * 80)
        print(result.final_response)
    except Exception as e:
        print(f"\nExecution failed: {e}")
        print("Make sure the model is pulled and available.")

if __name__ == "__main__":
    asyncio.run(main())
