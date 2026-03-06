import asyncio
import argparse
import os

from midori_ai_agent_base import get_agent

from midori_ai_agents_demo import PipelineConfig
from midori_ai_agents_demo import PipelineRequest
from midori_ai_agents_demo import ReasoningPipeline

from midori_ai_reranker import DocumentReranker, get_huggingface_embeddings

async def run_scenario(scenario_type: str, description: str, backend: str, model: str, base_url: str):
    print(f"\n{'='*80}")
    print(f"Running Scenario: {scenario_type.upper()}")
    print(f"Using Model: {model} on {backend}")
    print(f"{'='*80}\n")

    agent = await get_agent(backend=backend, model=model, api_key="", base_url=base_url)

    config = PipelineConfig(
        enable_preprocessing=True,
        enable_working_awareness=True,
        enable_compaction=True,
        enable_reranking=False,
        parallel_execution=(scenario_type == "independent"),
        enable_metrics=True,
        enable_tracing=True
    )

    embeddings = get_huggingface_embeddings("all-MiniLM-L6-v2")
    reranker = DocumentReranker(embeddings=embeddings)

    pipeline = ReasoningPipeline(agent=agent, config=config, reranker=reranker)

    request = PipelineRequest(
        prompt=description,
        context="Focus on the organically coming up with ideas, developing, testing, marketing, promoting, selling/monetizing."
    )

    try:
        result = await pipeline.process(request)
        print(f"\nFinal Response for {scenario_type.upper()}:\n{result.final_response}\n")

        print(f"Total Duration: {result.total_duration_ms:.2f}ms")
        print("\nStage Breakdown:")
        for stage in result.stages:
            status_symbol = "✓" if stage.status.value == "completed" else "✗"
            print(f"  {status_symbol} {stage.stage_type.value:20s} {stage.status.value:10s} {stage.duration_ms:8.2f}ms")

    except Exception as e:
        print(f"Error processing pipeline: {e}")


async def main():
    parser = argparse.ArgumentParser(description="Run human-Sims reasoning pipeline simulation.")
    parser.add_argument("--backend", type=str, default="openai", help="Backend to use (e.g. huggingface, openai, langchain). Use openai for Ollama Cloud.")
    parser.add_argument("--model", type=str, default="qwen3.5:37b-cloud", help="Model to use (e.g. qwen3.5:37b-cloud, opus 4.5 gguf, gpt-4)")
    parser.add_argument("--base-url", type=str, default="https://docs.ollama.com/cloud", help="Base URL for the API endpoint (e.g. https://docs.ollama.com/cloud for Ollama)")

    args = parser.parse_args()

    tasks = [
        {
            "type": "collaborative",
            "description": "Create 5 human-Sims that work collaboratively to organically come up with ideas, develop, test, market, promote, sell/Monetize their creations."
        },
        {
            "type": "independent",
            "description": "Create 5 human-Sims that work independently to organically come up with ideas, develop, test, market, promote, sell/Monetize their creations."
        }
    ]

    for task in tasks:
        await run_scenario(task["type"], task["description"], args.backend, args.model, args.base_url)

if __name__ == "__main__":
    asyncio.run(main())
