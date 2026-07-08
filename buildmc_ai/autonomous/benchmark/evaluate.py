"""Benchmark suite placeholder.

Will evaluate a model against a set of Minecraft and launcher questions.
"""

from pathlib import Path


BENCHMARK_QUESTIONS = [
    {
        "question": "How do I craft a crafting table in Minecraft?",
        "expected": "Place four wooden planks in a 2x2 grid in the crafting menu.",
    },
    {
        "question": "What is Fabric and how is it different from Forge?",
        "expected": "Fabric is a lightweight mod loader for Minecraft, often updated faster than Forge.",
    },
    {
        "question": "How much RAM should I allocate to Minecraft?",
        "expected": "For vanilla 2-4 GB is enough; for heavy modpacks 6-8 GB or more.",
    },
    {
        "question": "What does 'Out of Memory' mean in the launcher?",
        "expected": "Minecraft ran out of allocated RAM. Increase the max RAM in the instance settings.",
    },
]


def evaluate_model(model_path: str) -> dict:
    """Placeholder benchmark."""
    print(f"[benchmark] evaluating {model_path}")
    return {
        "model": model_path,
        "total": len(BENCHMARK_QUESTIONS),
        "score": 0.0,
        "details": "Benchmark not yet implemented. Requires a running inference backend.",
    }


if __name__ == "__main__":
    result = evaluate_model("data/models/current.gguf")
    print(result)
