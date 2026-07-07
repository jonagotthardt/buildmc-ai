# BuildMC AI

A local, self-improving AI engine for the BuildMC Launcher.

BuildMC AI continuously researches Minecraft and the launcher, builds a knowledge base, and fine-tunes a local language model on the user's own PC.

## What it does

1. **Research** — crawls Minecraft wikis, mod pages, patch notes, and launcher docs.
2. **Extract** — turns raw pages into structured knowledge (facts, Q&A, how-to guides).
3. **Curate** — removes duplicates, low-quality content, and sensitive data.
4. **Train** — fine-tunes a small local LLM (Phi-4-mini / Llama-3.2-3B) with LoRA/QLoRA.
5. **Evaluate** — benchmarks the new model against the current one.
6. **Deploy** — exports the better model to GGUF so the launcher can use it.

## Quick start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the research crawler once
python -m buildmc_ai.crawler.cli

# Start the knowledge base query server
python -m buildmc_ai.kb.cli

# Start the full scheduler (research + training loop)
python -m buildmc_ai.scheduler.main
```

## Project structure

- `buildmc_ai/crawler/` — web and API data collection
- `buildmc_ai/kb/` — knowledge base and vector database
- `buildmc_ai/trainer/` — Unsloth fine-tuning scripts
- `buildmc_ai/benchmark/` — evaluation suite
- `buildmc_ai/scheduler/` — 24/7 loop and task orchestration
- `data/` — raw crawls, knowledge base, models, datasets

## Hardware requirements

- AMD RX 6600 8 GB VRAM or similar is enough for 3B model LoRA fine-tuning.
- Training runs only when the PC is idle, on AC power, and thermals are OK.
