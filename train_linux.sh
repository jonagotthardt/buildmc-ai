#!/bin/bash
# train_linux.sh — start BuildMC AI LoRA training on AMD RX 6600 (ROCm)

# gfx1032 is not officially supported by ROCm, but gfx1030 works with the override.
export HSA_OVERRIDE_GFX_VERSION=10.3.0

# Optional: limit VRAM/threads if you run into OOM.
# export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

cd "$(dirname "$0")"
source .venv/bin/activate

python - <<'PY'
from buildmc_ai.trainer.train import train_lora
from pathlib import Path

# Default training run
result = train_lora(
    dataset_path="data/datasets/sft.jsonl",
    base_model="microsoft/Phi-4-mini-instruct",
    output_dir="data/models/phi-4-mini-buildmc",
    lora_rank=16,
    lora_alpha=32,
    learning_rate=2.0e-4,
    max_seq_length=2048,
    num_train_epochs=3,
    per_device_batch_size=1,
    gradient_accumulation_steps=4,
)

if result:
    print(f"[train_linux] finished. output: {result}")
    # Keep a copy as the current best model for the launcher
    best_path = Path(result)
    if best_path.is_file():
        target = Path("data/models/best_model.gguf")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(best_path.read_bytes())
        print(f"[train_linux] copied to {target}")
else:
    print("[train_linux] training failed")
    exit(1)
PY
