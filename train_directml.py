import os
import torch
from pathlib import Path
from buildmc_ai.config import load_config
from buildmc_ai.trainer.train import train_lora
from buildmc_ai.utils.resource_limits import apply_limits

# Ensure relative paths (config.yaml, data/, etc.) resolve from the project root
# regardless of where the script is launched from.
_PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(_PROJECT_ROOT)

cfg = load_config()
# Training should use full GPU/CPU power - no CPU throttling
# Only apply RAM limit and high priority for training
apply_limits(
    max_cpu_percent=None,
    max_ram_gb=cfg.resources.max_ram_gb,
    max_cores=None,
    priority="high",
    torch_threads=0,
    limit_affinity=False,
)
training_cfg = cfg.training

try:
    import torch_directml
    if torch_directml.device_count() > 0:
        device = torch_directml.device(0)
        print('DirectML device:', device)
    else:
        print('[train_directml] no DirectML device found, using CPU')
        device = torch.device('cpu')
except ImportError:
    print('[train_directml] DirectML not installed, using CPU')
    device = torch.device('cpu')
except Exception as e:
    print(f'[train_directml] DirectML error ({e}), using CPU')
    device = torch.device('cpu')

base_model = training_cfg.base_model
model_output_dir = getattr(cfg, 'launcher', None) and getattr(cfg.launcher, 'model_output_dir', None) or 'data/models'
output_dir = Path(model_output_dir) / 'smollm-360m-buildmc'
output_dir.mkdir(parents=True, exist_ok=True)

result = train_lora(
    db_path=training_cfg.training_db_path,
    base_model=base_model,
    output_dir=str(output_dir),
    lora_rank=training_cfg.lora_rank,
    lora_alpha=training_cfg.lora_alpha,
    learning_rate=training_cfg.learning_rate,
    max_seq_length=training_cfg.max_seq_length,
    num_train_epochs=training_cfg.num_train_epochs,
    max_steps=training_cfg.max_steps,
    chunk_size=training_cfg.chunk_size,
    state_file=training_cfg.state_file,
    per_device_batch_size=training_cfg.per_device_batch_size,
    gradient_accumulation_steps=training_cfg.gradient_accumulation_steps,
    lora_target_modules=training_cfg.lora_target_modules,
)

if not result:
    print('[train_windows] training failed')
    exit(1)

print(f'[train_windows] finished. output: {result}')
result_path = Path(result)

# Deploy: if we got a GGUF file, copy it; otherwise merge the adapter and save a HF model
models_dir = Path('data/models')
models_dir.mkdir(parents=True, exist_ok=True)

def _deploy_gguf(src: Path):
    target = models_dir / 'best_model.gguf'
    target.write_bytes(src.read_bytes())
    print(f'[train_windows] deployed GGUF to {target}')


def _deploy_hf_model(adapter_dir: Path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_dir = models_dir / 'best_model'
    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f'[train_windows] merging adapter from {adapter_dir} into {base_model}')
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()
    model.save_pretrained(merged_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.save_pretrained(merged_dir)
    # Also create a marker so the API knows this is a HF model, not GGUF
    (merged_dir / 'model_type.txt').write_text('huggingface', encoding='utf-8')
    print(f'[train_windows] deployed merged HF model to {merged_dir}')


if result_path.is_file() and result_path.suffix == '.gguf':
    _deploy_gguf(result_path)
else:
    adapter_dir = result_path if result_path.is_dir() else Path(output_dir) / 'adapter'
    if adapter_dir.exists():
        _deploy_hf_model(adapter_dir)
    else:
        print('[train_windows] no deployable model found')
        exit(1)
