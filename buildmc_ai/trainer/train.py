"""Training pipeline using Unsloth with CPU fallback.

On Windows with AMD GPUs, ROCm support is limited. The script will:
- Use Unsloth if a compatible GPU is available.
- Fall back to CPU-based HuggingFace training if no GPU is detected.
- Export the fine-tuned model to GGUF for the launcher.

For AMD RX 6600 on Windows, the recommended path is WSL2 + ROCm, which is not covered here.
"""

import json
import os
import torch
from pathlib import Path
from typing import Optional


def _has_gpu() -> bool:
    if torch.cuda.is_available():
        return True
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return True
    try:
        import torch_directml
        return torch_directml.device_count() > 0
    except ImportError:
        return False


def _get_directml_device():
    import torch_directml
    return torch_directml.device(0)


def _sft_examples_generator(path: str):
    """Yield SFT examples from a JSONL file one at a time."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _load_sft_dataset(path: str):
    """Load SFT dataset from JSONL file lazily."""
    from datasets import Dataset
    return Dataset.from_generator(_sft_examples_generator, gen_kwargs={"path": path})


def _train_with_unsloth(
    dataset_path: str,
    base_model: str,
    output_dir: str,
    lora_rank: int,
    lora_alpha: int,
    learning_rate: float,
    max_seq_length: int,
    num_train_epochs: int,
    max_steps: int,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
) -> Optional[str]:
    try:
        from unsloth import FastLanguageModel
        from trl import SFTTrainer
        from transformers import TrainingArguments
    except ImportError as e:
        print(f"[trainer] Unsloth not available: {e}")
        return None

    print(f"[trainer] loading base model {base_model} with Unsloth")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    dataset = _load_sft_dataset(dataset_path)
    if len(dataset) < 10:
        print("[trainer] not enough training examples")
        return None

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        args=TrainingArguments(
            per_device_train_batch_size=per_device_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=10,
            max_steps=max_steps,
            learning_rate=learning_rate,
            fp16=not torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
            bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=42,
            output_dir=str(out / "checkpoints"),
            report_to="none",
        ),
    )

    print("[trainer] starting Unsloth training")
    trainer.train()

    # Save LoRA adapter
    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"[trainer] LoRA adapter saved to {adapter_dir}")

    # Export to GGUF (requires llama.cpp conversion)
    gguf_path = out / "model.gguf"
    try:
        model.save_pretrained_gguf(str(gguf_path), tokenizer, quantization_method="q4_k_m")
        print(f"[trainer] GGUF model saved to {gguf_path}")
        return str(gguf_path)
    except Exception as e:
        print(f"[trainer] GGUF export failed: {e}")
        print("[trainer] adapter is available; manual GGUF conversion needed")
        return str(adapter_dir)


def _train_with_cpu(
    dataset_path: str,
    base_model: str,
    output_dir: str,
    lora_rank: int,
    lora_alpha: int,
    learning_rate: float,
    max_seq_length: int,
    num_train_epochs: int,
    max_steps: int,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
) -> Optional[str]:
    try:
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            TrainingArguments,
            Trainer,
        )
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        print(f"[trainer] CPU training dependencies missing: {e}")
        return None

    print(f"[trainer] loading base model {base_model} for CPU training")
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    dataset = _load_sft_dataset(dataset_path)
    if len(dataset) < 10:
        print("[trainer] not enough training examples")
        return None

    def _format(ex):
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            text = tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in ex["messages"])
        # Tokenize without padding; DataCollator will pad dynamically per batch.
        tokenized = tokenizer(text, truncation=True, max_length=max_seq_length)
        return tokenized

    dataset = dataset.map(_format, remove_columns=["messages", "text"])

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        max_steps=max_steps,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=1,
        save_strategy="epoch",
        fp16=False,
        bf16=False,
        report_to="none",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    print("[trainer] starting CPU training (this will be slow)")
    trainer.train()

    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"[trainer] LoRA adapter saved to {adapter_dir}")
    return str(adapter_dir)


def _train_with_directml(
    dataset_path: str,
    base_model: str,
    output_dir: str,
    lora_rank: int,
    lora_alpha: int,
    learning_rate: float,
    max_seq_length: int,
    num_train_epochs: int,
    max_steps: int,
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
) -> Optional[str]:
    try:
        import time

        import torch_directml
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            TrainerCallback,
            TrainingArguments,
            Trainer,
        )
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        print(f"[trainer] DirectML training dependencies missing: {e}")
        return None

    device = _get_directml_device()
    dtype = torch.float16 if torch_directml.device_count() > 0 else torch.float32
    print(f"[trainer] DirectML device={device} dtype={dtype}")
    print(f"[trainer] DirectML config: per_device_batch_size={per_device_batch_size}, "
          f"gradient_accumulation_steps={gradient_accumulation_steps}, "
          f"effective_batch_size={per_device_batch_size * gradient_accumulation_steps}, "
          f"max_seq_length={max_seq_length}")

    print(f"[trainer] loading base model {base_model} for DirectML training")
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
    model = model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    dataset = _load_sft_dataset(dataset_path)
    num_examples = len(dataset)
    if num_examples < 10:
        print("[trainer] not enough training examples")
        return None
    print(f"[trainer] loaded {num_examples} training examples")

    def _format(ex):
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            text = tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in ex["messages"])
        # Tokenize without padding; DataCollator will pad dynamically per batch.
        tokenized = tokenizer(text, truncation=True, max_length=max_seq_length)
        return tokenized

    dataset = dataset.map(_format, remove_columns=["messages", "text"])

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    class _DirectMLLoggerCallback(TrainerCallback):
        """Log step timing and basic resource usage for DirectML training."""
        def __init__(self):
            self._last_step_time = None

        def on_step_begin(self, args, state, control, **kwargs):
            self._last_step_time = time.time()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            elapsed = None
            if self._last_step_time is not None:
                elapsed = time.time() - self._last_step_time
            step = state.global_step
            loss = None
            if state.log_history:
                loss = state.log_history[-1].get("loss")
            msg = f"[trainer] step={step}"
            if loss is not None:
                msg += f" loss={loss:.4f}"
            if elapsed is not None:
                msg += f" step_time={elapsed:.3f}s"
            try:
                import psutil
                cpu = psutil.cpu_percent(interval=None)
                msg += f" cpu={cpu:.1f}%"
            except Exception:
                pass
            print(msg)
            return control

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        max_steps=max_steps,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=1,
        save_strategy="epoch",
        fp16=False,
        bf16=False,
        report_to="none",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=data_collator,
        callbacks=[_DirectMLLoggerCallback()],
    )

    print("[trainer] starting DirectML training")
    start = time.time()
    trainer.train()
    elapsed = time.time() - start
    print(f"[trainer] DirectML training finished in {elapsed:.1f}s")

    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"[trainer] LoRA adapter saved to {adapter_dir}")
    return str(adapter_dir)


def _is_directml() -> bool:
    try:
        import torch_directml
        return torch_directml.device_count() > 0
    except ImportError:
        return False


def _validate_dataset_format(dataset_path: str) -> bool:
    """Check that the first non-empty JSONL line has the expected format."""
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if "messages" in item or "text" in item:
                    return True
                print("[trainer] dataset format error: expected 'messages' or 'text' key")
                return False
    except Exception as e:
        print(f"[trainer] dataset validation failed: {e}")
    return False


def train_lora(
    dataset_path: str,
    base_model: str,
    output_dir: str,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2.0e-4,
    max_seq_length: int = 2048,
    num_train_epochs: int = 3,
    max_steps: int = 500,
    per_device_batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
) -> Optional[str]:
    """Fine-tune a base model with LoRA and export to GGUF or adapter.

    Returns the path to the exported model/adapter, or None if training fails.
    """
    from transformers import set_seed

    set_seed(42)

    print(f"[trainer] dataset: {dataset_path}")
    print(f"[trainer] base model: {base_model}")
    print(f"[trainer] output: {output_dir}")

    if not Path(dataset_path).exists():
        print(f"[trainer] dataset not found: {dataset_path}")
        return None

    if not _validate_dataset_format(dataset_path):
        print("[trainer] aborting: dataset format is invalid")
        return None

    # Determine backend and log the chosen path.
    if torch.cuda.is_available():
        print("[trainer] backend: CUDA/Unsloth")
        result = _train_with_unsloth(
            dataset_path, base_model, output_dir, lora_rank, lora_alpha,
            learning_rate, max_seq_length, num_train_epochs, max_steps,
            per_device_batch_size, gradient_accumulation_steps,
        )
        if result is not None:
            return result
        print("[trainer] CUDA training failed, falling back")
    elif _is_directml():
        print("[trainer] backend: DirectML")
        result = _train_with_directml(
            dataset_path, base_model, output_dir, lora_rank, lora_alpha,
            learning_rate, max_seq_length, num_train_epochs, max_steps,
            per_device_batch_size, gradient_accumulation_steps,
        )
        if result is not None:
            return result
        print("[trainer] DirectML training failed, falling back to CPU")
    else:
        print("[trainer] backend: CPU")

    return _train_with_cpu(
        dataset_path, base_model, output_dir, lora_rank, lora_alpha,
        learning_rate, max_seq_length, num_train_epochs, max_steps,
        per_device_batch_size, gradient_accumulation_steps,
    )


if __name__ == "__main__":
    train_lora(
        dataset_path="data/datasets/sft.jsonl",
        base_model="microsoft/Phi-4-mini-instruct",
        output_dir="data/models/phi-4-mini-buildmc",
    )
