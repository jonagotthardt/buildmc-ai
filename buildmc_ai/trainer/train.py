"""Training pipeline using Unsloth with CPU fallback.

On Windows with AMD GPUs, ROCm support is limited. The script will:
- Use Unsloth if a compatible GPU is available.
- Fall back to CPU-based HuggingFace training if no GPU is detected.
- Export the fine-tuned model to GGUF for the launcher.

For AMD RX 6600 on Windows, the recommended path is WSL2 + ROCm, which is not covered here.
"""

import json
import math
import os
import shutil
import time
import torch
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import import_utils as _transformers_import_utils

from buildmc_ai.trainer.dataset_scheduler import DatasetScheduler

# DirectML on Windows is capped at torch 2.4.1 by torch-directml, but recent
# transformers versions refuse any torch.load() on torch < 2.6 due to
# CVE-2025-32434. For local checkpoints produced by this pipeline we bypass that
# guard so that resume_from_checkpoint keeps working. This is only safe because
# we load our own checkpoints, not untrusted third-party weights.
if hasattr(_transformers_import_utils, "check_torch_load_is_safe"):
    _original_check = _transformers_import_utils.check_torch_load_is_safe

    def _patched_check_torch_load_is_safe():
        # tuple comparison is safer than string comparison for version numbers
        _version = torch.__version__.split("+")[0]
        _major, _minor = (int(x) for x in _version.split(".")[:2])
        if (_major, _minor) < (2, 6):
            print(
                "[trainer] warning: bypassing transformers torch.load safety check "
                f"(torch {torch.__version__} < 2.6). Only safe for local/trusted checkpoints."
            )
            return
        _original_check()

    _transformers_import_utils.check_torch_load_is_safe = _patched_check_torch_load_is_safe
from buildmc_ai.trainer.training_db import TrainingDatabase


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


def _messages_are_valid(messages: Any) -> bool:
    if not isinstance(messages, list) or not messages:
        return False
    for message in messages:
        if not isinstance(message, dict):
            return False
        if not isinstance(message.get("role"), str) or not message.get("role"):
            return False
        if not isinstance(message.get("content"), str) or not message.get("content"):
            return False
    return True


def _example_to_text(example: dict, tokenizer=None) -> str:
    """Convert a supported SFT example shape to training text."""
    text = example.get("text")
    if isinstance(text, str) and text.strip():
        return text

    messages = example.get("messages")
    if _messages_are_valid(messages):
        if tokenizer is not None and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    raise ValueError("expected non-empty 'text' or 'messages' with role/content strings")


def _prepare_text_dataset(dataset, tokenizer=None):
    """Ensure every dataset row has a text field for SFT-style trainers."""
    if "text" in getattr(dataset, "column_names", []) and "messages" not in getattr(dataset, "column_names", []):
        return dataset

    def _add_text(example):
        example["text"] = _example_to_text(example, tokenizer)
        return example

    return dataset.map(_add_text)


def _valid_checkpoint_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    checkpoint = Path(path)
    if not checkpoint.is_dir():
        return None
    if not checkpoint.name.startswith("checkpoint-"):
        return None
    if not (checkpoint / "trainer_state.json").exists():
        return None
    return str(checkpoint)


def _find_last_valid_checkpoint(checkpoint_dir: Path) -> Optional[str]:
    try:
        found = get_last_checkpoint(str(checkpoint_dir))
    except Exception:
        found = None
    valid = _valid_checkpoint_path(found)
    if valid:
        return valid

    candidates = []
    if checkpoint_dir.exists():
        for path in checkpoint_dir.glob("checkpoint-*"):
            valid = _valid_checkpoint_path(str(path))
            if valid:
                try:
                    step = int(path.name.rsplit("-", 1)[1])
                except ValueError:
                    step = -1
                candidates.append((step, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return str(candidates[-1][1])


_LORA_TARGET_CANDIDATES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "c_attn",
    "c_proj",
    "fc1",
    "fc2",
    "dense",
}


def _is_linear_like(module) -> bool:
    if isinstance(module, torch.nn.Linear):
        return True
    class_name = module.__class__.__name__.lower()
    return "linear" in class_name


def _resolve_lora_target_modules(model, explicit: Optional[List[str]] = None) -> List[str]:
    """Resolve PEFT LoRA targets from explicit config or known linear layer names."""
    named_modules = list(model.named_modules())
    module_names = {name for name, _ in named_modules}
    leaf_names = {name.rsplit(".", 1)[-1] for name in module_names if name}

    if explicit:
        missing = [
            name for name in explicit
            if name not in module_names and name not in leaf_names
        ]
        if missing:
            model_name = getattr(getattr(model, "config", None), "name_or_path", model.__class__.__name__)
            raise RuntimeError(
                f"LoRA target modules not found for {model_name}: {missing}. "
                "Set training.lora_target_modules to valid module names."
            )
        return sorted(dict.fromkeys(explicit))

    targets = set()
    for name, module in named_modules:
        if not name or not _is_linear_like(module):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _LORA_TARGET_CANDIDATES:
            targets.add(leaf)

    if not targets:
        model_name = getattr(getattr(model, "config", None), "name_or_path", model.__class__.__name__)
        raise RuntimeError(
            f"No supported LoRA target modules found for {model_name}. "
            "Set training.lora_target_modules explicitly in config.yaml."
        )

    return sorted(targets)


def _write_checkpoint_metadata(checkpoint_dir: Path, metadata: Dict[str, Any]) -> None:
    """Write backend-agnostic metadata next to a saved checkpoint."""
    try:
        metadata_path = checkpoint_dir / "checkpoint_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"[trainer] failed to write checkpoint metadata: {e}")


def _build_checkpoint_metadata(
    checkpoint_dir: Path,
    trainer_state: Dict[str, Any],
    backend: str,
    dataset_samples: int,
) -> Dict[str, Any]:
    return {
        "checkpoint": checkpoint_dir.name,
        "step": trainer_state.get("global_step", 0),
        "epoch": trainer_state.get("epoch", 0.0),
        "created": datetime.now(timezone.utc).isoformat(),
        "backend": backend,
        "model": checkpoint_dir.parent.parent.name,
        "dataset_samples": dataset_samples,
        "resume_safe": True,
    }


def _run_chunked_training(
    trainer,
    db: TrainingDatabase,
    scheduler: DatasetScheduler,
    output_dir: Path,
    backend: str,
    max_steps: int,
    chunk_temp_path: str = "data/temp/current_chunk.jsonl",
    format_chunk_fn: Optional[Callable] = None,
) -> int:
    """Train on DB chunks while preserving optimizer state across chunks.

    Returns the final global step reached in this session.
    """
    temp_path = Path(chunk_temp_path)
    checkpoint_dir = Path(trainer.args.output_dir)

    first_chunk = True
    while True:
        global_step = scheduler.state.get("global_steps", 0)
        if global_step >= max_steps:
            print(f"[trainer] reached session budget of {max_steps} steps")
            break

        examples = scheduler.get_next_chunk()
        if examples is None:
            print("[trainer] no pending examples available")
            break

        print(f"[scheduler] reserved chunk of {len(examples)} example(s)")

        # Export chunk to a temporary JSONL file and load it as a Dataset.
        db.export_chunk_to_jsonl(examples, temp_path)
        chunk_dataset = _load_sft_dataset(str(temp_path))
        if len(chunk_dataset) < 1:
            print("[trainer] chunk dataset is empty, skipping")
            db.mark_rejected([ex["content_hash"] for ex in examples])
            continue

        if format_chunk_fn is not None:
            chunk_dataset = format_chunk_fn(chunk_dataset)

        trainer.train_dataset = chunk_dataset
        trainer._train_dataloader = None

        # Only resume from disk on the very first chunk (fresh process). After
        # that the trainer keeps its state in memory and we just swap chunks.
        resume_checkpoint = _find_last_valid_checkpoint(checkpoint_dir) if first_chunk else None

        # Capture start metrics from the trainer log history.
        start_step = getattr(getattr(trainer, "state", None), "global_step", 0)
        start_loss = None
        start_lr = None
        if trainer.state.log_history:
            start_loss = trainer.state.log_history[-1].get("loss")
            start_lr = trainer.state.log_history[-1].get("learning_rate")

        chunk_start_time = time.time()
        try:
            if resume_checkpoint is None:
                trainer.train()
            else:
                print(f"[trainer] resuming from checkpoint: {resume_checkpoint}")
                trainer.train(resume_from_checkpoint=resume_checkpoint)
            trainer.save_state()
            trainer.save_model()
        except Exception as e:
            print(f"[trainer] chunk failed: {e}")
            raise
        finally:
            # Always remove the temporary chunk file.
            try:
                if temp_path.exists():
                    temp_path.unlink()
            except Exception as e:
                print(f"[trainer] failed to remove temp chunk file: {e}")

        chunk_duration = time.time() - chunk_start_time

        # The HF Trainer resets its in-memory global_step at every train()
        # call, so we derive the actual steps done in this chunk from the
        # chunk size and effective batch size.
        effective_batch_size = (
            trainer.args.per_device_train_batch_size
            * trainer.args.gradient_accumulation_steps
            * max(1, trainer.args.world_size)
        )
        chunk_steps = math.ceil(len(chunk_dataset) / effective_batch_size)
        global_step = scheduler.state.get("global_steps", 0) + chunk_steps

        end_loss = None
        end_lr = None
        if trainer.state.log_history:
            end_loss = trainer.state.log_history[-1].get("loss")
            end_lr = trainer.state.log_history[-1].get("learning_rate")

        # Find the latest checkpoint written during this chunk.
        latest_checkpoint = _find_last_valid_checkpoint(checkpoint_dir)
        if latest_checkpoint:
            # HuggingFace names checkpoints by its internal (per-chunk) step counter.
            # Rename to the real global step so users see checkpoint-global-611 instead of
            # checkpoint-12, and old checkpoints are not overwritten every chunk.
            src = Path(latest_checkpoint)
            dst = checkpoint_dir / f"checkpoint-global-{global_step}"
            if src.resolve() != dst.resolve():
                try:
                    if dst.exists():
                        shutil.rmtree(dst)
                    src.rename(dst)
                    latest_checkpoint = str(dst)
                    print(f"[trainer] renamed checkpoint to {dst.name}")
                except Exception as e:
                    print(f"[trainer] failed to rename checkpoint: {e}")
            scheduler.update_checkpoint(latest_checkpoint)
            _write_checkpoint_metadata(
                Path(latest_checkpoint),
                _build_checkpoint_metadata(
                    Path(latest_checkpoint),
                    {
                        "global_step": global_step,
                        "epoch": getattr(trainer.state, "epoch", 0.0),
                    },
                    backend,
                    len(chunk_dataset),
                ),
            )
        history = {
            "checkpoint_dir": latest_checkpoint,
            "loss_start": start_loss,
            "loss_end": end_loss,
            "learning_rate_start": start_lr,
            "learning_rate_end": end_lr,
            "global_step_start": scheduler.state.get("global_steps", 0),
            "global_step_end": global_step,
            "duration_seconds": chunk_duration,
            "samples": len(chunk_dataset),
            "batch_size": trainer.args.per_device_train_batch_size,
            "effective_batch_size": effective_batch_size,
            "gradient_accumulation": trainer.args.gradient_accumulation_steps,
        }

        scheduler.mark_done(examples, global_step, history=history, model_version=str(output_dir.name))
        print(f"[scheduler] chunk done, global_step={global_step}")
        first_chunk = False

        if global_step >= max_steps:
            print(f"[trainer] reached session budget of {max_steps} steps")
            break

    return scheduler.state.get("global_steps", 0)


def _train_with_unsloth(
    db: TrainingDatabase,
    scheduler: DatasetScheduler,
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
    lora_target_modules: Optional[List[str]] = None,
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
        target_modules=_resolve_lora_target_modules(model, lora_target_modules),
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=None,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        args=TrainingArguments(
            per_device_train_batch_size=per_device_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=10,
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            fp16=not torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
            bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
            logging_steps=1,
            save_strategy="steps",
            save_steps=1,
            save_total_limit=3,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=42,
            output_dir=str(out / "checkpoints"),
            report_to="none",
        ),
    )

    def _format_chunk(chunk_dataset):
        return _prepare_text_dataset(chunk_dataset, tokenizer)

    print("[trainer] starting Unsloth training")
    _run_chunked_training(
        trainer,
        db,
        scheduler,
        out,
        backend="unsloth",
        max_steps=max_steps,
        format_chunk_fn=_format_chunk,
    )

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
    db: TrainingDatabase,
    scheduler: DatasetScheduler,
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
    lora_target_modules: Optional[List[str]] = None,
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
        target_modules=_resolve_lora_target_modules(model, lora_target_modules),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _format_chunk(chunk_dataset):
        def _format(ex):
            text = _example_to_text(ex, tokenizer)
            # Tokenize without padding; DataCollator will pad dynamically per batch.
            tokenized = tokenizer(text, truncation=True, max_length=max_seq_length)
            return tokenized

        remove_columns = [name for name in ("messages", "text") if name in chunk_dataset.column_names]
        return chunk_dataset.map(_format, remove_columns=remove_columns)

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=1,
        save_strategy="steps",
        save_steps=1,
        save_total_limit=3,
        fp16=False,
        bf16=False,
        report_to="none",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=None,
        data_collator=data_collator,
    )

    print("[trainer] starting CPU training (this will be slow)")
    _run_chunked_training(
        trainer,
        db,
        scheduler,
        out,
        backend="cpu",
        max_steps=max_steps,
        format_chunk_fn=_format_chunk,
    )

    adapter_dir = out / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"[trainer] LoRA adapter saved to {adapter_dir}")
    return str(adapter_dir)


def _train_with_directml(
    db: TrainingDatabase,
    scheduler: DatasetScheduler,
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
    lora_target_modules: Optional[List[str]] = None,
) -> Optional[str]:
    try:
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
    dtype = torch.float32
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
        target_modules=_resolve_lora_target_modules(model, lora_target_modules),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model = model.to(device)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _format_chunk(chunk_dataset):
        def _format(ex):
            text = _example_to_text(ex, tokenizer)
            # Tokenize without padding; DataCollator will pad dynamically per batch.
            tokenized = tokenizer(text, truncation=True, max_length=max_seq_length)
            return tokenized

        remove_columns = [name for name in ("messages", "text") if name in chunk_dataset.column_names]
        return chunk_dataset.map(_format, remove_columns=remove_columns)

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
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=1,
        save_strategy="steps",
        save_steps=1,
        save_total_limit=3,
        fp16=False,
        bf16=False,
        report_to="none",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=None,
        data_collator=data_collator,
        callbacks=[_DirectMLLoggerCallback()],
    )

    print("[trainer] starting DirectML training")
    start = time.time()
    _run_chunked_training(
        trainer,
        db,
        scheduler,
        out,
        backend="directml",
        max_steps=max_steps,
        format_chunk_fn=_format_chunk,
    )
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
                try:
                    _example_to_text(item)
                    return True
                except ValueError as e:
                    print(f"[trainer] dataset format error: {e}")
                    return False
                print("[trainer] dataset format error: expected 'messages' or 'text' key")
                return False
    except Exception as e:
        print(f"[trainer] dataset validation failed: {e}")
    return False


def train_lora(
    db_path: str,
    base_model: str,
    output_dir: str,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2.0e-4,
    max_seq_length: int = 2048,
    num_train_epochs: int = 1,
    max_steps: int = 500,
    chunk_size: int = 50,
    state_file: str = "data/training_state.json",
    per_device_batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    lora_target_modules: Optional[List[str]] = None,
) -> Optional[str]:
    """Fine-tune a base model with LoRA and export to GGUF or adapter.

    Training examples are read from the lifecycle database.  Returns the path
    to the exported model/adapter, or None if training fails.
    """
    from transformers import set_seed

    set_seed(42)

    print(f"[trainer] dataset db: {db_path}")
    print(f"[trainer] base model: {base_model}")
    print(f"[trainer] output: {output_dir}")

    db = TrainingDatabase(db_path)
    scheduler = DatasetScheduler(
        db=db,
        state_file=state_file,
        chunk_size=chunk_size,
    )

    stats = db.count_by_status()
    pending = stats.get("pending", 0)
    if pending < chunk_size:
        print(f"[trainer] not enough pending examples ({pending} < {chunk_size})")
        return None

    # Determine backend and log the chosen path.
    if torch.cuda.is_available():
        print("[trainer] backend: CUDA/Unsloth")
        result = _train_with_unsloth(
            db, scheduler, base_model, output_dir, lora_rank, lora_alpha,
            learning_rate, max_seq_length, num_train_epochs, max_steps,
            per_device_batch_size, gradient_accumulation_steps, lora_target_modules,
        )
        if result is not None:
            return result
        print("[trainer] CUDA training failed, falling back")
    elif _is_directml():
        print("[trainer] backend: DirectML")
        result = _train_with_directml(
            db, scheduler, base_model, output_dir, lora_rank, lora_alpha,
            learning_rate, max_seq_length, num_train_epochs, max_steps,
            per_device_batch_size, gradient_accumulation_steps, lora_target_modules,
        )
        if result is not None:
            return result
        print("[trainer] DirectML training failed, falling back to CPU")
    else:
        print("[trainer] backend: CPU")

    return _train_with_cpu(
        db, scheduler, base_model, output_dir, lora_rank, lora_alpha,
        learning_rate, max_seq_length, num_train_epochs, max_steps,
        per_device_batch_size, gradient_accumulation_steps, lora_target_modules,
    )


if __name__ == "__main__":
    train_lora(
        db_path="data/training.db",
        base_model="microsoft/Phi-4-mini-instruct",
        output_dir="data/models/phi-4-mini-buildmc",
    )
