"""24/7 scheduler that orchestrates research, knowledge base updates, training data generation,
model training, evaluation, and deployment.
"""

import json
import os
import time
import psutil
from datetime import datetime, timedelta
from pathlib import Path

from buildmc_ai.config import load_config, get_data_dir
from buildmc_ai.crawler.cli import run_crawl
from buildmc_ai.kb.knowledge_base import KnowledgeBase
from buildmc_ai.trainer.dataset_generator import generate_sft_from_kb, generate_dpo_from_feedback
from buildmc_ai.trainer.train import train_lora
from buildmc_ai.trainer.training_db import TrainingDatabase
from buildmc_ai.autonomous.benchmark.evaluate import evaluate_model


def _is_gpu_available() -> bool:
    try:
        import torch
        if torch.cuda.is_available():
            return True
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True
        try:
            import torch_directml
            if torch_directml.device_count() > 0:
                return True
        except Exception:
            pass
        return False
    except Exception:
        return False


def _is_system_idle(pause_processes: list) -> bool:
    """Check if any process that should pause training is running."""
    for proc in psutil.process_iter(["name"]):
        try:
            if proc.info["name"] in pause_processes:
                return False
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return True


def _ac_power_connected() -> bool:
    """Check if the system is on AC power.

    psutil.sensors_battery() can mistake USB device batteries (e.g. PS
    controllers) for a laptop battery. We therefore only trust power supplies
    whose SCOPE is "System" (or missing) and ignore SCOPE="Device".
    """
    try:
        supply_dir = Path("/sys/class/power_supply")
        if not supply_dir.exists():
            return True

        entries = [p for p in supply_dir.iterdir() if p.is_dir() or p.is_symlink()]
        if not entries:
            return True

        # Read details for each power supply
        supplies = []
        for entry in entries:
            uevent = entry / "uevent"
            if not uevent.exists():
                continue
            info = {}
            for line in uevent.read_text(encoding="utf-8").splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    info[key] = value
            supplies.append((entry.name, info))

        # If every battery is a device-scope battery (controller/headset), ignore it
        battery_entries = [
            (name, info)
            for name, info in supplies
            if info.get("POWER_SUPPLY_TYPE", "").lower() == "battery"
        ]
        if battery_entries and all(
            info.get("POWER_SUPPLY_SCOPE", "").lower() == "device"
            for _, info in battery_entries
        ):
            return True

        # Check for AC/mains power supply
        for name, info in supplies:
            ptype = info.get("POWER_SUPPLY_TYPE", "").lower()
            if ptype in ("mains", "ups"):
                online = info.get("POWER_SUPPLY_ONLINE", "1")
                return online == "1"

        # Fall back to psutil's combined reading for genuine system batteries
        battery = psutil.sensors_battery()
        if battery is None:
            return True
        return bool(battery.power_plugged)
    except Exception:
        return True


def _count_dataset_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _scheduler_state_path() -> Path:
    return get_data_dir() / "scheduler_state.json"


def _load_scheduler_state() -> dict:
    path = _scheduler_state_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_scheduler_state(last_research: datetime, last_training: datetime):
    path = _scheduler_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "last_research": last_research.isoformat(),
        "last_training": last_training.isoformat(),
    }
    path.write_text(json.dumps(state), encoding="utf-8")


def _deploy_if_better(model_path: str, score: float, config) -> bool:
    """Copy the new model to the launcher model directory if it passes a basic score check."""
    output_dir = Path(config.launcher.model_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_path = output_dir / "best_model.gguf"
    score_path = output_dir / "best_score.json"

    best_score = 0.0
    if score_path.exists():
        try:
            best_score = json.loads(score_path.read_text(encoding="utf-8")).get("score", 0.0)
        except Exception:
            pass

    if score > best_score:
        import shutil
        src = Path(model_path)
        if src.exists():
            shutil.copy2(src, best_path)
            score_path.write_text(json.dumps({"score": score, "date": datetime.now().isoformat()}), encoding="utf-8")
            print(f"[scheduler] deployed new best model: {best_path} (score {score:.3f})")
            return True

    print(f"[scheduler] new model score {score:.3f} did not beat {best_score:.3f}")
    return False


def run_research_phase(config):
    """Run crawler and update knowledge base.

    The crawler now picks topics autonomously from the research catalog.
    """
    from buildmc_ai.research.planner import plan_next_topics

    print("[scheduler] starting research phase")
    plans = plan_next_topics(count=3)
    for plan in plans:
        print(f"[scheduler] planned research: {plan.category} > {plan.topic} ({plan.priority})")
    run_crawl(plans=plans, include_legacy_sources=False)

    data_dir = get_data_dir()
    raw_path = data_dir / "raw" / "crawl.json"

    kb = KnowledgeBase(
        documents_path=config.knowledge_base.documents_path,
        vector_db_path=config.knowledge_base.vector_db_path,
    )
    kb.load()
    if raw_path.exists():
        kb.ingest_from_raw(
            str(raw_path),
            chunk_size=config.knowledge_base.chunk_size,
            chunk_overlap=config.knowledge_base.chunk_overlap,
        )


def run_training_phase(config):
    """Generate training data and train a new model if enough data is available."""
    if not config.training.enabled:
        print("[scheduler] training is disabled in config, skipping training phase")
        return None

    print("[scheduler] starting training phase")
    data_dir = get_data_dir()
    kb_path = Path(config.knowledge_base.documents_path) / "chunks.json"
    feedback_path = Path(config.launcher.feedback_path)

    db_path = Path(config.training.training_db_path)
    dpo_path = data_dir / "datasets" / "dpo.jsonl"

    # Migrate legacy sft.jsonl once if the lifecycle DB does not exist yet.
    legacy_sft_path = data_dir / "datasets" / "sft.jsonl"
    if not db_path.exists() and legacy_sft_path.exists():
        print(f"[scheduler] migrating legacy SFT dataset into {db_path}")
        db = TrainingDatabase(db_path)
        imported, duplicates = db.import_existing_sft_jsonl(str(legacy_sft_path))
        print(f"[scheduler] migrated {imported} examples ({duplicates} duplicates)")

    db = TrainingDatabase(db_path)
    generate_sft_from_kb(str(kb_path), str(db_path))
    generate_dpo_from_feedback(str(feedback_path), str(dpo_path))

    stats = db.count_by_status()
    pending = stats.get("pending", 0)
    if pending < config.training.min_new_examples:
        print(f"[scheduler] only {pending} pending examples, need {config.training.min_new_examples}; skipping training")
        return None

    if not _is_system_idle(config.training.pause_while_processes):
        print("[scheduler] system not idle (Minecraft or other process running); skipping training")
        return None

    if not _ac_power_connected():
        print("[scheduler] not on AC power; skipping training")
        return None

    if config.training.require_gpu and not _is_gpu_available():
        print("[scheduler] GPU required but not available; skipping training")
        print("[scheduler] see docs/AMD_SETUP.md for AMD GPU setup")
        return None

    model_name = config.training.base_model.replace("/", "_")
    output_dir = data_dir / "models" / f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    model_path = train_lora(
        db_path=str(db_path),
        base_model=config.training.base_model,
        output_dir=str(output_dir),
        lora_rank=config.training.lora_rank,
        lora_alpha=config.training.lora_alpha,
        learning_rate=config.training.learning_rate,
        max_seq_length=config.training.max_seq_length,
        num_train_epochs=config.training.num_train_epochs,
        max_steps=config.training.max_steps,
        chunk_size=config.training.chunk_size,
        state_file=config.training.state_file,
        per_device_batch_size=config.training.per_device_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        lora_target_modules=config.training.lora_target_modules,
    )

    return model_path


def run_evaluation_phase(model_path: str, config) -> float:
    """Benchmark the new model and return a score."""
    print("[scheduler] starting evaluation phase")
    result = evaluate_model(model_path)
    return float(result.get("score", 0.0))


def main():
    config = load_config()
    print(f"[{config.app.name}] scheduler starting...")
    print(f"[scheduler] research interval: {config.research.interval_hours}h")
    print(f"[scheduler] training interval: {config.training.interval_hours}h")
    print(f"[scheduler] GPU available: {_is_gpu_available()}")

    state = _load_scheduler_state()
    last_research = datetime.fromisoformat(state.get("last_research", datetime.min.isoformat()))
    last_training = datetime.fromisoformat(state.get("last_training", datetime.min.isoformat()))

    while True:
        now = datetime.now()

        if now - last_research >= timedelta(hours=config.research.interval_hours):
            try:
                run_research_phase(config)
                last_research = now
            except Exception as e:
                print(f"[scheduler] research phase failed: {e}")
            _save_scheduler_state(last_research, last_training)

        if now - last_training >= timedelta(hours=config.training.interval_hours):
            try:
                model_path = run_training_phase(config)
                if model_path:
                    score = run_evaluation_phase(model_path, config)
                    _deploy_if_better(model_path, score, config)
                last_training = now
            except Exception as e:
                print(f"[scheduler] training phase failed: {e}")
            _save_scheduler_state(last_research, last_training)

        # Sleep for a short while to avoid busy waiting
        time.sleep(60)


if __name__ == "__main__":
    main()
