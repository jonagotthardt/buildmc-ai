"""Read-only checkpoint observability layer.

Scans ``output_dir/checkpoints`` for saved checkpoints, reads their
``trainer_state.json`` and ``checkpoint_metadata.json`` files, and returns a
unified training status object.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for entry in os.scandir(path):
            if entry.is_file(follow_symlinks=False):
                total += entry.stat().st_size
            elif entry.is_dir(follow_symlinks=False):
                total += _dir_size_bytes(Path(entry.path))
    except Exception:
        pass
    return total


def _seconds_ago_text(seconds: float) -> str:
    if seconds < 60:
        return f"vor {int(seconds)} Sekunden"
    if seconds < 3600:
        return f"vor {int(seconds // 60)} Minuten"
    if seconds < 86400:
        return f"vor {int(seconds // 3600)} Stunden"
    return f"vor {int(seconds // 86400)} Tagen"


class CheckpointStatusService:
    """Aggregates training status from checkpoint metadata without writing files."""

    def __init__(
        self,
        output_dir: str | Path,
        max_steps: int = 500,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.max_steps = max_steps

    def _checkpoint_dirs(self) -> list[Path]:
        checkpoint_root = self.output_dir / "checkpoints"
        if not checkpoint_root.exists():
            return []
        return sorted(
            [p for p in checkpoint_root.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
            key=lambda p: int(p.name.rsplit("-", 1)[1]) if p.name.rsplit("-", 1)[1].isdigit() else -1,
        )

    def _read_json(self, path: Path) -> Optional[dict[str, Any]]:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _parse_trainer_state(self, checkpoint_dir: Path) -> dict[str, Any]:
        state_path = checkpoint_dir / "trainer_state.json"
        state = self._read_json(state_path) or {}
        return {
            "global_step": state.get("global_step", 0),
            "epoch": state.get("epoch", 0.0),
            "max_steps": state.get("max_steps", self.max_steps),
            "num_train_epochs": state.get("num_train_epochs", 1),
            "learning_rate": state.get("learning_rate", 0.0),
            "loss": self._latest_loss(state.get("log_history", [])),
            "log_history": state.get("log_history", []),
        }

    @staticmethod
    def _latest_loss(log_history: list[dict[str, Any]]) -> Optional[float]:
        for entry in reversed(log_history):
            if "loss" in entry:
                return entry["loss"]
        return None

    def _parse_checkpoint_metadata(self, checkpoint_dir: Path, include_size: bool = True) -> dict[str, Any]:
        metadata_path = checkpoint_dir / "checkpoint_metadata.json"
        metadata = self._read_json(metadata_path) or {}
        created = metadata.get("created", "")
        last_save = datetime.fromisoformat(created) if created else None
        size_bytes = _dir_size_bytes(checkpoint_dir) if include_size else 0
        return {
            "checkpoint": metadata.get("checkpoint", checkpoint_dir.name),
            "step": metadata.get("step", 0),
            "epoch": metadata.get("epoch", 0.0),
            "backend": metadata.get("backend", "unknown"),
            "model": metadata.get("model", self.output_dir.name),
            "dataset_samples": metadata.get("dataset_samples", 0),
            "resume_safe": metadata.get("resume_safe", True),
            "created": created,
            "last_save": last_save.isoformat() if last_save else "",
            "last_save_seconds_ago": int(time.time() - last_save.timestamp()) if last_save else None,
            "last_save_text": _seconds_ago_text(time.time() - last_save.timestamp()) if last_save else "",
            "gpu": metadata.get("gpu", "unknown"),
            "checkpoint_size_bytes": size_bytes,
            "checkpoint_size_gb": round(size_bytes / 1024 / 1024 / 1024, 2) if include_size else 0.0,
        }

    def get_status(self) -> dict[str, Any]:
        """Return a unified training status object."""
        checkpoints = self._checkpoint_dirs()
        if not checkpoints:
            return {
                "current_checkpoint": None,
                "current_checkpoint_dir": None,
                "global_step": 0,
                "max_steps": self.max_steps,
                "epoch": 0.0,
                "total_epochs": 0,
                "current_loss": None,
                "learning_rate": 0.0,
                "progress_percent": 0.0,
                "resume_available": False,
                "resume_source": None,
                "backend": "unknown",
                "model": self.output_dir.name,
                "dataset_samples": 0,
                "last_save": "",
                "last_save_seconds_ago": None,
                "last_save_text": "",
                "gpu": "unknown",
                "checkpoint_size_gb": 0.0,
                "checkpoints": [],
            }

        latest = checkpoints[-1]
        trainer_state = self._parse_trainer_state(latest)
        metadata = self._parse_checkpoint_metadata(latest)
        # Prefer the global step/epoch written by the scheduler in metadata over the
        # per-chunk values that HuggingFace's trainer_state.json contains.
        current_step = metadata.get("step") or trainer_state["global_step"]
        max_steps = self.max_steps
        progress = (current_step / max_steps * 100.0) if max_steps > 0 else 0.0
        total_epochs = trainer_state.get("num_train_epochs") or 1

        # Build per-checkpoint summary list.
        checkpoint_summaries = []
        for cp_dir in checkpoints:
            ts = self._parse_trainer_state(cp_dir)
            md = self._parse_checkpoint_metadata(cp_dir, include_size=False)
            checkpoint_summaries.append({
                "name": cp_dir.name,
                "step": md.get("step") or ts["global_step"],
                "epoch": md.get("epoch") or ts["epoch"],
                "loss": ts["loss"],
                "backend": md["backend"],
                "dataset_samples": md["dataset_samples"],
            })

        return {
            "current_checkpoint": metadata.get("checkpoint") or latest.name,
            "current_checkpoint_dir": str(latest),
            "global_step": current_step,
            "max_steps": max_steps,
            "epoch": metadata.get("epoch") or trainer_state["epoch"],
            "total_epochs": total_epochs,
            "current_loss": trainer_state["loss"],
            "learning_rate": trainer_state["learning_rate"],
            "progress_percent": round(progress, 2),
            "resume_available": metadata["resume_safe"] and current_step < max_steps,
            "resume_source": str(latest) if metadata["resume_safe"] and current_step < max_steps else None,
            "backend": metadata["backend"],
            "model": metadata["model"],
            "dataset_samples": metadata["dataset_samples"],
            "last_save": metadata["last_save"],
            "last_save_seconds_ago": metadata["last_save_seconds_ago"],
            "last_save_text": metadata["last_save_text"],
            "gpu": metadata["gpu"],
            "checkpoint_size_gb": metadata["checkpoint_size_gb"],
            "checkpoints": checkpoint_summaries,
        }

    def get_checkpoint_metadata(self, checkpoint_name: str) -> Optional[dict[str, Any]]:
        """Return parsed metadata for a specific checkpoint."""
        checkpoint_dir = self.output_dir / "checkpoints" / checkpoint_name
        if not checkpoint_dir.exists():
            return None
        return {
            **self._parse_checkpoint_metadata(checkpoint_dir),
            **self._parse_trainer_state(checkpoint_dir),
        }
