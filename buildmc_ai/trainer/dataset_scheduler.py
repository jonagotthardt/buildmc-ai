import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from buildmc_ai.trainer.training_db import TrainingDatabase


class DatasetScheduler:
    """Persistent chunk-based scheduler for incremental SFT training.

    Uses ``TrainingDatabase`` as the source of truth for the example lifecycle.
    The local JSON state file only tracks ``global_steps`` and the last
    checkpoint/training time so that training can resume across sessions.
    """

    def __init__(
        self,
        db: TrainingDatabase,
        state_file: str = "data/training_state.json",
        chunk_size: int = 50,
        stale_after_minutes: int = 120,
    ):
        self.db = db
        self.state_file = Path(state_file)
        self.chunk_size = chunk_size
        self.stale_after_minutes = stale_after_minutes

        self.state = self._load_or_init_state()
        self._reset_stale()

    def _load_or_init_state(self) -> dict:
        if not self.state_file.exists():
            return self._fresh_state()

        try:
            state = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[scheduler] failed to load state: {e}, starting fresh")
            self._archive_broken_state()
            return self._fresh_state()

        # Ensure all expected keys exist.
        defaults = self._fresh_state()
        for key, value in defaults.items():
            state.setdefault(key, value)
        return state

    def _fresh_state(self) -> dict:
        return {
            "global_steps": 0,
            "last_training_time": None,
            "current_checkpoint": None,
            "last_checkpoint_dir": None,
        }

    def _atomic_write(self, data: dict) -> None:
        """Write state atomically via temp file + rename."""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_name(f"{self.state_file.name}.tmp")
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            raise

    def _archive_broken_state(self) -> None:
        if not self.state_file.exists():
            return
        backup = self.state_file.with_name(f"{self.state_file.stem}_backup_broken.json")
        backup.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(self.state_file, backup)
        except Exception as e:
            print(f"[scheduler] failed to archive broken state: {e}")

    def save_state(self) -> None:
        self._atomic_write(self.state)

    def _reset_stale(self) -> None:
        """Recover examples stuck in ``training`` from a previous crash."""
        stale = self.db.reset_stale_training(self.stale_after_minutes)
        if stale:
            print(f"[scheduler] reset {len(stale)} stale training example(s) to pending")

    def get_next_chunk(self) -> Optional[List[Dict[str, Any]]]:
        """Reserve and return the next chunk of pending examples."""
        examples = self.db.get_pending_chunk(self.chunk_size)
        if not examples:
            print("[scheduler] no pending examples available")
            return None
        return examples

    def mark_done(
        self,
        examples: List[Dict[str, Any]],
        global_steps: int,
        history: Optional[Dict[str, Any]] = None,
        model_version: Optional[str] = None,
    ) -> None:
        """Persist that a chunk was trained and update scheduler state."""
        self.db.mark_completed(examples, history=history, model_version=model_version)
        self.state["global_steps"] = global_steps
        self.state["last_training_time"] = datetime.now(timezone.utc).isoformat()
        if history and history.get("checkpoint_dir"):
            self.state["last_checkpoint_dir"] = history["checkpoint_dir"]
            self.state["current_checkpoint"] = Path(history["checkpoint_dir"]).name
        self.save_state()

    def update_global_step(self, global_steps: int) -> None:
        """Update global step without marking examples complete."""
        self.state["global_steps"] = global_steps
        self.save_state()

    def update_checkpoint(self, checkpoint_dir: str) -> None:
        """Remember the latest checkpoint directory."""
        self.state["last_checkpoint_dir"] = checkpoint_dir
        self.state["current_checkpoint"] = Path(checkpoint_dir).name
        self.save_state()

    def reset(self) -> None:
        """Reset scheduler state. Does NOT reset the DB lifecycle."""
        old_state = self.state
        backup = self.state_file.with_name(
            f"{self.state_file.stem}_backup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
        )
        backup.parent.mkdir(parents=True, exist_ok=True)
        try:
            backup.write_text(json.dumps(old_state, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[scheduler] failed to archive state before reset: {e}")

        self.state = self._fresh_state()
        self.save_state()
        print("[scheduler] state reset")
