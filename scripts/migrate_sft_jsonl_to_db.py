"""One-off migration helper: import an existing sft.jsonl into training.db.

The scheduler performs this automatically on first run if the database does not
exist yet. This script is useful for explicit migrations or repairs.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from buildmc_ai.trainer.training_db import TrainingDatabase


def main():
    parser = argparse.ArgumentParser(description="Migrate sft.jsonl into training.db")
    parser.add_argument("--jsonl", default="data/datasets/sft.jsonl", help="Path to legacy sft.jsonl")
    parser.add_argument("--db", default="data/training.db", help="Target training database path")
    parser.add_argument("--source", default="legacy_sft_jsonl", help="Source label for imported examples")
    parser.add_argument("--priority", type=int, default=50, help="Priority for imported examples")
    args = parser.parse_args()

    db = TrainingDatabase(args.db)
    imported, duplicates = db.import_existing_sft_jsonl(
        args.jsonl,
        source=args.source,
        priority=args.priority,
    )
    print(f"[migrate] imported {imported} examples, skipped {duplicates} duplicates")
    print(f"[migrate] current stats: {db.count_by_status()}")


if __name__ == "__main__":
    main()
