"""Generate SFT and DPO training datasets from the knowledge base and user feedback.

SFT examples are written to the persistent SQLite lifecycle database.  The legacy
JSONL export is kept only for the DPO dataset.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Optional

from buildmc_ai.kb.knowledge_base import KnowledgeBase
from buildmc_ai.trainer.training_db import TrainingDatabase


# Simple templates to generate Q&A pairs from knowledge base chunks without an LLM.
# These are deterministic and fast. Quality improves once a local model is available.
# Reduced to 1-2 high-quality templates per chunk to avoid template flooding.
_QUESTION_TEMPLATES = [
    "What is {topic}?",
    "Explain {topic} and how it is used in Minecraft.",
]


def _guess_topic(title: str, text: str) -> str:
    """Try to extract the main topic from a chunk title or first sentence."""
    # Remove source suffixes like " Minecraft Wiki"
    title = re.sub(r"\s*[\|-].*", "", title).strip()
    if title and title.lower() not in ("untitled", "main page"):
        return title
    # Fall back to first noun phrase in first sentence
    first_sentence = text.split(".")[0]
    words = first_sentence.split()
    if len(words) > 3:
        return " ".join(words[:4])
    return "Minecraft"


def _clean_text(text: str) -> str:
    """Remove references like [1] and collapse whitespace."""
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\n\s*\n", "\n\n", text)
    return text.strip()


def _iter_kb_chunks(path: Path):
    """Yield KB chunks one at a time, supporting JSONL and legacy JSON array."""
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()
        if not first_line:
            return

    # Heuristic: JSON array legacy format starts with '['
    if first_line.startswith("["):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            yield item
        return

    # JSONL format
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def generate_sft_from_kb(
    kb_path: str,
    db_path: str,
    max_examples: Optional[int] = None,
    source: str = "minecraft_wiki",
    priority: int = 50,
):
    """Generate supervised fine-tuning examples from knowledge base chunks.

    Creates 1-2 simple Q&A pairs per chunk and stores them in the lifecycle
    database as ``pending``. Duplicates are silently skipped by content hash.
    """
    path = Path(kb_path)
    if not path.exists():
        print(f"[dataset] knowledge base not found: {kb_path}")
        return

    db = TrainingDatabase(db_path)
    inserted = 0
    skipped = 0

    for item in _iter_kb_chunks(path):
        title = item.get("title", "")
        text = _clean_text(item.get("text", ""))
        if not text or len(text) < 100:
            continue

        topic = _guess_topic(title, text)
        # Use the first paragraph or first 600 chars as the answer
        answer = text[:600]
        if len(answer) < len(text):
            # Try to end at a sentence boundary
            last_dot = answer.rfind(".")
            if last_dot > 300:
                answer = answer[:last_dot + 1]

        for template in _QUESTION_TEMPLATES:
            question = template.format(topic=topic)
            messages = [
                {"role": "system", "content": "You are a helpful Minecraft and BuildMC Launcher assistant."},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
            _content_hash, is_new = db.upsert_example(
                messages=messages,
                source=source,
                source_id=item.get("id") or item.get("chunk_id"),
                status=TrainingDatabase.STATUS_PENDING,
                priority=priority,
            )
            if is_new:
                inserted += 1
            else:
                skipped += 1
            if max_examples and inserted >= max_examples:
                break
        if max_examples and inserted >= max_examples:
            break

    print(f"[dataset] inserted {inserted} new SFT examples into {db_path} (skipped {skipped} duplicates)")


def _append_feedback(entry: dict, feedback_path: str = "data/feedback.jsonl"):
    """Append a raw feedback entry to feedback.jsonl.

    The entry should contain at least prompt/chosen/rejected for DPO, or
    user_message/assistant_message/rating for simple feedback.
    """
    path = Path(feedback_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def generate_dpo_from_feedback(feedback_path: str, output_path: str):
    """Generate DPO pairs from user feedback (thumbs up/down and corrections).

    Expects feedback.jsonl with lines like:
    {"prompt": "...", "chosen": "...", "rejected": "..."}
    """
    inp = Path(feedback_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not inp.exists():
        print(f"[dataset] no feedback file found at {feedback_path}; creating empty DPO dataset")
        out.write_text("", encoding="utf-8")
        return

    count = 0
    with open(inp, "r", encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                if "prompt" in item and "chosen" in item and "rejected" in item:
                    fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                    count += 1
            except json.JSONDecodeError:
                continue

    print(f"[dataset] generated {count} DPO examples at {output_path}")


if __name__ == "__main__":
    generate_sft_from_kb("data/kb/documents/chunks.json", "data/training.db")
    generate_dpo_from_feedback("data/feedback.jsonl", "data/datasets/dpo.jsonl")
