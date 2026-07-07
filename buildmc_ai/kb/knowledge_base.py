import json
import re
import hashlib
import sqlite3
import struct
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


class KnowledgeChunk:
    def __init__(self, chunk_id: str, title: str, text: str, source: str, url: str, embedding: Optional[List[float]] = None):
        self.chunk_id = chunk_id
        self.title = title
        self.text = text
        self.source = source
        self.url = url
        self.embedding = embedding

    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "title": self.title,
            "text": self.text,
            "source": self.source,
            "url": self.url,
            "embedding": self.embedding,
        }


def _embedding_to_blob(embedding: List[float]) -> bytes:
    arr = np.array(embedding, dtype=np.float32)
    return arr.tobytes()


def _blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


class KnowledgeBase:
    def __init__(self, documents_path: str, vector_db_path: str, embedding_model: str = "all-MiniLM-L6-v2"):
        self.documents_path = Path(documents_path)
        self.documents_path.mkdir(parents=True, exist_ok=True)
        self.vector_db_path = Path(vector_db_path)
        self.vector_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = embedding_model
        self._embedding_model: Optional[SentenceTransformer] = None
        self._db: Optional[sqlite3.Connection] = None
        self._init_db()

    def _init_db(self):
        self._db = sqlite3.connect(str(self.vector_db_path))
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id   TEXT PRIMARY KEY,
                title      TEXT,
                source     TEXT,
                url        TEXT,
                line_number INTEGER,
                text       TEXT,
                embedding  BLOB
            )
        """)
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_url ON chunks(url)")
        self._db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_line ON chunks(line_number)")
        self._db.commit()

    def _load_embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model

    def _chunk_text(self, text: str, chunk_size: int = 512, overlap: int = 128) -> List[str]:
        """Split text into overlapping chunks at paragraph boundaries when possible."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        current = ""
        for para in paragraphs:
            if len(current) + len(para) + 2 <= chunk_size:
                current += ("\n\n" if current else "") + para
            else:
                if current:
                    chunks.append(current)
                if len(para) > chunk_size:
                    sentences = re.split(r"(?<=[.!?]) +", para)
                    current = ""
                    for sentence in sentences:
                        if len(current) + len(sentence) + 1 <= chunk_size:
                            current += (" " if current else "") + sentence
                        else:
                            if current:
                                chunks.append(current)
                            current = sentence
                else:
                    current = para
        if current:
            chunks.append(current)

        if overlap > 0 and len(chunks) > 1:
            overlapped = [chunks[0]]
            for i in range(1, len(chunks)):
                prev = chunks[i - 1]
                cur = chunks[i]
                overlap_text = prev[-overlap:] if len(prev) > overlap else prev
                overlapped.append(overlap_text + " " + cur)
            return overlapped
        return chunks

    def _make_id(self, url: str, chunk_text: str) -> str:
        base = f"{url}:{chunk_text}"
        return hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]

    def _existing_ids(self) -> set:
        rows = self._db.execute("SELECT chunk_id FROM chunks").fetchall()
        return {r[0] for r in rows}

    def _append_text_to_jsonl(self, chunk_dict: Dict) -> int:
        """Append a chunk dict to the JSONL text file and return its line number."""
        output_path = self.documents_path / "chunks.json"
        with open(output_path, "a", encoding="utf-8") as f:
            line = json.dumps(chunk_dict, ensure_ascii=False)
            f.write(line + "\n")
        with open(output_path, "r", encoding="utf-8") as f:
            line_count = sum(1 for _ in f)
        return line_count - 1

    def _read_text_by_line(self, line_number: int) -> Optional[Dict]:
        """Read a specific line from the JSONL text file."""
        output_path = self.documents_path / "chunks.json"
        if not output_path.exists():
            return None
        with open(output_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i == line_number:
                    line = line.strip()
                    if line:
                        return json.loads(line)
                    return None
        return None

    def ingest_pages(self, pages: List[Dict], chunk_size: int = 512, chunk_overlap: int = 128):
        """Ingest raw crawled pages into the knowledge base."""
        model = self._load_embedding_model()
        existing_ids = self._existing_ids()
        new_count = 0
        for page in pages:
            url = page.get("url", "")
            title = page.get("title", "Untitled")
            text = page.get("text", "")
            source = page.get("source", "unknown")
            if not text or len(text) < 50:
                continue

            chunks = self._chunk_text(text, chunk_size, chunk_overlap)
            for chunk_text in chunks:
                chunk_id = self._make_id(url, chunk_text)
                if chunk_id in existing_ids:
                    continue
                existing_ids.add(chunk_id)
                embedding = model.encode(chunk_text).tolist()
                chunk_dict = {
                    "chunk_id": chunk_id,
                    "title": title,
                    "text": chunk_text,
                    "source": source,
                    "url": url,
                    "embedding": embedding,
                }
                line_number = self._append_text_to_jsonl(chunk_dict)
                self._db.execute(
                    "INSERT INTO chunks (chunk_id, title, source, url, line_number, text, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (chunk_id, title, source, url, line_number, chunk_text, _embedding_to_blob(embedding)),
                )
                new_count += 1

        self._db.commit()
        print(f"[kb] ingested {new_count} new chunks from {len(pages)} pages")

    def load(self):
        """Load chunk count from SQLite. Auto-migrate from legacy JSONL/JSON if needed."""
        count = self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if count > 0:
            print(f"[kb] loaded {count} chunks from index")
            self._backfill_text()
            return

        output_path = self.documents_path / "chunks.json"
        if not output_path.exists():
            return
        text = output_path.read_text(encoding="utf-8").strip()
        if not text:
            return

        print("[kb] migrating legacy chunks to SQLite index...")
        if text.startswith("["):
            data = json.loads(text)
            items = data
        else:
            items = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                items.append(json.loads(line))

        model = self._load_embedding_model()
        migrated = 0
        with open(output_path, "w", encoding="utf-8") as fout:
            for i, item in enumerate(items):
                embedding = item.get("embedding")
                if embedding is None:
                    embedding = model.encode(item.get("text", "")).tolist()
                fout.write(json.dumps(item, ensure_ascii=False) + "\n")
                self._db.execute(
                    "INSERT OR IGNORE INTO chunks (chunk_id, title, source, url, line_number, text, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        item["chunk_id"],
                        item.get("title", ""),
                        item.get("source", ""),
                        item.get("url", ""),
                        i,
                        item.get("text", ""),
                        _embedding_to_blob(embedding),
                    ),
                )
                migrated += 1
        self._db.commit()
        print(f"[kb] migrated {migrated} chunks to SQLite index")

    def _backfill_text(self):
        """Fill missing text column from JSONL for existing SQLite rows."""
        output_path = self.documents_path / "chunks.json"
        if not output_path.exists():
            return
        missing = self._db.execute("SELECT COUNT(*) FROM chunks WHERE text IS NULL OR text = ''").fetchone()[0]
        if missing == 0:
            return
        print(f"[kb] backfilling {missing} chunks with text from JSONL")
        line_texts = {}
        with open(output_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    line_texts[i] = item.get("text", "")
                except Exception:
                    pass
        updated = 0
        for line_number, text in line_texts.items():
            cur = self._db.execute("UPDATE chunks SET text = ? WHERE line_number = ? AND (text IS NULL OR text = '')", (text, line_number))
            updated += cur.rowcount
        self._db.commit()
        print(f"[kb] backfilled {updated} chunks")

    def query(self, question: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Return the top_k most relevant chunks for a question."""
        rows = self._db.execute("SELECT chunk_id, title, source, url, line_number, embedding FROM chunks").fetchall()
        if not rows:
            return []

        model = self._load_embedding_model()
        q_embedding = model.encode(question)
        q_norm = q_embedding / np.linalg.norm(q_embedding)

        scores = []
        for row in rows:
            chunk_id, title, source, url, line_number, emb_blob = row
            if emb_blob is None:
                continue
            c_emb = _blob_to_embedding(emb_blob)
            c_norm = c_emb / np.linalg.norm(c_emb)
            similarity = float(np.dot(q_norm, c_norm))
            scores.append((row, similarity))

        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for row, sim in scores[:top_k]:
            chunk_id, title, source, url, line_number, emb_blob = row
            text_data = self._read_text_by_line(line_number)
            text = text_data.get("text", "") if text_data else ""
            results.append((f"{title}\n{text}\nSource: {url}", sim))
        return results

    def ingest_from_raw(self, raw_path: str, chunk_size: int = 512, chunk_overlap: int = 128):
        """Load raw crawl.json and ingest it."""
        path = Path(raw_path)
        if not path.exists():
            print(f"[kb] raw file not found: {path}")
            return
        with open(path, "r", encoding="utf-8") as f:
            pages = json.load(f)
        self.ingest_pages(pages, chunk_size, chunk_overlap)

    def chunk_count(self) -> int:
        """Return the total number of chunks in the index."""
        return self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def close(self):
        if self._db:
            self._db.close()
            self._db = None
