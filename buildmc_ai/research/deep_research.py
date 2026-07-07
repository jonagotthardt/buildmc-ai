"""Deep Research agent for BuildMC AI.

Implements a local version of the agentic research loop used by ChatGPT/
Perplexity/Claude: plan queries, search the knowledge base, reflect on gaps,
summarize sources, and synthesize a cited report.
"""

import json
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional

from buildmc_ai.config import load_config
from buildmc_ai.kb.knowledge_base import KnowledgeBase


@dataclass
class ResearchState:
    topic: str
    depth: int = 3
    running: bool = True
    step: str = "planning"
    progress: int = 0
    queries: List[str] = field(default_factory=list)
    sources: List[Dict] = field(default_factory=list)
    report: str = ""
    error: Optional[str] = None
    log: List[str] = field(default_factory=list)

    def _add_log(self, message: str):
        timestamp = datetime.utcnow().strftime("%H:%M:%S")
        self.log.append(f"[{timestamp}] {message}")

    def to_dict(self) -> Dict:
        return {
            "topic": self.topic,
            "depth": self.depth,
            "running": self.running,
            "step": self.step,
            "progress": self.progress,
            "queries": self.queries,
            "sources": self.sources[:20],
            "result": self.report,
            "error": self.error,
            "log": self.log[-20:],
        }


class DeepResearchAgent:
    def __init__(self, state: ResearchState):
        self.state = state
        config = load_config()
        self.state._add_log("Loading knowledge base...")
        try:
            self.kb = KnowledgeBase(
                documents_path=config.knowledge_base.documents_path,
                vector_db_path=config.knowledge_base.vector_db_path,
            )
            self.kb.load()
            self.state._add_log(f"Knowledge base loaded: {self.kb.chunk_count()} chunks")
        except Exception as e:
            self.state.error = str(e)
            self.state._add_log(f"Knowledge base error: {e}")
            self.kb = None

    def run(self):
        if self.kb is None:
            self.state.running = False
            self.state.step = "done"
            self.state.progress = 100
            return
        self.state._add_log(f"Research started (depth: {self.state.depth})")
        try:
            self._plan()
            self._search_cycles()
            self._summarize_and_rerank()
            self._write_report()
        except Exception as e:
            self.state.error = str(e)
            self.state._add_log(f"Error: {e}")
        finally:
            self.state.running = False
            self.state.step = "done"
            self.state.progress = 100

    def _plan(self):
        self.state.step = "planning"
        self.state.progress = 10
        topic = self.state.topic
        self.state.queries = [
            topic,
            f"What is {topic}?",
            f"How does {topic} work?",
            f"Examples of {topic}",
            f"Tutorial {topic}",
        ]
        self.state._add_log(f"Planning research on: {topic}")
        self.state._add_log(f"Created {len(self.state.queries)} initial search queries")
        time.sleep(0.5)

    def _search_cycles(self):
        for i in range(self.state.depth):
            self.state.step = f"search_{i + 1}"
            self.state.progress = 20 + i * 15
            self.state._add_log(f"Search cycle {i + 1}/{self.state.depth}: running {len(self.state.queries)} queries")
            new_sources = []
            for query in self.state.queries:
                for text, score in self.kb.query(query, top_k=3):
                    src = self._parse_source(text, score)
                    if src and not self._already_have(src):
                        new_sources.append(src)
            self.state.sources.extend(new_sources)
            self.state._add_log(f"Found {len(new_sources)} new sources (total: {len(self.state.sources)})")
            if not new_sources:
                self.state._add_log("No new sources found, stopping search early")
                break
            self._reflect(i)
        self.state.step = "synthesizing"
        self.state.progress = 80
        self.state._add_log(f"Synthesizing report from {len(self.state.sources)} sources")

    def _reflect(self, cycle: int):
        # Identify gaps and generate follow-up queries.
        if not self.state.sources:
            return
        seen = " ".join(s.get("text", "") for s in self.state.sources[-10:])
        words = re.findall(r"\b\w+\b", seen.lower())
        common = [w for w in set(words) if len(w) > 5 and words.count(w) > 1]
        self.state.queries = [
            f"{self.state.topic} {common[0]}" if common else f"{self.state.topic} details",
            f"{self.state.topic} advanced",
        ]
        self.state.step = f"reflection_{cycle + 1}"
        self.state.progress += 5
        self.state._add_log(f"Reflection {cycle + 1}: generated {len(self.state.queries)} follow-up queries")
        time.sleep(0.3)

    def _summarize_and_rerank(self):
        # Keep only the most relevant sources and summarize them.
        self.state.sources.sort(key=lambda s: s.get("score", 0), reverse=True)
        self.state.sources = self.state.sources[:20]
        for src in self.state.sources:
            text = src.get("text", "")
            src["summary"] = text[:500] + ("..." if len(text) > 500 else "")
        self.state.progress = 90
        self.state._add_log(f"Summarized top {len(self.state.sources)} sources")

    def _write_report(self):
        lines = [
            f"# Deep Research: {self.state.topic}",
            "",
            "## Executive Summary",
            f"This report answers the question **{self.state.topic}** using the local BuildMC AI knowledge base.",
            "",
            "## Key Findings",
        ]
        for i, src in enumerate(self.state.sources[:10], 1):
            lines.append(f"{i}. {src.get('title', 'Untitled')}: {src.get('summary', src.get('text', ''))}")
        lines.append("")
        lines.append("## Sources")
        for i, src in enumerate(self.state.sources, 1):
            lines.append(f"{i}. {src.get('title', 'Untitled')} — {src.get('source', 'unknown')}")
        lines.append("")
        lines.append("*Generated by BuildMC AI Deep Research.*")
        self.state.report = "\n".join(lines)
        self.state.step = "done"
        self.state.progress = 100
        self.state._add_log(f"Report complete: {len(self.state.sources)} sources cited")

    def _parse_source(self, text: str, score: float) -> Optional[Dict]:
        parts = text.split("\n")
        if not parts:
            return None
        title = parts[0]
        source = parts[-1] if len(parts) > 1 else ""
        body = "\n".join(parts[1:-1]) if len(parts) > 2 else ""
        return {
            "title": title,
            "text": body,
            "source": source,
            "score": score,
        }

    def _already_have(self, src: Dict) -> bool:
        for existing in self.state.sources:
            if existing.get("text") == src.get("text") and existing.get("source") == src.get("source"):
                return True
        return False


_current_state: Optional[ResearchState] = None
_lock = threading.Lock()


def start(topic: str, depth: int = 3) -> ResearchState:
    global _current_state
    with _lock:
        if _current_state and _current_state.running:
            raise RuntimeError("Research already running")
        state = ResearchState(topic=topic, depth=depth)
        _current_state = state
    threading.Thread(target=DeepResearchAgent(state).run, daemon=True).start()
    return state


def get_status() -> Optional[Dict]:
    with _lock:
        if _current_state is None:
            return None
        return _current_state.to_dict()


def reset():
    global _current_state
    with _lock:
        _current_state = None
