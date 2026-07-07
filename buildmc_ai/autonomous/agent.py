"""Autonomous continuous research and training loop for BuildMC AI.

The agent runs forever in the background:
1. Crawl Minecraft-related sources from the research catalog
2. Ingest new pages into the knowledge base
3. Pick topics and run deep research
4. Generate SFT training data from research reports
5. Train a new model when enough data is collected
"""

import json
import random
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from buildmc_ai.config import load_config, get_data_dir
from buildmc_ai.crawler.cli import run_crawl
from buildmc_ai.kb.knowledge_base import KnowledgeBase
from buildmc_ai.api.server import _crawl_state
from buildmc_ai.research.catalog import get_catalog
from buildmc_ai.research.deep_research import DeepResearchAgent, ResearchState
from buildmc_ai.research.planner import plan_next_topics
from buildmc_ai.scheduler.main import _ac_power_connected, _is_gpu_available, _is_system_idle
from buildmc_ai.trainer.dataset_generator import generate_sft_from_kb
from buildmc_ai.trainer.train import train_lora

_kb_instance: Optional[KnowledgeBase] = None
_kb_loaded_path: Optional[str] = None


def _get_kb(config):
    global _kb_instance, _kb_loaded_path
    documents_path = str(config.knowledge_base.documents_path)
    if _kb_instance is None or _kb_loaded_path != documents_path:
        _kb_instance = KnowledgeBase(
            documents_path=documents_path,
            vector_db_path=config.knowledge_base.vector_db_path,
        )
        _kb_instance.load()
        _kb_loaded_path = documents_path
    return _kb_instance


class AutonomousAgent:
    def __init__(self):
        self.running = False
        self.cycle = 0
        self.phase = "idle"
        self.log: List[str] = []
        self.last_crawl = None
        self.last_research = None
        self.last_training = None
        self.pages_crawled = 0
        self.researches_done = 0
        self.chunks_total = 0
        self._thread: Optional[threading.Thread] = None

    def _add_log(self, message: str):
        timestamp = datetime.now().strftime("%H:%M:%S")
        entry = f"[{timestamp}] {message}"
        self.log.append(entry)
        print(f"[autonomous] {message}")
        if len(self.log) > 500:
            self.log = self.log[-500:]

    def _run_cycle(self):
        config = load_config()
        data_dir = get_data_dir()

        train_every = getattr(config.autonomous, "train_every_n_cycles", 5) if hasattr(config, "autonomous") else 5
        is_train_cycle = self.cycle % train_every == 0

        if is_train_cycle:
            self._add_log(f"Cycle {self.cycle}: training batch (every {train_every} cycles)")
            self._run_training_only(config, data_dir)
            return

        self._add_log(f"Cycle {self.cycle}: collecting data ({train_every - (self.cycle % train_every)} cycles until training)")
        self._run_collect_cycle(config, data_dir)

    def _run_training_only(self, config, data_dir):
        # Training phase only
        self.phase = "train"
        if not config.training.enabled:
            self._add_log("Training is disabled in config, skipping")
            return

        sft_path = data_dir / "datasets" / "sft.jsonl"
        count = 0
        if sft_path.exists():
            with open(sft_path, "r", encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())
        if count < config.training.min_new_examples:
            self._add_log(f"Not enough examples yet: {count} (need {config.training.min_new_examples}), continuing collection")
            return

        if not _is_system_idle(config.training.pause_while_processes):
            self._add_log("System not idle (Minecraft or other process running); skipping training")
            return

        if not _ac_power_connected():
            self._add_log("Not on AC power; skipping training")
            return

        if config.training.require_gpu and not _is_gpu_available():
            self._add_log("GPU required but not available; skipping training")
            return

        self._add_log(f"Starting training with {count} examples")
        try:
            model_name = config.training.base_model.replace("/", "_")
            output_dir = data_dir / "models" / f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            train_lora(
                dataset_path=str(sft_path),
                base_model=config.training.base_model,
                output_dir=str(output_dir),
                lora_rank=config.training.lora_rank,
                lora_alpha=config.training.lora_alpha,
                learning_rate=config.training.learning_rate,
                max_seq_length=config.training.max_seq_length,
                num_train_epochs=config.training.num_train_epochs,
                per_device_batch_size=config.training.per_device_batch_size,
                gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            )
            self._add_log(f"Training complete: {output_dir}")
            self.last_training = datetime.now().isoformat()
        except Exception as e:
            self._add_log(f"Training failed: {e}")

    def _run_collect_cycle(self, config, data_dir):
        # 1. Crawl phase
        self.phase = "crawl"
        self._add_log(f"Cycle {self.cycle}: starting crawl")
        try:
            topics_count = getattr(config.autonomous, "topics_per_cycle", 3) if hasattr(config, "autonomous") else 3
            plans = []
            try:
                plans = plan_next_topics(count=topics_count)
            except Exception as e:
                self._add_log(f"plan_next_topics failed: {e}, using fallback")
            if not plans:
                # Fallback: pick random topics from catalog
                try:
                    catalog = get_catalog()
                    if catalog:
                        cat = random.choice(catalog)
                        if cat.topics:
                            topic = random.choice(cat.topics)
                            from buildmc_ai.research.planner import ResearchPlan, _default_base_url
                            plans = [ResearchPlan(
                                category=cat.name,
                                topic=topic.name,
                                priority=cat.priority,
                                start_pages=list(topic.start_pages),
                                source_base_url=_default_base_url(topic),
                                keywords=list(topic.keywords),
                                question_templates=list(topic.question_templates),
                            )]
                except Exception as e:
                    self._add_log(f"Catalog fallback failed: {e}")
            if not plans:
                self._add_log("No crawl plans available, skipping crawl phase")
            else:
                self._add_log(f"Crawling {len(plans)} topic(s): {', '.join(p.topic for p in plans)}")
            _crawl_state["running"] = True
            def _progress(info: dict):
                if info.get("topic"):
                    _crawl_state["current_topic"] = info.get("topic")
                if info.get("source"):
                    _crawl_state["current_source"] = info.get("source")
                if info.get("url"):
                    _crawl_state["current_url"] = info.get("url")
                    self._add_log(f"Crawling: {info.get('source', '?')} -> {info.get('url')}")
                if info.get("title"):
                    _crawl_state["current_title"] = info.get("title")
                    self._add_log(f"  Found: {info.get('title')}")
            if plans:
                run_crawl(plans=plans, progress_callback=_progress, include_legacy_sources=False)
            raw_path = data_dir / "raw" / "crawl.json"
            if raw_path.exists():
                pages = json.loads(raw_path.read_text(encoding="utf-8"))
                self.pages_crawled += len(pages)
                _crawl_state["pages"] = self.pages_crawled
                _crawl_state["running"] = False
                self._add_log(f"Crawled {len(pages)} pages (total: {self.pages_crawled})")
        except Exception as e:
            _crawl_state["running"] = False
            self._add_log(f"Crawl failed: {e}")
            return

        # 2. Ingest into knowledge base
        self.phase = "ingest"
        self._add_log("Ingesting into knowledge base")
        try:
            kb = _get_kb(config)
            self._add_log(f"Knowledge base ready: {kb.chunk_count()} chunks")
            raw_path = data_dir / "raw" / "crawl.json"
            if raw_path.exists():
                try:
                    kb.ingest_from_raw(
                        str(raw_path),
                        chunk_size=config.knowledge_base.chunk_size,
                        chunk_overlap=config.knowledge_base.chunk_overlap,
                    )
                except Exception as ie:
                    self._add_log(f"Ingest from raw failed: {ie}")
        except Exception as ke:
            self._add_log(f"KB load failed: {ke}")
            return

        self.chunks_total = kb.chunk_count()
        self._add_log(f"Knowledge base: {self.chunks_total} chunks")
        if raw_path.exists():
            raw_path.write_text("[]", encoding="utf-8")
            self._add_log("Cleared crawl.json (data ingested)")

        self.last_crawl = datetime.now().isoformat()

        # 3. Research phase
        self.phase = "research"
        self._add_log("Starting deep research")
        try:
            catalog = get_catalog()
            if catalog and any(c.topics for c in catalog):
                cat = random.choice([c for c in catalog if c.topics])
                topic = random.choice(cat.topics)
                question = topic.question_templates[0] if topic.question_templates else topic.name
                full_topic = f"[{cat.name}] {topic.name}: {question}"
            else:
                full_topic = "Minecraft redstone mechanics"

            state = ResearchState(topic=full_topic, depth=2)
            DeepResearchAgent(state).run()
            if state.report:
                self._save_report(state.report, state.topic)
                self.researches_done += 1
                self._add_log(f"Research complete: {state.topic}")
            if state.error:
                self._add_log(f"Research error: {state.error}")
        except Exception as e:
            self._add_log(f"Research failed: {e}")

        self.last_research = datetime.now().isoformat()

        # 4. Training data generation
        self.phase = "dataset"
        self._add_log("Generating training data")
        try:
            kb_path = Path(config.knowledge_base.documents_path) / "chunks.json"
            sft_path = data_dir / "datasets" / "sft.jsonl"
            sft_path.parent.mkdir(parents=True, exist_ok=True)
            generate_sft_from_kb(str(kb_path), str(sft_path))
            with open(sft_path, "r", encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())
            self._add_log(f"SFT dataset: {count} examples")
        except Exception as e:
            self._add_log(f"Dataset generation failed: {e}")

    def _save_report(self, report: str, topic: str):
        data_dir = get_data_dir()
        reports_dir = data_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        safe_topic = "".join(c if c.isalnum() or c in "-_ " else "_" for c in topic).replace(" ", "_")[:80]
        path = reports_dir / f"{safe_topic}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        path.write_text(report, encoding="utf-8")

    def _loop(self):
        self._add_log("Autonomous agent started")
        while self.running:
            self.cycle += 1
            try:
                self._run_cycle()
            except Exception as e:
                self.phase = "error"
                self._add_log(f"Cycle error: {e}")
            config = load_config()
            interval = getattr(config.autonomous, "interval_minutes", 5) if hasattr(config, "autonomous") else 5
            self._add_log(f"Sleeping for {interval} minutes")
            for _ in range(interval * 60):
                if not self.running:
                    break
                time.sleep(1)
        self._add_log("Autonomous agent stopped")

    def start(self):
        if self.running:
            return {"ok": False, "error": "Already running"}
        config = load_config()
        if hasattr(config, "autonomous") and not config.autonomous.enabled:
            return {"ok": False, "error": "Autonomous agent is disabled in config.yaml"}
        try:
            self.running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            return {"ok": True}
        except Exception as e:
            self.running = False
            self._add_log(f"Failed to start thread: {e}")
            return {"ok": False, "error": str(e)}

    def stop(self):
        if not self.running:
            return {"ok": False, "error": "Not running"}
        self.running = False
        if self._thread:
            self._thread.join(timeout=5)
        return {"ok": True}

    def status(self) -> Dict:
        return {
            "running": self.running,
            "cycle": self.cycle,
            "phase": self.phase,
            "pages_crawled": self.pages_crawled,
            "researches_done": self.researches_done,
            "chunks_total": self.chunks_total,
            "last_crawl": self.last_crawl,
            "last_research": self.last_research,
            "last_training": self.last_training,
            "log": self.log[-50:],
        }


_agent = AutonomousAgent()


def start() -> Dict:
    return _agent.start()


def stop() -> Dict:
    return _agent.stop()


def get_status() -> Dict:
    return _agent.status()
