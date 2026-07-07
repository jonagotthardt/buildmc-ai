"""Research planner: turns the research catalog into concrete crawl/query plans.

The planner picks topics from the catalog based on priority, refresh interval, and
last-researched timestamp. It produces a list of start pages, keywords, and questions
for the crawler and dataset generator.
"""

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional

from buildmc_ai.research.catalog import get_catalog, ResearchCategory, ResearchTopic


PLANNER_STATE_PATH = Path("data/research_planner_state.json")


@dataclass
class ResearchPlan:
    category: str
    topic: str
    priority: str
    start_pages: List[str]
    source_base_url: str
    keywords: List[str]
    question_templates: List[str]


def _load_state() -> Dict:
    if not PLANNER_STATE_PATH.exists():
        return {}
    with open(PLANNER_STATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_state(state: Dict):
    PLANNER_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PLANNER_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _is_due(topic_key: str, refresh: str, state: Dict) -> bool:
    last_str = state.get(topic_key)
    if not last_str:
        return True
    last = datetime.fromisoformat(last_str)
    now = datetime.utcnow()
    delta = {
        "daily": timedelta(days=1),
        "weekly": timedelta(days=7),
        "monthly": timedelta(days=30),
        "per_release": timedelta(days=14),
    }.get(refresh, timedelta(days=7))
    return now - last >= delta


def _topic_key(category: str, topic: str) -> str:
    return f"{category}::{topic}"


def _default_base_url(topic: ResearchTopic) -> str:
    # Prefer a wiki-like source URL if available
    for url in topic.source_urls:
        if "wiki" in url or "docs" in url:
            return url
    if topic.source_urls:
        return topic.source_urls[0]
    return "https://minecraft.wiki/"


def plan_next_topics(count: int = 3) -> List[ResearchPlan]:
    """Pick the next topics to research autonomously.

    High-priority topics are preferred; refresh interval is respected.
    """
    catalog = get_catalog()
    state = _load_state()
    candidates: List[Dict] = []

    for category in catalog:
        for topic in category.topics:
            key = _topic_key(category.name, topic.name)
            if _is_due(key, category.refresh, state):
                score = {"high": 3, "medium": 2, "low": 1}.get(category.priority, 1)
                # Bonus if never researched
                if key not in state:
                    score += 2
                candidates.append({
                    "score": score,
                    "category": category,
                    "topic": topic,
                })

    if not candidates:
        # Fallback: pick the oldest-researched topic, or any random topic if nothing was ever researched
        oldest: Optional[Dict] = None
        oldest_key: Optional[str] = None
        for category in catalog:
            for topic in category.topics:
                key = _topic_key(category.name, topic.name)
                if oldest_key is None or state.get(key, "") < state.get(oldest_key, ""):
                    oldest = {"category": category, "topic": topic}
                    oldest_key = key
        if oldest is None:
            oldest = {"category": catalog[0], "topic": catalog[0].topics[0]}
        candidates = [{"score": 1, **oldest}]

    # Weighted random selection
    total = sum(c["score"] for c in candidates)
    selected: List[Dict] = []
    for _ in range(min(count, len(candidates))):
        if not candidates:
            break
        r = random.uniform(0, total)
        cumulative = 0
        for c in candidates:
            cumulative += c["score"]
            if cumulative >= r:
                selected.append(c)
                candidates.remove(c)
                total -= c["score"]
                break

    plans = []
    now = datetime.utcnow().isoformat()
    for item in selected:
        category = item["category"]
        topic = item["topic"]
        key = _topic_key(category.name, topic.name)
        state[key] = now
        base_url = _default_base_url(topic)
        plans.append(ResearchPlan(
            category=category.name,
            topic=topic.name,
            priority=category.priority,
            start_pages=list(topic.start_pages),
            source_base_url=base_url,
            keywords=list(topic.keywords),
            question_templates=list(topic.question_templates),
        ))

    _save_state(state)
    return plans


def current_plan_summary() -> List[Dict]:
    """Return a human-readable summary of planned topics."""
    return [
        {
            "category": p.category,
            "topic": p.topic,
            "priority": p.priority,
            "start_pages": p.start_pages,
        }
        for p in plan_next_topics()
    ]


if __name__ == "__main__":
    plans = plan_next_topics(5)
    for p in plans:
        print(f"[planner] {p.category} > {p.topic} ({p.priority})")
        for page in p.start_pages:
            print(f"            - {page}")
