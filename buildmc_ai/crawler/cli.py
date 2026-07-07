import json
import time
from pathlib import Path
from typing import List, Optional, Dict

from buildmc_ai.config import load_config, get_data_dir
from buildmc_ai.crawler.wiki import WikiCrawler
from buildmc_ai.crawler.modrinth import ModrinthCrawler
from buildmc_ai.research.planner import plan_next_topics, ResearchPlan



def _noop_progress(*args, **kwargs):
    pass



def run_crawl(plans: Optional[List[ResearchPlan]] = None, progress_callback=None, include_legacy_sources: bool = True):
    config = load_config()
    data_dir = get_data_dir()
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    all_pages = []
    progress_callback = progress_callback or _noop_progress
    stats = {
        "catalog_pages": 0,
        "legacy_pages": 0,
        "modrinth_projects": 0,
        "errors": 0,
        "sources": [],
        "start_time": time.time(),
    }

    def _progress(info: dict):
        progress_callback({
            "source": info.get("source"),
            "url": info.get("url"),
            "title": info.get("title"),
        })

    def _track_error(source: str, url: str, error: Exception):
        stats["errors"] += 1
        print(f"[crawler] error in {source} at {url}: {error}")

    # Catalog-based crawl (scheduler/autonomous use this path)
    if plans is None:
        plans = plan_next_topics(count=3)
    for plan in plans:
        topic = f"{plan.category}/{plan.topic}"
        print(f"[crawler] catalog topic: {topic}")
        progress_callback({"topic": topic, "source": "catalog", "url": None, "title": None})
        crawler = WikiCrawler(
            base_url=plan.source_base_url,
            source_name=topic,
            progress_callback=_progress,
            error_callback=_track_error,
        )
        pages = crawler.crawl(plan.start_pages, max_pages=25)
        page_dicts = [p.to_dict() for p in pages]
        all_pages.extend(page_dicts)
        stats["catalog_pages"] += len(page_dicts)
        stats["sources"].append({"name": topic, "type": "catalog", "pages": len(page_dicts)})

    if not include_legacy_sources:
        print(f"[crawler] legacy sources skipped ({len(all_pages)} catalog pages collected)")
    else:
        # Legacy config-based sources (only run manually from CLI)
        for source in config.research.sources:
            if not source.enabled:
                continue

            progress_callback({"topic": source.name, "source": source.type, "url": None, "title": None})
            if source.type == "wiki":
                crawler = WikiCrawler(
                    base_url=source.base_url,
                    source_name=source.name,
                    progress_callback=_progress,
                    error_callback=_track_error,
                )
                pages = crawler.crawl(source.start_pages, max_pages=source.max_pages)
                page_dicts = [p.to_dict() for p in pages]
                all_pages.extend(page_dicts)
                stats["legacy_pages"] += len(page_dicts)
                stats["sources"].append({"name": source.name, "type": "wiki", "pages": len(page_dicts)})
            elif source.type == "api" and source.name == "modrinth":
                crawler = ModrinthCrawler(
                    base_url=source.base_url,
                    error_callback=_track_error,
                )
                projects = crawler.crawl(max_items=source.max_pages)
                project_dicts = [{
                    "url": f"https://modrinth.com/mod/{p.slug}",
                    "title": p.title,
                    "text": p.to_text(),
                    "source": source.name,
                } for p in projects]
                all_pages.extend(project_dicts)
                stats["modrinth_projects"] += len(project_dicts)
                stats["sources"].append({"name": source.name, "type": "modrinth", "projects": len(project_dicts)})
            else:
                print(f"[crawler] unknown source type: {source.type}")

    output_path = raw_dir / "crawl.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_pages, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - stats["start_time"]
    stats["elapsed_seconds"] = round(elapsed, 2)
    stats["total_pages"] = len(all_pages)
    print(f"[crawler] saved {len(all_pages)} pages to {output_path}")
    print(f"[crawler] summary: {stats}")
    return stats


if __name__ == "__main__":
    run_crawl()
