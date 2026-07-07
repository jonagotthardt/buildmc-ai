import time
from typing import List, Dict, Optional
from urllib.parse import urljoin

import requests

from buildmc_ai.utils.retry import with_retry


class ModrinthProject:
    def __init__(self, project_id: str, slug: str, title: str, description: str,
                 categories: List[str], loaders: List[str], game_versions: List[str]):
        self.project_id = project_id
        self.slug = slug
        self.title = title
        self.description = description
        self.categories = categories
        self.loaders = loaders
        self.game_versions = game_versions

    def to_dict(self) -> Dict:
        return {
            "project_id": self.project_id,
            "slug": self.slug,
            "title": self.title,
            "description": self.description,
            "categories": self.categories,
            "loaders": self.loaders,
            "game_versions": self.game_versions,
        }

    def to_text(self) -> str:
        return (
            f"Mod: {self.title}\n"
            f"Slug: {self.slug}\n"
            f"Description: {self.description}\n"
            f"Categories: {', '.join(self.categories)}\n"
            f"Loaders: {', '.join(self.loaders)}\n"
            f"Game versions: {', '.join(self.game_versions)}\n"
        )


class ModrinthCrawler:
    def __init__(self, base_url: str = "https://api.modrinth.com/v2", delay: float = 0.5, error_callback=None):
        self.base_url = base_url.rstrip("/")
        self.delay = delay
        self.error_callback = error_callback
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "BuildMC-AI-Research-Bot/0.1 (local research assistant)"
        })

    def _report_error(self, url: str, error: Exception):
        if self.error_callback:
            self.error_callback("modrinth", url, error)

    @with_retry(max_attempts=3, base_delay=1.0)
    def _get(self, path: str, params: Optional[Dict] = None, attempt: int = 1) -> Optional[Dict]:
        url = urljoin(self.base_url, path)
        try:
            resp = self.session.get(url, params=params, timeout=20)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            print(f"[modrinth] API error for {url} (attempt {attempt}): {e}")
            raise

    def search_projects(self, query: str = "", facets: Optional[List[str]] = None,
                        limit: int = 20, offset: int = 0) -> List[Dict]:
        params = {"query": query, "limit": limit, "offset": offset}
        if facets:
            # Modrinth expects JSON-encoded facets
            import json
            params["facets"] = json.dumps(facets)

        try:
            data = self._get("/v2/search", params=params)
        except Exception as e:
            self._report_error("/v2/search", e)
            print(f"[modrinth] search failed after retries: {e}")
            return []
        return data.get("hits", [])

    def fetch_projects(self, slugs_or_ids: List[str]) -> List[ModrinthProject]:
        projects = []
        for item in slugs_or_ids:
            try:
                data = self._get(f"/v2/project/{item}")
            except Exception as e:
                self._report_error(f"/v2/project/{item}", e)
                print(f"[modrinth] failed to fetch project {item} after retries: {e}")
                continue
            projects.append(ModrinthProject(
                project_id=data.get("id", ""),
                slug=data.get("slug", ""),
                title=data.get("title", ""),
                description=data.get("description", ""),
                categories=data.get("categories", []),
                loaders=data.get("loaders", []),
                game_versions=data.get("game_versions", []),
            ))
            time.sleep(self.delay)
        return projects

    def crawl_top_mods(self, limit: int = 100, max_pages: int = 10) -> List[ModrinthProject]:
        """Crawl the top downloaded mods from Modrinth with pagination."""
        results = []
        offset = 0
        pages_fetched = 0
        while len(results) < limit and pages_fetched < max_pages:
            page_size = min(100, limit - len(results))
            hits = self.search_projects(
                query="",
                facets=[["project_type:mod"]],
                limit=page_size,
                offset=offset,
            )
            if not hits:
                print(f"[modrinth] no more results at offset={offset}")
                break
            slugs = [h["slug"] for h in hits]
            projects = self.fetch_projects(slugs)
            results.extend(projects)
            offset += page_size
            pages_fetched += 1
            print(f"[modrinth] fetched {len(results)}/{limit} projects (page {pages_fetched}/{max_pages})")
        return results

    def crawl(self, max_items: int = 100) -> List[ModrinthProject]:
        return self.crawl_top_mods(limit=max_items)
