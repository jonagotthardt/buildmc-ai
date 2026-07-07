import re
import time
from typing import List, Set, Dict, Optional
from urllib.parse import urljoin, urlparse
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from buildmc_ai.utils.retry import with_retry


class WikiPage:
    def __init__(self, url: str, title: str, text: str, source: str):
        self.url = url
        self.title = title
        self.text = text
        self.source = source

    def to_dict(self) -> Dict:
        return {
            "url": self.url,
            "title": self.title,
            "text": self.text,
            "source": self.source,
        }


class WikiCrawler:
    def __init__(self, base_url: str, source_name: str, delay: float = 0.5, progress_callback=None, error_callback=None):
        self.base_url = base_url.rstrip("/")
        self.source_name = source_name
        self.delay = delay
        self.progress_callback = progress_callback
        self.error_callback = error_callback
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "BuildMC-AI-Research-Bot/0.1 (local research assistant)"
        })

    def _report_error(self, url: str, error: Exception):
        if self.error_callback:
            self.error_callback(self.source_name, url, error)

    @with_retry(max_attempts=3, base_delay=1.0)
    def _fetch(self, url: str, attempt: int = 1) -> Optional[str]:
        try:
            resp = self.session.get(url, timeout=20)
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            print(f"[crawler] failed to fetch {url} (attempt {attempt}): {e}")
            raise

    def _extract_links(self, html: str, current_url: str) -> List[str]:
        soup = BeautifulSoup(html, "lxml")
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            full = urljoin(current_url, href)
            parsed = urlparse(full)
            if parsed.netloc != urlparse(self.base_url).netloc:
                continue
            # Only follow wiki-like paths
            path = parsed.path
            if not path or path.startswith("/Special:") or path.startswith("/File:"):
                continue
            if path not in links:
                links.append(path)
        return links

    def _extract_text(self, html: str, url: str) -> WikiPage:
        soup = BeautifulSoup(html, "lxml")
        title = soup.title.string.strip() if soup.title and soup.title.string else "Untitled"

        # Try to find the main content container
        content = (
            soup.find("main", {"id": "content"})
            or soup.find("div", {"class": "mw-parser-output"})
            or soup.find("article")
            or soup.body
        )

        if content is None:
            text = ""
        else:
            # Remove navigation, edit links, and infoboxes
            for tag in content.find_all(["nav", "aside", "header", "footer"]):
                tag.decompose()
            for tag in content.find_all(class_=re.compile("infobox|toc|navbox|mw-editsection")):
                tag.decompose()

            text = content.get_text(separator="\n", strip=True)
            # Collapse excessive whitespace
            text = re.sub(r"\n{3,}", "\n\n", text)

        return WikiPage(url=url, title=title, text=text, source=self.source_name)

    def crawl(self, start_paths: List[str], max_pages: int = 100, max_depth: int = 3) -> List[WikiPage]:
        visited: Set[str] = set()
        queued: Set[str] = set()
        queue: List[tuple] = [(p, 0) for p in start_paths]
        pages: List[WikiPage] = []

        for p in start_paths:
            queued.add(p)

        while queue and len(visited) < max_pages:
            path, depth = queue.pop(0)
            if path in visited:
                continue
            visited.add(path)

            url = urljoin(self.base_url, path)
            if self.progress_callback:
                self.progress_callback({"source": self.source_name, "url": url, "title": None})

            try:
                html = self._fetch(url)
            except Exception as e:
                self._report_error(url, e)
                print(f"[crawler] skipped {url} after retries: {e}")
                continue

            page = self._extract_text(html, url)
            if page.text and len(page.text) > 200:
                pages.append(page)
                if self.progress_callback:
                    self.progress_callback({"source": self.source_name, "url": url, "title": page.title})
                print(f"[crawler] {self.source_name}: {page.title} ({len(page.text)} chars)")
            else:
                print(f"[crawler] {self.source_name}: skipped {url} (too short)")

            if depth < max_depth:
                for new_path in self._extract_links(html, url):
                    if new_path not in visited and new_path not in queued:
                        queued.add(new_path)
                        queue.append((new_path, depth + 1))

            time.sleep(self.delay)

        print(f"[crawler] {self.source_name}: visited={len(visited)} pages={len(pages)} queue_remaining={len(queue)}")
        return pages
