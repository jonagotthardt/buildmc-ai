import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from buildmc_ai.kb.knowledge_base import KnowledgeBase
from buildmc_ai.utils.retry import with_retry


class TestKnowledgeBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.kb = KnowledgeBase(
            documents_path=str(self.tmp / "docs"),
            vector_db_path=str(self.tmp / "vectors.sqlite"),
        )
        self.kb._embedding_model = MagicMock()

        def _encode(text):
            arr = MagicMock()
            arr.tolist.return_value = [0.0] * 384
            return arr

        self.kb._embedding_model.encode.side_effect = _encode

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _sample_pages(self):
        return [
            {
                "url": "https://minecraft.wiki/wiki/Crafting",
                "title": "Crafting",
                "text": "Crafting is the process of creating items. " + "A " * 100,
                "source": "minecraft_wiki",
            }
        ]

    def test_deduplicates_same_content(self):
        pages = self._sample_pages()
        self.kb.ingest_pages(pages, chunk_size=80, chunk_overlap=10)
        first = self.kb.chunk_count()
        self.kb.ingest_pages(pages, chunk_size=80, chunk_overlap=10)
        self.assertEqual(self.kb.chunk_count(), first)

    def test_saves_jsonl(self):
        self.kb.ingest_pages(self._sample_pages(), chunk_size=80, chunk_overlap=10)
        chunks_file = self.tmp / "docs" / "chunks.json"
        text = chunks_file.read_text(encoding="utf-8").strip()
        self.assertFalse(text.startswith("["), "chunks.json should be JSONL")
        lines = [l for l in text.splitlines() if l.strip()]
        self.assertEqual(len(lines), self.kb.chunk_count())

    def test_loads_from_sqlite(self):
        self.kb.ingest_pages(self._sample_pages(), chunk_size=80, chunk_overlap=10)
        count_before = self.kb.chunk_count()
        self.kb.close()
        kb2 = KnowledgeBase(
            documents_path=str(self.tmp / "docs"),
            vector_db_path=str(self.tmp / "vectors.sqlite"),
        )
        kb2.load()
        self.assertEqual(kb2.chunk_count(), count_before)
        kb2.close()


class TestRetry(unittest.TestCase):
    def test_runs_until_success(self):
        attempts = {"n": 0}

        @with_retry(max_attempts=3, base_delay=0.01)
        def flaky(attempt: int = 1):
            attempts["n"] += 1
            if attempt < 3:
                raise RuntimeError("fail")
            return "ok"

        self.assertEqual(flaky(), "ok")
        self.assertEqual(attempts["n"], 3)


class TestWikiCrawlerQueue(unittest.TestCase):
    def test_deduplicates_queue_and_respects_depth(self):
        from buildmc_ai.crawler.wiki import WikiCrawler
        from unittest.mock import patch

        crawler = WikiCrawler(base_url="https://minecraft.wiki", source_name="test")

        pages_html = {
            "https://minecraft.wiki/wiki/Start": '<html><body><a href="/wiki/A">A</a><a href="/wiki/B">B</a></body></html>',
            "https://minecraft.wiki/wiki/A": '<html><body><a href="/wiki/Start">Start</a><a href="/wiki/C">C</a></body></html>',
            "https://minecraft.wiki/wiki/B": '<html><body><a href="/wiki/A">A</a></body></html>',
        }

        def mock_fetch(url):
            return pages_html.get(url, "<html><body>short</body></html>")

        with patch.object(crawler, "_fetch", side_effect=mock_fetch):
            with patch.object(crawler, "_extract_text", side_effect=lambda html, url: __import__("buildmc_ai.crawler.wiki", fromlist=["WikiPage"]).WikiPage(
                url=url, title=url.split("/")[-1], text="x" * 300, source="test"
            )):
                pages = crawler.crawl(["/wiki/Start"], max_pages=10, max_depth=1)

        visited_urls = {p.url for p in pages}
        self.assertIn("https://minecraft.wiki/wiki/Start", visited_urls)
        self.assertIn("https://minecraft.wiki/wiki/A", visited_urls)
        self.assertIn("https://minecraft.wiki/wiki/B", visited_urls)
        self.assertNotIn("https://minecraft.wiki/wiki/C", visited_urls)


class TestModrinthPagination(unittest.TestCase):
    def test_max_pages_limits_pagination(self):
        from buildmc_ai.crawler.modrinth import ModrinthCrawler
        from unittest.mock import patch

        crawler = ModrinthCrawler()

        call_count = {"n": 0}

        def mock_search(query="", facets=None, limit=20, offset=0):
            call_count["n"] += 1
            return [{"slug": f"mod-{offset}-0"}, {"slug": f"mod-{offset}-1"}]

        def mock_fetch_projects(slugs):
            return [__import__("buildmc_ai.crawler.modrinth", fromlist=["ModrinthProject"]).ModrinthProject(
                project_id=s, slug=s, title=s, description="", categories=[], loaders=[], game_versions=[]
            ) for s in slugs]

        with patch.object(crawler, "search_projects", side_effect=mock_search):
            with patch.object(crawler, "fetch_projects", side_effect=mock_fetch_projects):
                results = crawler.crawl_top_mods(limit=100, max_pages=2)

        self.assertLessEqual(call_count["n"], 2)
        self.assertLessEqual(len(results), 4)


class TestCrawlerCli(unittest.TestCase):
    def test_skips_legacy_sources_when_asked(self):
        from buildmc_ai.crawler.cli import run_crawl
        import buildmc_ai.config

        original_config = buildmc_ai.config._CONFIG
        try:
            buildmc_ai.config._CONFIG = None
            tmp = Path(tempfile.mkdtemp())
            config_path = tmp / "config.yaml"
            config_path.write_text(
                """
app:
  name: BuildMC AI
  data_dir: data
  log_level: INFO
research:
  interval_hours: 6
  sources:
  - name: minecraft_wiki
    enabled: true
    type: wiki
    base_url: https://minecraft.wiki
    start_pages:
    - /wiki/Crafting
    max_pages: 1
knowledge_base:
  chunk_size: 512
  chunk_overlap: 128
  vector_db_path: data/kb/vectors.sqlite
  documents_path: data/kb/documents
training:
  enabled: false
autonomous:
  enabled: false
resources:
  max_cpu_percent: 80
  max_ram_gb: 8.0
  api_process_cores: 0
  crawler_threads: 8
  torch_threads: 12
  process_priority: below_normal
launcher:
  model_output_dir: data/models
  feedback_path: data/feedback.jsonl
""",
                encoding="utf-8",
            )
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                run_crawl(plans=[], include_legacy_sources=False)
                crawl_file = tmp / "data" / "raw" / "crawl.json"
                pages = json.loads(crawl_file.read_text(encoding="utf-8"))
                self.assertEqual(pages, [])
            finally:
                os.chdir(old_cwd)
                shutil.rmtree(tmp, ignore_errors=True)
        finally:
            buildmc_ai.config._CONFIG = original_config


if __name__ == "__main__":
    unittest.main()
