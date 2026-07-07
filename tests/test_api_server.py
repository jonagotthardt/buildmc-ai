import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from buildmc_ai.api.server import _validate_messages, _save_config, _load_config


class TestChatValidation(unittest.TestCase):
    def test_rejects_non_list(self):
        ok, error = _validate_messages({"role": "user", "content": "hi"})
        self.assertFalse(ok)
        self.assertIn("list", error)

    def test_rejects_empty_list(self):
        ok, error = _validate_messages([])
        self.assertFalse(ok)
        self.assertIn("empty", error)

    def test_rejects_missing_role_or_content(self):
        ok, error = _validate_messages([{"role": "user"}])
        self.assertFalse(ok)
        self.assertIn("role", error)

    def test_accepts_valid_messages(self):
        ok, error = _validate_messages([{"role": "user", "content": "hi"}])
        self.assertTrue(ok)
        self.assertEqual(error, "")


class TestConfigSave(unittest.TestCase):
    def test_rejects_unknown_keys(self):
        result = _save_config({"bad_key": 1})
        self.assertFalse(result["ok"])
        self.assertIn("Unknown config keys", result["error"])

    def test_atomic_write_and_invalidation(self):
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
  sources: []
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
                result = _save_config({"training": {"enabled": True}})
                self.assertTrue(result["ok"])
                # New file should exist and temp file should not
                self.assertTrue(config_path.exists())
                self.assertFalse((tmp / "config.yaml.tmp").exists())
                # Cache should be invalidated
                self.assertIsNone(buildmc_ai.config._CONFIG)
                # Load should reflect change
                loaded = _load_config()
                self.assertTrue(loaded["training"]["enabled"])
            finally:
                os.chdir(old_cwd)
                shutil.rmtree(tmp, ignore_errors=True)
        finally:
            buildmc_ai.config._CONFIG = original_config


if __name__ == "__main__":
    unittest.main()
