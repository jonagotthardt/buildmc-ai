import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from buildmc_ai.trainer.dataset_generator import _iter_kb_chunks, generate_sft_from_kb
from buildmc_ai.trainer.train import _validate_dataset_format, _sft_examples_generator


class TestIterKbChunks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reads_jsonl(self):
        path = self.tmp / "chunks.json"
        path.write_text(
            json.dumps({"title": "t1", "text": "x" * 200}) + "\n" +
            json.dumps({"title": "t2", "text": "y" * 200}) + "\n",
            encoding="utf-8",
        )
        items = list(_iter_kb_chunks(path))
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["title"], "t1")

    def test_reads_legacy_json_array(self):
        path = self.tmp / "chunks.json"
        path.write_text(
            json.dumps([{"title": "a", "text": "x" * 200}, {"title": "b", "text": "y" * 200}]),
            encoding="utf-8",
        )
        items = list(_iter_kb_chunks(path))
        self.assertEqual(len(items), 2)
        self.assertEqual(items[1]["title"], "b")

    def test_skips_malformed_jsonl_lines(self):
        path = self.tmp / "chunks.json"
        path.write_text(
            json.dumps({"title": "ok", "text": "x" * 200}) + "\n" +
            "this is not json\n" +
            json.dumps({"title": "ok2", "text": "y" * 200}) + "\n",
            encoding="utf-8",
        )
        items = list(_iter_kb_chunks(path))
        self.assertEqual(len(items), 2)


class TestGenerateSftFromKb(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_generates_jsonl_and_respects_max_examples(self):
        kb_path = self.tmp / "chunks.json"
        kb_path.write_text(
            json.dumps({"title": "Minecraft", "text": "a" * 200}) + "\n" +
            json.dumps({"title": "BuildMC", "text": "b" * 200}) + "\n",
            encoding="utf-8",
        )
        out_path = self.tmp / "sft.jsonl"
        generate_sft_from_kb(str(kb_path), str(out_path), max_examples=3)
        self.assertTrue(out_path.exists())
        lines = [line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        first = json.loads(lines[0])
        self.assertIn("messages", first)
        self.assertIn("text", first)

    def test_skips_short_text(self):
        kb_path = self.tmp / "chunks.json"
        kb_path.write_text(
            json.dumps({"title": "Short", "text": "hi"}) + "\n",
            encoding="utf-8",
        )
        out_path = self.tmp / "sft.jsonl"
        generate_sft_from_kb(str(kb_path), str(out_path))
        self.assertTrue(out_path.exists())
        lines = [line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 0)


class TestSftExamplesGenerator(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_yields_valid_examples(self):
        path = self.tmp / "sft.jsonl"
        path.write_text(
            json.dumps({"messages": [{"role": "user", "content": "hi"}], "text": "hello"}) + "\n" +
            "bad line\n" +
            json.dumps({"text": "world"}) + "\n",
            encoding="utf-8",
        )
        items = list(_sft_examples_generator(str(path)))
        self.assertEqual(len(items), 2)
        self.assertIn("text", items[0])
        self.assertEqual(items[1]["text"], "world")


class TestDatasetValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_valid_messages_format(self):
        path = self.tmp / "valid_messages.jsonl"
        path.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n", encoding="utf-8")
        self.assertTrue(_validate_dataset_format(str(path)))

    def test_valid_text_format(self):
        path = self.tmp / "valid_text.jsonl"
        path.write_text(json.dumps({"text": "hello"}) + "\n", encoding="utf-8")
        self.assertTrue(_validate_dataset_format(str(path)))

    def test_invalid_format(self):
        path = self.tmp / "invalid.jsonl"
        path.write_text(json.dumps({"foo": "bar"}) + "\n", encoding="utf-8")
        self.assertFalse(_validate_dataset_format(str(path)))

    def test_empty_file(self):
        path = self.tmp / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        self.assertFalse(_validate_dataset_format(str(path)))

    def test_skips_blank_lines(self):
        path = self.tmp / "blanks.jsonl"
        path.write_text("\n\n" + json.dumps({"text": "x"}) + "\n", encoding="utf-8")
        self.assertTrue(_validate_dataset_format(str(path)))


class TestTrainLoraBackendSelection(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.dataset = self.tmp / "sft.jsonl"
        self.dataset.write_text(json.dumps({"text": "hello"}) + "\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @patch("buildmc_ai.trainer.train._train_with_unsloth")
    @patch("torch.cuda.is_available", return_value=True)
    def test_cuda_path(self, mock_cuda, mock_unsloth):
        mock_unsloth.return_value = "/cuda/adapter"
        from buildmc_ai.trainer.train import train_lora
        result = train_lora(str(self.dataset), "base", str(self.tmp / "out"))
        self.assertEqual(result, "/cuda/adapter")
        mock_unsloth.assert_called_once()

    @patch("buildmc_ai.trainer.train._train_with_cpu")
    @patch("buildmc_ai.trainer.train._train_with_directml")
    @patch("buildmc_ai.trainer.train._is_directml", return_value=True)
    @patch("torch.cuda.is_available", return_value=False)
    def test_directml_falls_back_to_cpu(self, mock_cuda, mock_is_directml, mock_directml, mock_cpu):
        mock_directml.return_value = None
        mock_cpu.return_value = "/cpu/adapter"
        from buildmc_ai.trainer.train import train_lora
        result = train_lora(str(self.dataset), "base", str(self.tmp / "out"))
        self.assertEqual(result, "/cpu/adapter")
        mock_directml.assert_called_once()
        mock_cpu.assert_called_once()


if __name__ == "__main__":
    unittest.main()
