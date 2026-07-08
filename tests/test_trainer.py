import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from buildmc_ai.trainer.dataset_generator import _iter_kb_chunks, generate_sft_from_kb
from buildmc_ai.trainer.train import (
    _example_to_text,
    _find_last_valid_checkpoint,
    _resolve_lora_target_modules,
    _run_chunked_training,
    _sft_examples_generator,
    _validate_dataset_format,
)
from buildmc_ai.trainer.dataset_scheduler import DatasetScheduler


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

    def test_invalid_text_type(self):
        path = self.tmp / "invalid_text_type.jsonl"
        path.write_text(json.dumps({"text": 123}) + "\n", encoding="utf-8")
        self.assertFalse(_validate_dataset_format(str(path)))

    def test_invalid_messages_type(self):
        path = self.tmp / "invalid_messages_type.jsonl"
        path.write_text(json.dumps({"messages": [{"role": "user"}]}) + "\n", encoding="utf-8")
        self.assertFalse(_validate_dataset_format(str(path)))

    def test_empty_file(self):
        path = self.tmp / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        self.assertFalse(_validate_dataset_format(str(path)))

    def test_skips_blank_lines(self):
        path = self.tmp / "blanks.jsonl"
        path.write_text("\n\n" + json.dumps({"text": "x"}) + "\n", encoding="utf-8")
        self.assertTrue(_validate_dataset_format(str(path)))


class TestExampleToText(unittest.TestCase):
    def test_uses_text_when_present(self):
        self.assertEqual(_example_to_text({"text": "hello"}), "hello")

    def test_formats_messages_without_template(self):
        text = _example_to_text({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(text, "user: hi")

    def test_formats_messages_with_template(self):
        tokenizer = MagicMock()
        tokenizer.chat_template = "template"
        tokenizer.apply_chat_template.return_value = "templated"
        text = _example_to_text({"messages": [{"role": "user", "content": "hi"}]}, tokenizer)
        self.assertEqual(text, "templated")

    def test_rejects_invalid_example(self):
        with self.assertRaises(ValueError):
            _example_to_text({"messages": [{"role": "user"}]})


class TestDatasetSchedulerState(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.dataset = self.tmp / "sft.jsonl"
        self.state_file = self.tmp / "training_state.json"
        self.dataset.write_text(
            "\n".join(json.dumps({"text": f"example {i}"}) for i in range(5)) + "\n",
            encoding="utf-8",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fresh_state_is_created_and_saved(self):
        scheduler = DatasetScheduler(str(self.dataset), 5, str(self.state_file), block_size=4, chunk_size=2)
        self.assertEqual(scheduler.state["dataset_size"], 5)
        self.assertEqual(scheduler.state["completed"], [])
        scheduler.save_state()
        self.assertTrue(self.state_file.exists())

    def test_normal_state_is_loaded(self):
        scheduler = DatasetScheduler(str(self.dataset), 5, str(self.state_file), block_size=4, chunk_size=2)
        scheduler.mark_done([0, 1], global_steps=7)

        reloaded = DatasetScheduler(str(self.dataset), 5, str(self.state_file), block_size=4, chunk_size=2)
        self.assertEqual(reloaded.state["completed"], [0, 1])
        self.assertEqual(reloaded.state["global_steps"], 7)

    def test_broken_json_is_archived_and_reinitialized(self):
        self.state_file.write_text("{not valid json", encoding="utf-8")
        scheduler = DatasetScheduler(str(self.dataset), 5, str(self.state_file), block_size=4, chunk_size=2)

        self.assertEqual(scheduler.state["completed"], [])
        self.assertFalse(self.state_file.exists())
        self.assertTrue((self.tmp / "training_state_backup_broken.json").exists())

    def test_dataset_hash_change_creates_backup_and_fresh_state(self):
        scheduler = DatasetScheduler(str(self.dataset), 5, str(self.state_file), block_size=4, chunk_size=2)
        scheduler.mark_done([0, 1], global_steps=3)

        self.dataset.write_text(
            "\n".join(json.dumps({"text": f"changed {i}"}) for i in range(6)) + "\n",
            encoding="utf-8",
        )
        reloaded = DatasetScheduler(str(self.dataset), 6, str(self.state_file), block_size=4, chunk_size=2)

        self.assertEqual(reloaded.state["dataset_size"], 6)
        self.assertEqual(reloaded.state["completed"], [])
        backups = list(self.tmp.glob("training_state_backup_*.json"))
        self.assertEqual(len(backups), 1)

    def test_backup_filename_does_not_raise_value_error(self):
        scheduler = DatasetScheduler(str(self.dataset), 5, str(self.state_file), block_size=4, chunk_size=2)
        scheduler.reset()
        backups = list(self.tmp.glob("training_state_backup_*.json"))
        self.assertEqual(len(backups), 1)


class _DummyDataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def __len__(self):
        return len(self.rows)

    def select(self, ids):
        return _DummyDataset([self.rows[i] for i in ids])


class _DummyTrainer:
    def __init__(self, output_dir: Path):
        self.args = SimpleNamespace(output_dir=str(output_dir))
        self.state = SimpleNamespace(global_step=0)
        self.train_dataset = None
        self._train_dataloader = None
        self.resume_calls = []

    def train(self, resume_from_checkpoint=None):
        self.resume_calls.append(resume_from_checkpoint)
        if resume_from_checkpoint:
            state_path = Path(resume_from_checkpoint) / "trainer_state.json"
            self.state.global_step = json.loads(state_path.read_text(encoding="utf-8"))["global_step"]
        self.state.global_step += 1
        checkpoint = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / "trainer_state.json").write_text(
            json.dumps({"global_step": self.state.global_step}),
            encoding="utf-8",
        )

    def save_state(self):
        Path(self.args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(self.args.output_dir) / "trainer_state.json").write_text(
            json.dumps({"global_step": self.state.global_step}),
            encoding="utf-8",
        )

    def save_model(self):
        Path(self.args.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(self.args.output_dir) / "model_saved.txt").write_text("ok", encoding="utf-8")


class TestChunkedTrainingResume(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.dataset_path = self.tmp / "sft.jsonl"
        self.dataset_path.write_text(
            "\n".join(json.dumps({"text": f"example {i}"}) for i in range(4)) + "\n",
            encoding="utf-8",
        )
        self.state_file = self.tmp / "training_state.json"
        self.output_dir = self.tmp / "checkpoints"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_finds_only_real_checkpoint_dirs(self):
        self.output_dir.mkdir()
        (self.output_dir / "trainer_state.json").write_text("{}", encoding="utf-8")
        fake = self.output_dir / "checkpoint-9"
        fake.mkdir()
        self.assertIsNone(_find_last_valid_checkpoint(self.output_dir))

        (fake / "trainer_state.json").write_text(json.dumps({"global_step": 9}), encoding="utf-8")
        self.assertEqual(_find_last_valid_checkpoint(self.output_dir), str(fake))

    def test_resume_uses_real_checkpoint_and_keeps_global_step(self):
        dataset = _DummyDataset([{"text": f"example {i}"} for i in range(4)])
        trainer = _DummyTrainer(self.output_dir)

        _run_chunked_training(
            trainer,
            dataset,
            str(self.dataset_path),
            block_size=4,
            chunk_size=2,
            state_file=str(self.state_file),
            max_steps=1,
        )
        self.assertEqual(trainer.state.global_step, 1)
        self.assertEqual(trainer.resume_calls, [None])

        resumed = _DummyTrainer(self.output_dir)
        _run_chunked_training(
            resumed,
            dataset,
            str(self.dataset_path),
            block_size=4,
            chunk_size=2,
            state_file=str(self.state_file),
            max_steps=2,
        )
        self.assertEqual(resumed.state.global_step, 2)
        self.assertEqual(resumed.resume_calls, [str(self.output_dir / "checkpoint-1")])


class TestLoraTargetResolution(unittest.TestCase):
    def test_detects_llama_style_targets(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(2, 2)
                self.k_proj = torch.nn.Linear(2, 2)
                self.down_proj = torch.nn.Linear(2, 2)
                self.other = torch.nn.Linear(2, 2)

        self.assertEqual(_resolve_lora_target_modules(Model()), ["down_proj", "k_proj", "q_proj"])

    def test_detects_phi_gpt_style_targets(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.c_attn = torch.nn.Linear(2, 2)
                self.c_proj = torch.nn.Linear(2, 2)
                self.fc1 = torch.nn.Linear(2, 2)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Block()

        self.assertEqual(_resolve_lora_target_modules(Model()), ["c_attn", "c_proj", "fc1"])

    def test_explicit_targets_win(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.custom = torch.nn.Linear(2, 2)

        self.assertEqual(_resolve_lora_target_modules(Model(), ["custom"]), ["custom"])

    def test_missing_explicit_targets_raise_clear_error(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.custom = torch.nn.Linear(2, 2)

        with self.assertRaisesRegex(RuntimeError, "LoRA target modules not found"):
            _resolve_lora_target_modules(Model(), ["missing"])

    def test_no_targets_raise_clear_error(self):
        class Model(torch.nn.Module):
            pass

        with self.assertRaisesRegex(RuntimeError, "No supported LoRA target modules"):
            _resolve_lora_target_modules(Model())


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


class TestDirectMLSmoke(unittest.TestCase):
    def test_directml_smoke_is_opt_in_and_skip_safe(self):
        if os.environ.get("BUILDMC_RUN_DIRECTML_SMOKE") != "1":
            self.skipTest("DirectML smoke test is opt-in via BUILDMC_RUN_DIRECTML_SMOKE=1")
        try:
            import torch_directml
        except ImportError:
            self.skipTest("torch_directml is not installed")
        if torch_directml.device_count() <= 0:
            self.skipTest("no DirectML device available")

        # The real smoke run needs a locally cached tiny model to avoid network access.
        # Keep this explicit so normal unit tests stay deterministic.
        model_name = os.environ.get("BUILDMC_DIRECTML_SMOKE_MODEL")
        if not model_name:
            self.skipTest("set BUILDMC_DIRECTML_SMOKE_MODEL to a local/cached model name")

        from buildmc_ai.trainer.train import _train_with_directml

        tmp = Path(tempfile.mkdtemp())
        try:
            dataset = tmp / "sft.jsonl"
            dataset.write_text(
                "\n".join(json.dumps({"text": f"user: hi {i}\nassistant: ok"}) for i in range(10)) + "\n",
                encoding="utf-8",
            )
            result = _train_with_directml(
                dataset_path=str(dataset),
                base_model=model_name,
                output_dir=str(tmp / "out"),
                lora_rank=2,
                lora_alpha=4,
                learning_rate=1e-4,
                max_seq_length=64,
                num_train_epochs=1,
                max_steps=1,
                block_size=10,
                chunk_size=10,
                state_file=str(tmp / "state.json"),
                per_device_batch_size=1,
                gradient_accumulation_steps=1,
            )
            self.assertTrue(result)
            self.assertTrue(Path(result).exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
