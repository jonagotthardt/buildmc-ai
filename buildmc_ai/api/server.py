"""Lightweight HTTP API for the BuildMC AI engine.

Uses only the Python standard library (`http.server`) so it can run without heavy
dependencies. Chat inference is delegated to llama-cpp-python when available;
otherwise the server returns a placeholder response.
"""

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from buildmc_ai.config import get_data_dir, load_config, Config
from buildmc_ai.trainer.train import _load_sft_dataset
from buildmc_ai.utils.resource_limits import apply_limits


API_PORT = int(os.environ.get("BUILDMC_AI_PORT", "8787"))

# Global state for training/crawl/research/autonomous
_training_state = {"running": False, "pid": None, "error": None, "logs": [], "epoch": 0, "step": 0, "loss": None, "eta": None}
_crawl_state = {"running": False, "pages": 0, "current_topic": None, "current_url": None, "current_source": None, "current_title": None, "error": None}
_research_state = {"running": False, "step": None, "progress": 0, "result": None, "error": None}
_autonomous_state = {"running": False, "pid": None}

# Locks for global state dictionaries
_training_state_lock = threading.Lock()
_crawl_state_lock = threading.Lock()
_research_state_lock = threading.Lock()
_autonomous_state_lock = threading.Lock()

# Cached KnowledgeBase for search queries
_kb_lock = threading.Lock()
_kb_instance = None
_kb_loaded_path = None

# Cached LLM model for chat inference
_llm_lock = threading.Lock()
_llm_cache: dict = {}  # path -> model object

# Limit chat length to avoid blowing up memory
MAX_CHAT_PROMPT_CHARS = 20000
MAX_CHAT_TOKENS = 512


def _best_model_path() -> Optional[Path]:
    data = get_data_dir()
    gguf = data / "models" / "best_model.gguf"
    if gguf.exists():
        return gguf
    hf_dir = data / "models" / "best_model"
    if hf_dir.exists() and (hf_dir / "config.json").exists():
        return hf_dir
    return None


def _load_config() -> dict:
    try:
        cfg = load_config()
        return cfg.model_dump() if hasattr(cfg, "model_dump") else cfg.__dict__
    except Exception as e:
        return {"error": str(e)}


# Top-level keys that are allowed to be updated via the API.
# This prevents accidental corruption of the config file.
_ALLOWED_CONFIG_KEYS = {
    "app", "research", "knowledge_base", "training", "autonomous", "resources", "launcher"
}


def _save_config(data: dict) -> dict:
    try:
        unknown_keys = set(data.keys()) - _ALLOWED_CONFIG_KEYS
        if unknown_keys:
            return {"ok": False, "error": f"Unknown config keys: {sorted(unknown_keys)}"}

        yaml_path = Path("config.yaml")
        import yaml
        existing = {}
        if yaml_path.exists():
            try:
                with open(yaml_path, "r", encoding="utf-8") as f:
                    existing = yaml.safe_load(f) or {}
            except Exception:
                existing = {}

        merged = {**existing, **data}
        cfg = Config(**merged)
        dumped = cfg.model_dump() if hasattr(cfg, "model_dump") else cfg.__dict__

        # Atomic write: write to temp file, then rename.
        tmp_path = yaml_path.with_suffix(".yaml.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            yaml.dump(dumped, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        tmp_path.replace(yaml_path)

        # Invalidate cached config so next load picks up new values
        import buildmc_ai.config as _cfg_module
        _cfg_module._CONFIG = None
        return {"ok": True}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _status() -> dict:
    model = _best_model_path()
    kb = _kb_stats()
    sft_path = get_data_dir() / "datasets" / "sft.jsonl"
    sft_count = 0
    if sft_path.exists():
        try:
            with open(sft_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        sft_count += 1
        except Exception:
            sft_count = 0
    models = _list_models()
    return {
        "ready": model is not None,
        "model": str(model) if model else None,
        "kb_entries": kb.get("chunks", 0),
        "sft_examples": sft_count,
        "models": len(models.get("models", [])),
        "pages_crawled": _crawl_state.get("pages", 0),
        "timestamp": datetime.now().isoformat(),
    }


def _chat(messages: list) -> dict:
    """Run inference using the best available model.

    Supports GGUF via llama.cpp and HuggingFace models via transformers.
    """
    model_path = _best_model_path()
    if model_path is None:
        return {"reply": "BuildMC AI model is not trained yet. Train a model first."}

    if model_path.is_file() and model_path.suffix == ".gguf":
        try:
            from llama_cpp import Llama
        except ImportError:
            return {"reply": "BuildMC AI engine is ready but llama-cpp-python is not installed."}
        try:
            key = str(model_path)
            with _llm_lock:
                llm = _llm_cache.get(key)
                if llm is None:
                    llm = Llama(
                        model_path=str(model_path),
                        n_ctx=4096,
                        n_threads=int(os.environ.get("BUILDMC_AI_THREADS", "4")),
                        verbose=False,
                    )
                    _llm_cache[key] = llm
            prompt = _format_prompt(messages)
            if len(prompt) > MAX_CHAT_PROMPT_CHARS:
                prompt = prompt[-MAX_CHAT_PROMPT_CHARS:]
            output = llm(prompt, max_tokens=MAX_CHAT_TOKENS, stop=["<|user|>", "<|system|>"])
            return {"reply": output["choices"][0]["text"].strip()}
        except Exception as e:
            return {"reply": f"BuildMC AI inference failed: {e}"}
    else:
        # HuggingFace model directory
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        except ImportError:
            return {"reply": "BuildMC AI model is ready but transformers/torch is not installed."}
        try:
            key = str(model_path)
            with _llm_lock:
                pipe = _llm_cache.get(key)
                if pipe is None:
                    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
                    model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=torch.float32)
                    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
                    _llm_cache[key] = pipe
            prompt = _format_prompt(messages)
            if len(prompt) > MAX_CHAT_PROMPT_CHARS:
                prompt = prompt[-MAX_CHAT_PROMPT_CHARS:]
            output = pipe(prompt, do_sample=True, temperature=0.7, return_full_text=False)
            return {"reply": output[0]["generated_text"].strip()}
        except Exception as e:
            return {"reply": f"BuildMC AI inference failed: {e}"}


def _format_prompt(messages: list) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|{role}|>\n{content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def _validate_messages(messages) -> tuple:
    """Return (ok, error) tuple after validating chat messages format."""
    if not isinstance(messages, list):
        return False, "messages must be a list"
    if not messages:
        return False, "messages must not be empty"
    for msg in messages:
        if not isinstance(msg, dict):
            return False, "each message must be an object"
        if "role" not in msg or "content" not in msg:
            return False, "each message must have 'role' and 'content'"
    return True, ""


class _Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._json(200, {})

    def _query_param(self, key: str) -> Optional[str]:
        from urllib.parse import parse_qs, urlparse
        query = urlparse(self.path).query
        params = parse_qs(query)
        values = params.get(key, [])
        return values[0] if values else None

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/status":
            self._json(200, _status())
        elif path == "/dataset/count":
            sft_path = get_data_dir() / "datasets" / "sft.jsonl"
            count = 0
            if sft_path.exists():
                try:
                    with open(sft_path, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                count += 1
                except Exception:
                    count = 0
            self._json(200, {"sft_examples": count})
        elif path == "/config":
            self._json(200, _load_config())
        elif path == "/system/stats":
            self._json(200, _system_stats())
        elif path == "/logs":
            lines = int(self._query_param("lines") or "20")
            self._json(200, _tail_logs(lines))
        elif path == "/training/status":
            self._json(200, _training_state.copy())
        elif path == "/crawl/status":
            self._json(200, _crawl_state.copy())
        elif path == "/kb/stats":
            self._json(200, _kb_stats())
        elif path == "/kb/search":
            query = self._query_param("query") or ""
            self._json(200, _search_kb(query))
        elif path == "/kb/browse":
            limit = int(self._query_param("limit") or "50")
            offset = int(self._query_param("offset") or "0")
            self._json(200, _browse_kb(limit, offset))
        elif path == "/research/status":
            self._json(200, _get_research_status())
        elif path == "/research/plan":
            self._json(200, _get_research_plan())
        elif path == "/research/catalog":
            self._json(200, _get_research_catalog())
        elif path == "/autonomous/status":
            self._json(200, _get_autonomous_status())
        elif path == "/models":
            self._json(200, _list_models())
        elif path == "/services":
            self._json(200, _services_status())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            data = json.loads(body.decode("utf-8")) if body else {}
        except json.JSONDecodeError:
            self._json(400, {"error": "invalid json"})
            return

        path = self.path
        if path == "/chat":
            messages = data.get("messages", [])
            ok, error = _validate_messages(messages)
            if not ok:
                self._json(400, {"error": error})
                return
            self._json(200, _chat(messages))
        elif path == "/feedback":
            entry = data.get("entry", {})
            from buildmc_ai.trainer.dataset_generator import _append_feedback
            _append_feedback(entry)
            self._json(200, {"ok": True})
        elif path == "/config":
            self._json(200, _save_config(data))
        elif path == "/training/start":
            self._json(200, _start_training(data))
        elif path == "/training/stop":
            self._json(200, _stop_training())
        elif path == "/crawl/start":
            self._json(200, _start_crawl())
        elif path == "/crawl/stop":
            self._json(200, _stop_crawl())
        elif path == "/research/start":
            self._json(200, _start_research(data))
        elif path == "/research/reset":
            self._json(200, _reset_research())
        elif path == "/autonomous/start":
            self._json(200, _start_autonomous())
        elif path == "/autonomous/stop":
            self._json(200, _stop_autonomous())
        elif path == "/models/deploy":
            self._json(200, _deploy_model(data.get("path")))
        elif path.startswith("/services/"):
            self._json(200, _service_action(path))
        else:
            self._json(404, {"error": "not found"})

    def log_message(self, fmt: str, *args):
        print(f"[api] {self.address_string()} - {fmt % args}")


def _get_gpu_vram_from_registry() -> float:
    """Read dedicated GPU memory size from Windows registry.

    Works for AMD and NVIDIA cards where WMI returns bogus values.
    """
    import winreg
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
        i = 0
        while True:
            try:
                subkey_name = winreg.EnumKey(key, i)
                i += 1
                with winreg.OpenKey(key, subkey_name) as subkey:
                    try:
                        mem, _ = winreg.QueryValueEx(subkey, "HardwareInformation.qwMemorySize")
                        if isinstance(mem, int) and mem > 0:
                            return mem / 1024 / 1024 / 1024
                    except FileNotFoundError:
                        continue
            except OSError:
                break
    return 0.0


def _system_stats() -> dict:
    import psutil
    gpu_name = "None"
    vram_total_gb = 0.0
    vram_used_gb = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_total_gb = props.total_memory / 1024 / 1024 / 1024
            vram_used_gb = (props.total_memory - torch.cuda.memory_allocated(0)) / 1024 / 1024 / 1024
    except Exception:
        pass
    try:
        import torch_directml
        if torch_directml.device_count() > 0:
            device = torch_directml.device(0)
            gpu_name = f"DirectML: {device}"
            if os.name == "nt":
                try:
                    vram_total_gb = _get_gpu_vram_from_registry()
                except Exception:
                    pass
    except Exception:
        pass
    mem = psutil.virtual_memory()
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_total_gb": mem.total / 1024 / 1024 / 1024,
        "ram_used_gb": mem.used / 1024 / 1024 / 1024,
        "gpu_name": gpu_name,
        "vram_total_gb": round(vram_total_gb, 2),
        "vram_used_gb": round(vram_used_gb, 2),
    }


def _tail_logs(lines: int) -> list:
    log_path = get_data_dir() / "logs" / "scheduler.log"
    if not log_path.exists():
        return []
    with open(log_path, "r", encoding="utf-8") as f:
        all_lines = f.readlines()
    return [line.rstrip() for line in all_lines[-lines:]]


def _monitor_training(proc: subprocess.Popen):
    """Read training subprocess output line-by-line and store live logs."""
    logs = []
    try:
        for line in iter(proc.stdout.readline, b''):
            text = line.decode("utf-8", errors="ignore").rstrip()
            if text:
                logs.append(text)
                with _training_state_lock:
                    _training_state["logs"] = logs[-200:]
                    print(f"[training] {text}")
        proc.wait()
        stderr = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        if proc.returncode != 0:
            error_line = stderr.splitlines()[-1] if stderr.splitlines() else "training exited with error"
            logs.append(f"[ERROR] {error_line}")
            with _training_state_lock:
                _training_state["error"] = error_line
                _training_state["logs"] = logs[-200:]
    except Exception as e:
        logs.append(f"[ERROR] monitor: {e}")
        with _training_state_lock:
            _training_state["error"] = str(e)
            _training_state["logs"] = logs[-200:]
    finally:
        with _training_state_lock:
            _training_state["running"] = False
            _training_state["pid"] = None


def _start_training(data: dict) -> dict:
    with _training_state_lock:
        if _training_state["running"]:
            return {"ok": False, "error": "Training already running"}
        _training_state["running"] = True
        _training_state["error"] = None
        _training_state["logs"] = []
    try:
        project_dir = Path.cwd()
        if os.name == "nt":
            script = project_dir / "train_windows.bat"
            if not script.exists():
                with _training_state_lock:
                    _training_state["running"] = False
                return {"ok": False, "error": f"train_windows.bat not found at {script}"}
            proc = subprocess.Popen(
                [str(script)],
                cwd=str(project_dir),
                creationflags=subprocess.CREATE_NO_WINDOW,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        else:
            script = project_dir / "train_linux.sh"
            if not script.exists():
                with _training_state_lock:
                    _training_state["running"] = False
                return {"ok": False, "error": f"train_linux.sh not found at {script}"}
            proc = subprocess.Popen(["bash", str(script)], cwd=str(project_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with _training_state_lock:
            _training_state["pid"] = proc.pid
        threading.Thread(target=_monitor_training, args=(proc,), daemon=True).start()
        return {"ok": True, "pid": proc.pid}
    except Exception as e:
        with _training_state_lock:
            _training_state["running"] = False
        return {"ok": False, "error": str(e)}


def _stop_training() -> dict:
    with _training_state_lock:
        pid = _training_state.get("pid")
    if pid:
        try:
            if os.name == "nt":
                subprocess.Popen(["taskkill", "/T", "/F", "/PID", str(pid)], creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.kill(pid, 9)
        except ProcessLookupError:
            pass
        except Exception as e:
            return {"ok": False, "error": str(e)}
    with _training_state_lock:
        _training_state["running"] = False
        _training_state["pid"] = None
    return {"ok": True}


_crawl_thread: Optional[threading.Thread] = None


def _start_crawl() -> dict:
    with _crawl_state_lock:
        if _crawl_state["running"]:
            return {"ok": False, "error": "Crawl already running"}
        _crawl_state["running"] = True
        _crawl_state["error"] = None
        _crawl_state["current_topic"] = None
        _crawl_state["current_url"] = None
        _crawl_state["current_source"] = None
        _crawl_state["current_title"] = None

    def _progress(info: dict):
        with _crawl_state_lock:
            if info.get("topic"):
                _crawl_state["current_topic"] = info.get("topic")
            if info.get("source"):
                _crawl_state["current_source"] = info.get("source")
            if info.get("url"):
                _crawl_state["current_url"] = info.get("url")
            if info.get("title"):
                _crawl_state["current_title"] = info.get("title")

    def _run():
        try:
            from buildmc_ai.crawler.cli import run_crawl
            run_crawl(progress_callback=_progress, include_legacy_sources=False)
            with _crawl_state_lock:
                _crawl_state["pages"] = _count_crawl_pages()
        except Exception as e:
            with _crawl_state_lock:
                _crawl_state["error"] = str(e)
            print(f"[crawler] error: {e}")
        finally:
            with _crawl_state_lock:
                _crawl_state["running"] = False

    global _crawl_thread
    _crawl_thread = threading.Thread(target=_run, daemon=True)
    _crawl_thread.start()
    return {"ok": True, "note": "Crawl started"}


def _stop_crawl() -> dict:
    with _crawl_state_lock:
        _crawl_state["running"] = False
    return {"ok": True}


def _count_crawl_pages() -> int:
    raw_path = get_data_dir() / "raw" / "crawl.json"
    if not raw_path.exists():
        return 0
    try:
        with open(raw_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return len(data)
    except Exception:
        return 0


def _kb_stats() -> dict:
    kb_path = get_data_dir() / "kb" / "documents"
    chunks = 0
    if kb_path.exists():
        chunks_file = kb_path / "chunks.json"
        if chunks_file.exists():
            try:
                with open(chunks_file, "r", encoding="utf-8") as f:
                    text = f.read().strip()
                if not text:
                    chunks = 0
                elif text.startswith("["):
                    # Legacy JSON array format
                    chunks = len(json.loads(text))
                else:
                    # JSONL format
                    chunks = sum(1 for line in text.splitlines() if line.strip())
            except Exception:
                pass
    return {"chunks": chunks}


def _get_kb():
    global _kb_instance, _kb_loaded_path
    from buildmc_ai.kb.knowledge_base import KnowledgeBase
    config = load_config()
    path = config.knowledge_base.documents_path
    if _kb_instance is None or _kb_loaded_path != path:
        _kb_instance = KnowledgeBase(
            documents_path=path,
            vector_db_path=config.knowledge_base.vector_db_path,
        )
        _kb_instance.load()
        _kb_loaded_path = path
    return _kb_instance


def _search_kb(query: str) -> dict:
    try:
        with _kb_lock:
            kb = _get_kb()
            results = []
            for text, score in kb.query(query, top_k=10):
                parts = text.split("\n")
                title = parts[0] if parts else ""
                source = parts[-1] if len(parts) > 1 else ""
                body = "\n".join(parts[1:-1]) if len(parts) > 2 else ""
                results.append({"title": title, "text": body, "source": source, "score": score})
            return {"results": results}
    except Exception as e:
        return {"results": [], "error": str(e)}


def _browse_kb(limit: int = 50, offset: int = 0) -> dict:
    try:
        with _kb_lock:
            kb = _get_kb()
            total = kb.chunk_count()
            rows = kb._db.execute(
                "SELECT chunk_id, title, source, url, text FROM chunks ORDER BY rowid LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            results = []
            for row in rows:
                chunk_id, title, source, url, text = row
                if not text:
                    # Fallback: try to read from JSONL if text column is empty (legacy)
                    text_data = kb._read_text_by_line(offset + len(results))
                    text = text_data.get("text", "")[:500] if text_data else ""
                else:
                    text = text[:500]
                results.append({
                    "chunk_id": chunk_id,
                    "title": title,
                    "text": text,
                    "source": source,
                    "url": url,
                })
            return {"results": results, "total": total, "offset": offset, "limit": limit}
    except Exception as e:
        return {"results": [], "total": 0, "error": str(e)}


def _start_research(data: dict) -> dict:
    from buildmc_ai.research.deep_research import start as start_research
    from buildmc_ai.research.planner import plan_next_topics
    topic = data.get("topic", "")
    depth = data.get("depth", 3)
    if not topic or topic.strip().lower() in {"auto", "autonomous", "catalog"}:
        plans = plan_next_topics(count=1)
        if not plans:
            return {"ok": False, "error": "No catalog topics due for research"}
        plan = plans[0]
        topic = f"[{plan.category}] {plan.topic}: {plan.question_templates[0] if plan.question_templates else ''}"
    try:
        start_research(topic, depth)
        return {"ok": True, "note": "Deep research started", "topic": topic}
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}


def _get_research_status() -> dict:
    from buildmc_ai.research.deep_research import get_status
    status = get_status()
    if status is None:
        return {
            "running": False,
            "step": None,
            "progress": 0,
            "topic": None,
            "depth": 3,
            "queries": [],
            "sources": [],
            "result": None,
            "log": [],
            "error": None,
        }
    return status


def _reset_research() -> dict:
    from buildmc_ai.research.deep_research import reset
    reset()
    return {"ok": True}


def _get_research_plan() -> dict:
    from buildmc_ai.research.planner import current_plan_summary
    return {"plan": current_plan_summary()}


def _start_autonomous() -> dict:
    from buildmc_ai.autonomous import start as start_autonomous
    return start_autonomous()


def _stop_autonomous() -> dict:
    from buildmc_ai.autonomous import stop as stop_autonomous
    return stop_autonomous()


def _start_training(_data: dict) -> dict:
    with _training_state_lock:
        if _training_state["running"]:
            return {"ok": False, "error": "Training already running"}
        _training_state["running"] = True
        _training_state["error"] = None
        _training_state["logs"] = []

    try:
        cfg = load_config()
        project_dir = Path(cfg.app.data_dir).parent if Path(cfg.app.data_dir).is_relative_to(Path.cwd()) else Path.cwd()
        script = project_dir / "train_directml.py"
        if not script.exists():
            project_dir = Path.cwd()
            script = project_dir / "train_directml.py"
        if not script.exists():
            with _training_state_lock:
                _training_state["running"] = False
                _training_state["error"] = "train_directml.py not found"
            return {"ok": False, "error": "train_directml.py not found"}

        python = sys.executable
        proc = subprocess.Popen(
            [python, str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(project_dir),
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        _training_state["pid"] = proc.pid

        def _monitor():
            logs = []
            try:
                for line in proc.stdout:
                    line = line.rstrip()
                    if not line:
                        continue
                    logs.append(line)
                    if len(logs) > 500:
                        logs = logs[-500:]
                    # Parse progress from common transformers log patterns
                    epoch = None
                    step = None
                    loss = None
                    eta = None
                    if "step=" in line:
                        try:
                            step_part = line.split("step=")[1].split()[0]
                            step = int(step_part)
                        except Exception:
                            pass
                    if "loss=" in line:
                        try:
                            loss_part = line.split("loss=")[1].split()[0]
                            loss = float(loss_part)
                        except Exception:
                            pass
                    if "epoch=" in line:
                        try:
                            epoch_part = line.split("epoch=")[1].split()[0]
                            epoch = int(epoch_part)
                        except Exception:
                            pass
                    if "eta=" in line or "remaining_time=" in line:
                        try:
                            eta_part = line.split("eta=")[1].split()[0] if "eta=" in line else line.split("remaining_time=")[1].split()[0]
                            eta = eta_part
                        except Exception:
                            pass
                    with _training_state_lock:
                        if epoch is not None:
                            _training_state["epoch"] = epoch
                        if step is not None:
                            _training_state["step"] = step
                        if loss is not None:
                            _training_state["loss"] = loss
                        if eta is not None:
                            _training_state["eta"] = eta
                        _training_state["logs"] = logs
            except Exception as e:
                with _training_state_lock:
                    _training_state["error"] = str(e)
            finally:
                with _training_state_lock:
                    _training_state["running"] = False
                    _training_state["pid"] = None
                    _training_state["logs"] = logs

        threading.Thread(target=_monitor, daemon=True).start()
        return {"ok": True, "pid": proc.pid}
    except Exception as e:
        with _training_state_lock:
            _training_state["running"] = False
            _training_state["error"] = str(e)
        return {"ok": False, "error": str(e)}


def _stop_training() -> dict:
    with _training_state_lock:
        pid = _training_state.get("pid")
        if not _training_state["running"]:
            return {"ok": False, "error": "Training not running"}
    if pid:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
            else:
                import signal
                os.kill(pid, signal.SIGTERM)
        except Exception as e:
            return {"ok": False, "error": str(e)}
    with _training_state_lock:
        _training_state["running"] = False
        _training_state["pid"] = None
    return {"ok": True}


def _get_autonomous_status() -> dict:
    from buildmc_ai.autonomous import get_status
    status = get_status()
    with _crawl_state_lock:
        if _crawl_state.get("running"):
            status["current_topic"] = _crawl_state.get("current_topic")
            status["current_url"] = _crawl_state.get("current_url")
            status["current_title"] = _crawl_state.get("current_title")
            status["current_source"] = _crawl_state.get("current_source")
    return status


def _get_research_catalog() -> dict:
    from buildmc_ai.research.catalog import get_catalog
    from dataclasses import asdict
    return {"catalog": [asdict(c) for c in get_catalog()]}


def _list_models() -> dict:
    models_dir = get_data_dir() / "models"
    models = []
    if models_dir.exists():
        for path in models_dir.rglob("*.gguf"):
            models.append({"name": path.name, "path": str(path), "type": "gguf"})
        for path in models_dir.iterdir():
            if path.is_dir() and (path / "config.json").exists():
                models.append({"name": path.name, "path": str(path), "type": "huggingface"})
    return {"models": models}


def _deploy_model(path: Optional[str]) -> dict:
    if not path:
        return {"ok": False, "error": "No path provided"}
    src = Path(path)
    if not src.exists():
        return {"ok": False, "error": "Model not found"}
    dst = get_data_dir() / "models" / "best_model.gguf"
    dst.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(src, dst)
    return {"ok": True, "model": str(dst)}


def _services_status() -> dict:
    import psutil
    result = {}
    for name in ["buildmc-ai-scheduler", "buildmc-ai-api"]:
        active = False
        module = "buildmc_ai.scheduler.main" if name == "buildmc-ai-scheduler" else "buildmc_ai.api.server"
        if os.name == "nt":
            active = any(
                "python" in p.info.get("name", "").lower()
                and module in " ".join(p.info.get("cmdline", []))
                for p in psutil.process_iter(["name", "cmdline"])
            )
        else:
            import subprocess
            active = subprocess.run(["systemctl", "--user", "is-active", name], capture_output=True).returncode == 0
        result[name] = {"active": active, "enabled": True}
    return result


def _service_action(path: str) -> dict:
    parts = path.strip("/").split("/")
    if len(parts) != 3:
        return {"ok": False, "error": "Invalid path"}
    _, name, action = parts
    if action not in {"start", "stop", "enable", "disable"}:
        return {"ok": False, "error": "Invalid action"}
    if os.name == "nt":
        return {"ok": False, "error": "Windows service control is managed by the desktop app"}
    import subprocess
    ok = subprocess.run(["systemctl", "--user", action, name], capture_output=True).returncode == 0
    return {"ok": ok, "name": name, "action": action}


def main():
    try:
        cfg = load_config()
        res = cfg.resources
        apply_limits(
            max_cpu_percent=res.max_cpu_percent,
            max_ram_gb=res.max_ram_gb,
            max_cores=res.api_process_cores,
            priority=res.process_priority,
            torch_threads=res.torch_threads,
            limit_affinity=False,
        )
        print(f"[api] resource limits applied: cpu={res.max_cpu_percent}%, ram={res.max_ram_gb}GB, torch_threads={res.torch_threads}")
    except Exception as e:
        print(f"[api] could not apply resource limits: {e}")
    print(f"[api] BuildMC AI server starting on port {API_PORT}")
    server = ThreadingHTTPServer(("127.0.0.1", API_PORT), _Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[api] shutting down")
        server.shutdown()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    main()
