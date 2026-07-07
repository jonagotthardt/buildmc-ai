"""Resource limits to prevent BuildMC AI from taking over the whole system."""
import os
import sys
import threading
import time
from typing import Optional

import psutil


def _apply_windows_priority(priority: str):
    import ctypes

    handle = ctypes.windll.kernel32.GetCurrentProcess()
    priorities = {
        "idle": 0x00000040,
        "below_normal": 0x00004000,
        "normal": 0x00000020,
        "above_normal": 0x00008000,
        "high": 0x00000080,
    }
    value = priorities.get(priority.lower(), 0x00004000)
    ctypes.windll.kernel32.SetPriorityClass(handle, value)


def _apply_cpu_affinity(max_cores: int):
    total = os.cpu_count() or 1
    cores = min(max(1, max_cores), total)
    affinity = list(range(cores))
    try:
        p = psutil.Process()
        p.cpu_affinity(affinity)
    except Exception:
        pass


def apply_limits(
    max_cpu_percent: Optional[int] = None,
    max_ram_gb: Optional[float] = None,
    max_cores: Optional[int] = None,
    priority: Optional[str] = None,
    torch_threads: Optional[int] = None,
    limit_affinity: bool = True,
):
    """Apply soft resource limits to the current Python process.

    If max_cores is 0 or None, no CPU affinity is applied (recommended for the
    API process so the UI stays responsive).  For training, set torch_threads
    to cap the number of compute threads without pinning the whole process.
    """
    try:
        if priority and os.name == "nt":
            _apply_windows_priority(priority)
    except Exception as e:
        print(f"[resource_limits] priority failed: {e}")

    try:
        if limit_affinity and max_cores:
            _apply_cpu_affinity(max_cores)
    except Exception as e:
        print(f"[resource_limits] affinity failed: {e}")

    try:
        if torch_threads:
            import torch
            torch.set_num_threads(torch_threads)
    except Exception as e:
        print(f"[resource_limits] torch threads failed: {e}")

    if max_cpu_percent or max_ram_gb:
        _start_throttling(max_cpu_percent, max_ram_gb)


def _start_throttling(max_cpu_percent: Optional[int], max_ram_gb: Optional[float]):
    def _throttle():
        p = psutil.Process()
        while True:
            try:
                if max_cpu_percent:
                    # Simple throttle: sleep for a fraction of the time window
                    # to keep average CPU usage under the limit.
                    cpu = p.cpu_percent(interval=0.5)
                    if cpu > max_cpu_percent:
                        sleep_ratio = (cpu - max_cpu_percent) / max(max_cpu_percent, 1)
                        time.sleep(0.1 * sleep_ratio)
                if max_ram_gb:
                    ram_gb = p.memory_info().rss / (1024 ** 3)
                    if ram_gb > max_ram_gb:
                        # Force garbage collection and sleep a bit
                        import gc
                        gc.collect()
                        time.sleep(0.2)
            except Exception:
                pass
            time.sleep(0.5)

    t = threading.Thread(target=_throttle, daemon=True)
    t.start()
