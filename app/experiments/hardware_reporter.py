"""
Hardware Reporter — Aegis Quantum AI (Task 8.3, Step 2).

Collects complete hardware and software environment information and saves:
  results/hardware/hardware_configuration.json
  results/hardware/hardware_configuration.md

No external services or cloud dependencies. Everything runs locally.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _safe_get(fn, default="Unknown"):
    try:
        return fn()
    except Exception:
        return default


def collect_hardware_info(output_dir: str = "results/hardware") -> Dict[str, Any]:
    """
    Collects complete hardware and software environment information.

    Returns
    -------
    dict
        Full hardware configuration dict, also saved to JSON and MD.
    """
    import multiprocessing

    # --- CPU ---
    cpu_info: Dict[str, Any] = {
        "model": _safe_get(lambda: platform.processor() or "Unknown"),
        "physical_cores": _safe_get(lambda: _cpu_physical_cores()),
        "logical_cores":  _safe_get(lambda: multiprocessing.cpu_count()),
        "architecture":   platform.machine(),
    }

    # --- RAM ---
    ram_info: Dict[str, Any] = _safe_get(lambda: _get_ram_info(), {"total_gb": "Unknown", "available_gb": "Unknown"})

    # --- GPU / CUDA ---
    gpu_info = _get_gpu_info()

    # --- Disk ---
    disk_info = _get_disk_info()

    # --- Software versions ---
    python_ver = sys.version
    torch_ver  = _safe_get(lambda: __import__("torch").__version__)
    numpy_ver  = _safe_get(lambda: __import__("numpy").__version__)
    sklearn_ver = _safe_get(lambda: __import__("sklearn").__version__)
    pennylane_ver = _safe_get(lambda: __import__("pennylane").__version__)
    pandas_ver  = _safe_get(lambda: __import__("pandas").__version__)

    hw: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "operating_system": {
            "system":  platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "node":    platform.node(),
        },
        "cpu": cpu_info,
        "ram": ram_info,
        "gpu": gpu_info,
        "disk": disk_info,
        "software": {
            "python":     python_ver,
            "pytorch":    torch_ver,
            "numpy":      numpy_ver,
            "scikit_learn": sklearn_ver,
            "pennylane":  pennylane_ver,
            "pandas":     pandas_ver,
        },
        "compute_device": gpu_info.get("selected_device", "cpu"),
    }

    # --- Save outputs ---
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "hardware_configuration.json"
    md_path   = out / "hardware_configuration.md"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(hw, fh, indent=2)

    md_path.write_text(_to_markdown(hw), encoding="utf-8")

    print(f"[Hardware] Saved -> {json_path}")
    print(f"[Hardware] Saved -> {md_path}")
    return hw


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cpu_physical_cores() -> int:
    try:
        import psutil
        return psutil.cpu_count(logical=False) or 1
    except ImportError:
        import multiprocessing
        return multiprocessing.cpu_count()


def _get_ram_info() -> Dict[str, Any]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {
            "total_gb":     round(vm.total / 1e9, 2),
            "available_gb": round(vm.available / 1e9, 2),
            "used_gb":      round(vm.used / 1e9, 2),
            "percent_used": vm.percent,
        }
    except ImportError:
        pass
    # Fallback: Windows WMIC
    try:
        import subprocess
        out = subprocess.check_output(
            ["wmic", "OS", "get", "TotalVisibleMemorySize,FreePhysicalMemory", "/value"],
            timeout=5,
        ).decode()
        lines = {k.strip(): int(v.strip()) for k, v in
                 (l.split("=") for l in out.strip().splitlines() if "=" in l)}
        total_kb = lines.get("TotalVisibleMemorySize", 0)
        free_kb  = lines.get("FreePhysicalMemory", 0)
        return {
            "total_gb":     round(total_kb / 1e6, 2),
            "available_gb": round(free_kb / 1e6, 2),
        }
    except Exception:
        return {"total_gb": "Unknown", "available_gb": "Unknown"}


def _get_gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "cuda_available": False,
        "cuda_version":   "N/A",
        "gpu_count":      0,
        "gpus":           [],
        "selected_device": "cpu",
    }
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_version"]    = torch.version.cuda or "Unknown"
            info["gpu_count"]       = torch.cuda.device_count()
            info["selected_device"] = "cuda"
            gpus = []
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpus.append({
                    "index":    i,
                    "name":     props.name,
                    "vram_gb":  round(props.total_memory / 1e9, 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
            info["gpus"] = gpus
    except ImportError:
        pass
    return info


def _get_disk_info() -> Dict[str, Any]:
    try:
        usage = shutil.disk_usage(".")
        return {
            "total_gb": round(usage.total / 1e9, 2),
            "used_gb":  round(usage.used  / 1e9, 2),
            "free_gb":  round(usage.free  / 1e9, 2),
        }
    except Exception:
        return {"total_gb": "Unknown", "used_gb": "Unknown", "free_gb": "Unknown"}


def _to_markdown(hw: Dict[str, Any]) -> str:
    gpu = hw["gpu"]
    sw  = hw["software"]
    cpu = hw["cpu"]
    ram = hw["ram"]
    disk = hw["disk"]
    os_  = hw["operating_system"]

    gpu_name   = gpu["gpus"][0]["name"]  if gpu.get("gpus") else "N/A"
    gpu_vram   = gpu["gpus"][0]["vram_gb"] if gpu.get("gpus") else "N/A"
    cuda_ver   = gpu.get("cuda_version", "N/A")

    return f"""# Hardware Configuration Report
Generated: {hw['timestamp']}

## Operating System
| Item | Value |
|---|---|
| System | {os_['system']} |
| Release | {os_['release']} |
| Version | {os_['version']} |

## CPU
| Item | Value |
|---|---|
| Model | {cpu.get('model', 'Unknown')} |
| Physical Cores | {cpu.get('physical_cores', 'Unknown')} |
| Logical Cores | {cpu.get('logical_cores', 'Unknown')} |
| Architecture | {cpu.get('architecture', 'Unknown')} |

## Memory
| Item | Value |
|---|---|
| Total RAM | {ram.get('total_gb', 'Unknown')} GB |
| Available RAM | {ram.get('available_gb', 'Unknown')} GB |

## GPU / CUDA
| Item | Value |
|---|---|
| CUDA Available | {gpu['cuda_available']} |
| CUDA Version | {cuda_ver} |
| GPU Count | {gpu['gpu_count']} |
| GPU Name | {gpu_name} |
| GPU VRAM | {gpu_vram} GB |
| Selected Device | {hw['compute_device']} |

## Disk
| Item | Value |
|---|---|
| Total | {disk.get('total_gb', 'Unknown')} GB |
| Free | {disk.get('free_gb', 'Unknown')} GB |

## Software
| Package | Version |
|---|---|
| Python | {sw.get('python', 'Unknown').split()[0]} |
| PyTorch | {sw.get('pytorch', 'Unknown')} |
| NumPy | {sw.get('numpy', 'Unknown')} |
| scikit-learn | {sw.get('scikit_learn', 'Unknown')} |
| PennyLane | {sw.get('pennylane', 'Unknown')} |
| pandas | {sw.get('pandas', 'Unknown')} |
"""


if __name__ == "__main__":
    collect_hardware_info()
