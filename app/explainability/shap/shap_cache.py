"""
SHAP Cache Module for Aegis Quantum AI (Task 7.2).

Defines SHAPCache for caching background datasets, computed SHAP matrices,
statistics, and plot file paths with LRU eviction and persistent disk storage.
"""

from collections import OrderedDict
import gzip
import hashlib
import json
import os
import time
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np

from app.explainability.xai_utils import to_numpy, ensure_dir
from app.core.logging import logger


class SHAPCache:
    """
    High-Performance Memory & Disk Cache for SHAP Explainer Outputs.
    """

    def __init__(
        self,
        max_size: int = 500,
        ttl_seconds: Optional[float] = 7200.0,
        disk_dir: Optional[str] = "results/shap_cache",
        use_compression: bool = True,
    ):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.disk_dir = os.path.abspath(disk_dir) if disk_dir else None
        self.use_compression = use_compression

        self._memory_cache: OrderedDict[str, Tuple[Dict[str, Any], float]] = OrderedDict()
        self.hits = 0
        self.misses = 0

        if self.disk_dir:
            os.makedirs(self.disk_dir, exist_ok=True)

    def hash_key(self, model: Any, instance: Any, bg_hash: str = "", explainer_type: str = "auto", metadata: Optional[Dict[str, Any]] = None) -> str:
        """Computes SHA-256 cache key hash."""
        hasher = hashlib.sha256()
        hasher.update(str(type(model).__name__).encode("utf-8"))
        hasher.update(explainer_type.encode("utf-8"))
        hasher.update(bg_hash.encode("utf-8"))
        if metadata:
            hasher.update(str(metadata.get("experiment_id", "")).encode("utf-8"))
            hasher.update(str(metadata.get("model_version", "")).encode("utf-8"))

        inst_np = to_numpy(instance)
        hasher.update(inst_np.tobytes())
        return hasher.hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieves cached SHAP computation if present and valid."""
        now = time.time()

        if key in self._memory_cache:
            data, timestamp = self._memory_cache[key]
            if self.ttl_seconds is None or (now - timestamp) <= self.ttl_seconds:
                self._memory_cache.move_to_end(key)
                self.hits += 1
                return data
            else:
                del self._memory_cache[key]

        if self.disk_dir:
            file_ext = ".json.gz" if self.use_compression else ".json"
            file_path = os.path.join(self.disk_dir, f"{key}{file_ext}")
            if os.path.exists(file_path):
                try:
                    if self.use_compression:
                        with gzip.open(file_path, "rt", encoding="utf-8") as f:
                            data = json.load(f)
                    else:
                        with open(file_path, "r", encoding="utf-8") as f:
                            data = json.load(f)

                    if "shap_values" in data and isinstance(data["shap_values"], list):
                        data["shap_values"] = np.array(data["shap_values"])

                    self.put(key, data, persist_disk=False)
                    self.hits += 1
                    return data
                except Exception as e:
                    logger.warning(f"[SHAPCache] Failed reading cached disk file {file_path}: {e}")

        self.misses += 1
        return None

    def put(self, key: str, data: Dict[str, Any], persist_disk: bool = True) -> None:
        """Stores SHAP computation dictionary in memory and optional disk cache."""
        now = time.time()

        if len(self._memory_cache) >= self.max_size and key not in self._memory_cache:
            self._memory_cache.popitem(last=False)

        self._memory_cache[key] = (data, now)
        self._memory_cache.move_to_end(key)

        if persist_disk and self.disk_dir:
            file_ext = ".json.gz" if self.use_compression else ".json"
            file_path = os.path.join(self.disk_dir, f"{key}{file_ext}")
            try:
                serializable_data = dict(data)
                if "shap_values" in serializable_data:
                    serializable_data["shap_values"] = to_numpy(serializable_data["shap_values"]).tolist()

                if self.use_compression:
                    with gzip.open(file_path, "wt", encoding="utf-8") as f:
                        json.dump(serializable_data, f)
                else:
                    with open(file_path, "w", encoding="utf-8") as f:
                        json.dump(serializable_data, f)
            except Exception as e:
                logger.warning(f"[SHAPCache] Failed persisting cache to disk {file_path}: {e}")

    def invalidate_key(self, key: str) -> bool:
        """Invalidates specific cache key from memory and disk."""
        removed = False
        if key in self._memory_cache:
            del self._memory_cache[key]
            removed = True

        if self.disk_dir:
            for ext in [".json", ".json.gz"]:
                p = os.path.join(self.disk_dir, f"{key}{ext}")
                if os.path.exists(p):
                    os.remove(p)
                    removed = True
        return removed

    def clear(self) -> None:
        """Clears memory and disk caches."""
        self._memory_cache.clear()
        if self.disk_dir and os.path.exists(self.disk_dir):
            for filename in os.listdir(self.disk_dir):
                file_path = os.path.join(self.disk_dir, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)

    def get_statistics(self) -> Dict[str, Any]:
        """Returns cache efficiency metrics."""
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total_requests": total,
            "hit_ratio": (self.hits / total) if total > 0 else 0.0,
            "memory_size": len(self._memory_cache),
            "max_size": self.max_size,
        }
