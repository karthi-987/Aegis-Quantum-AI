"""
Explanation Cache Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines ExplanationCache supporting in-memory LRU eviction, disk persistence, TTL expiration,
compression, statistics tracking (hits, misses, hit ratio), and input hashing.
"""

from collections import OrderedDict
import datetime
import gzip
import hashlib
import json
import os
import time
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np

from app.explainability.explanation_result import ExplanationResult
from app.core.logging import logger


class ExplanationCache:
    """
    High-Performance In-Memory & Disk Explanation Cache.

    Features LRU eviction, TTL expiration, gzip compression, disk persistence,
    MD5/SHA256 input hashing, and cache performance statistics tracking.
    """

    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: Optional[float] = 3600.0,
        disk_dir: Optional[str] = "results/xai_cache",
        use_compression: bool = True,
    ):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.disk_dir = os.path.abspath(disk_dir) if disk_dir else None
        self.use_compression = use_compression

        self._memory_cache: OrderedDict[str, Tuple[ExplanationResult, float]] = OrderedDict()
        self.hits = 0
        self.misses = 0

        if self.disk_dir:
            os.makedirs(self.disk_dir, exist_ok=True)

    def hash_input(self, model: Any, instance: Any, method_name: str = "default") -> str:
        """
        Computes deterministic cache key hash for model, input instance, and method.

        Parameters
        ----------
        model : Any
        instance : Any
        method_name : str

        Returns
        -------
        str
            Hex digest hash string.
        """
        hasher = hashlib.sha256()
        hasher.update(str(type(model).__name__).encode("utf-8"))
        hasher.update(method_name.encode("utf-8"))

        if hasattr(model, "state_dict"):
            try:
                state_keys = list(model.state_dict().keys())[:10]
                hasher.update(str(state_keys).encode("utf-8"))
            except Exception:
                pass

        if isinstance(instance, (np.ndarray, np.generic)):
            hasher.update(instance.tobytes())
        elif hasattr(instance, "numpy"):
            hasher.update(instance.detach().cpu().numpy().tobytes())
        else:
            hasher.update(str(instance).encode("utf-8"))

        return hasher.hexdigest()

    def get(self, key: str) -> Optional[ExplanationResult]:
        """Retrieves cached ExplanationResult if present and not expired."""
        now = time.time()

        # Check In-Memory Cache
        if key in self._memory_cache:
            result, timestamp = self._memory_cache[key]
            if self.ttl_seconds is None or (now - timestamp) <= self.ttl_seconds:
                self._memory_cache.move_to_end(key)
                self.hits += 1
                return result
            else:
                del self._memory_cache[key]

        # Check Disk Cache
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

                    result = ExplanationResult.from_dict(data)
                    file_mtime = os.path.getmtime(file_path)
                    if self.ttl_seconds is None or (now - file_mtime) <= self.ttl_seconds:
                        self.put(key, result, persist_disk=False)
                        self.hits += 1
                        return result
                    else:
                        os.remove(file_path)
                except Exception as e:
                    logger.warning(f"Failed loading cached file {file_path}: {e}")

        self.misses += 1
        return None

    def put(self, key: str, result: ExplanationResult, ttl: Optional[float] = None, persist_disk: bool = True) -> None:
        """Stores ExplanationResult in cache with LRU eviction and optional disk persistence."""
        now = time.time()

        # LRU Eviction if full
        if len(self._memory_cache) >= self.max_size and key not in self._memory_cache:
            self._memory_cache.popitem(last=False)

        self._memory_cache[key] = (result, now)
        self._memory_cache.move_to_end(key)

        if persist_disk and self.disk_dir:
            file_ext = ".json.gz" if self.use_compression else ".json"
            file_path = os.path.join(self.disk_dir, f"{key}{file_ext}")
            try:
                if self.use_compression:
                    with gzip.open(file_path, "wt", encoding="utf-8") as f:
                        f.write(result.to_json())
                else:
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(result.to_json())
            except Exception as e:
                logger.warning(f"Failed persisting cache to disk {file_path}: {e}")

    def clear(self) -> None:
        """Clears memory and disk caches."""
        self._memory_cache.clear()
        if self.disk_dir and os.path.exists(self.disk_dir):
            for filename in os.listdir(self.disk_dir):
                file_path = os.path.join(self.disk_dir, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)

    def cleanup(self) -> int:
        """Removes expired entries from memory and disk cache. Returns count removed."""
        if self.ttl_seconds is None:
            return 0

        now = time.time()
        removed_count = 0
        expired_keys = [k for k, (res, ts) in self._memory_cache.items() if (now - ts) > self.ttl_seconds]
        for k in expired_keys:
            del self._memory_cache[k]
            removed_count += 1

        if self.disk_dir and os.path.exists(self.disk_dir):
            for filename in os.listdir(self.disk_dir):
                file_path = os.path.join(self.disk_dir, filename)
                if os.path.isfile(file_path):
                    if (now - os.path.getmtime(file_path)) > self.ttl_seconds:
                        os.remove(file_path)
                        removed_count += 1

        return removed_count

    def compress(self) -> None:
        """Compresses all uncompressed disk cache files to .json.gz."""
        if not self.disk_dir or not os.path.exists(self.disk_dir):
            return

        for filename in os.listdir(self.disk_dir):
            if filename.endswith(".json") and not filename.endswith(".gz"):
                raw_path = os.path.join(self.disk_dir, filename)
                gz_path = os.path.join(self.disk_dir, f"{filename}.gz")
                with open(raw_path, "rb") as f_in, gzip.open(gz_path, "wb") as f_out:
                    f_out.writelines(f_in)
                os.remove(raw_path)

    def save_to_disk(self, target_dir: Optional[str] = None) -> str:
        """Saves entire memory cache to specified disk directory."""
        target = target_dir or self.disk_dir or "results/xai_cache"
        os.makedirs(target, exist_ok=True)

        for key, (res, ts) in self._memory_cache.items():
            path = os.path.join(target, f"{key}.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write(res.to_json())

        return target

    def load_from_disk(self, source_dir: Optional[str] = None) -> int:
        """Loads entries from disk into memory cache. Returns count loaded."""
        source = source_dir or self.disk_dir
        if not source or not os.path.exists(source):
            return 0

        count = 0
        for filename in os.listdir(source):
            key = filename.split(".")[0]
            path = os.path.join(source, filename)
            try:
                if filename.endswith(".json.gz"):
                    with gzip.open(path, "rt", encoding="utf-8") as f:
                        res = ExplanationResult.from_json(f.read())
                    self.put(key, res, persist_disk=False)
                    count += 1
                elif filename.endswith(".json"):
                    with open(path, "r", encoding="utf-8") as f:
                        res = ExplanationResult.from_json(f.read())
                    self.put(key, res, persist_disk=False)
                    count += 1
            except Exception as e:
                logger.warning(f"Error loading {path}: {e}")

        return count

    def get_statistics(self) -> Dict[str, Any]:
        """Returns cache efficiency metrics and statistics."""
        total_requests = self.hits + self.misses
        hit_ratio = (self.hits / total_requests) if total_requests > 0 else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total_requests": total_requests,
            "hit_ratio": hit_ratio,
            "memory_size": len(self._memory_cache),
            "max_size": self.max_size,
            "disk_enabled": self.disk_dir is not None,
        }
