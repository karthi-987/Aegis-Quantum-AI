"""
Release Utilities for Aegis Quantum AI v1.0.

Provides static helpers for file hashing, directory scanning, archive building,
metadata serialization, and system resource extraction.
"""

import os
import sys
import hashlib
import zipfile
import json
import platform
import psutil
from typing import Dict, Any, List, Optional


class ReleaseUtils:
    """Utility class providing static helper methods for release engineering."""

    @staticmethod
    def compute_sha256(file_path: str) -> str:
        """Computes SHA-256 hash of a file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    @staticmethod
    def compute_md5(file_path: str) -> str:
        """Computes MD5 hash of a file."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                md5.update(chunk)
        return md5.hexdigest()

    @staticmethod
    def compute_directory_checksums(dir_path: str) -> Dict[str, str]:
        """Computes SHA-256 checksums for all files within a directory tree."""
        checksums = {}
        for root, _, files in os.walk(dir_path):
            for file in files:
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, dir_path).replace("\\", "/")
                try:
                    checksums[rel_path] = ReleaseUtils.compute_sha256(full_path)
                except Exception:
                    pass
        return checksums

    @staticmethod
    def get_directory_size(dir_path: str) -> int:
        """Calculates total size in bytes of a directory tree."""
        total_size = 0
        if os.path.exists(dir_path):
            for root, _, files in os.walk(dir_path):
                for file in files:
                    fp = os.path.join(root, file)
                    if not os.path.islink(fp):
                        total_size += os.path.getsize(fp)
        return total_size

    @staticmethod
    def create_zip_archive(source_dir: str, output_zip_path: str) -> str:
        """Packs a directory into a zip archive."""
        os.makedirs(os.path.dirname(os.path.abspath(output_zip_path)), exist_ok=True)
        with zipfile.ZipFile(output_zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for root, _, files in os.walk(source_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    arcname = os.path.relpath(full_path, source_dir)
                    zipf.write(full_path, arcname)
        return output_zip_path

    @staticmethod
    def get_system_environment_info() -> Dict[str, Any]:
        """Extracts operating system and hardware diagnostics."""
        mem = psutil.virtual_memory()
        cpu_count = os.cpu_count() or 1
        return {
            "os_name": os.name,
            "platform": platform.system(),
            "platform_release": platform.release(),
            "platform_version": platform.version(),
            "python_version": sys.version,
            "architecture": platform.architecture()[0],
            "processor": platform.processor(),
            "cpu_cores": cpu_count,
            "ram_total_gb": round(mem.total / (1024 ** 3), 2),
            "ram_available_gb": round(mem.available / (1024 ** 3), 2),
            "ram_used_percent": mem.percent,
        }

    @staticmethod
    def save_json_manifest(data: Dict[str, Any], output_path: str) -> str:
        """Saves dictionary to formatted JSON manifest file."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return output_path
