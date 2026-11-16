"""
Plugin Utilities Module for Aegis Quantum AI (Task 7.7).

Defines PluginUtils helper functions for checksum generation, version parsing, and plugin packaging.
"""

import hashlib
import json
import os
import zipfile
from typing import Dict, Any, Tuple


class PluginUtils:
    """
    Static Helper Functions for Plugin Operations.
    """

    @staticmethod
    def compute_file_checksum(file_path: str) -> str:
        """Computes SHA-256 checksum hex string for given file."""
        if not os.path.exists(file_path):
            return ""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def parse_version(version_str: str) -> Tuple[int, int, int]:
        """Parses semver string (e.g. '1.2.3') into tuple of ints."""
        parts = version_str.strip().split(".")
        nums = []
        for p in parts[:3]:
            try:
                nums.append(int(p))
            except ValueError:
                nums.append(0)
        while len(nums) < 3:
            nums.append(0)
        return (nums[0], nums[1], nums[2])

    @staticmethod
    def compare_versions(v1: str, v2: str) -> int:
        """
        Compares two version strings.

        Returns
        -------
        int
            -1 if v1 < v2, 0 if v1 == v2, 1 if v1 > v2.
        """
        t1 = PluginUtils.parse_version(v1)
        t2 = PluginUtils.parse_version(v2)
        if t1 < t2:
            return -1
        elif t1 > t2:
            return 1
        return 0

    @staticmethod
    def pack_plugin_to_zip(source_dir: str, zip_out_path: str) -> str:
        """Packs plugin directory into ZIP archive."""
        os.makedirs(os.path.dirname(zip_out_path) or ".", exist_ok=True)
        with zipfile.ZipFile(zip_out_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for root, _, files in os.walk(source_dir):
                for f in files:
                    full_p = os.path.join(root, f)
                    rel_p = os.path.relpath(full_p, source_dir)
                    zipf.write(full_p, rel_p)
        return zip_out_path
