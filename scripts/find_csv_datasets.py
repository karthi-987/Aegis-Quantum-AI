import os
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def find_datasets():
    csv_files = []
    for root, dirs, files in os.walk(PROJECT_ROOT):
        if ".git" in root or "__pycache__" in root or ".pytest_cache" in root or ".gemini" in root:
            continue
        for f in files:
            if f.endswith(".csv"):
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, PROJECT_ROOT)
                size_bytes = os.path.getsize(full_path)
                csv_files.append((rel_path, size_bytes))
    return csv_files

if __name__ == "__main__":
    files = find_datasets()
    for f, s in files:
        print(f"{f}: {s} bytes")
