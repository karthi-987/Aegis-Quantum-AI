"""Endpoint and feature verification script."""
import urllib.request
import json

BASE = "http://127.0.0.1:8000/api/v1"


def get_json(url):
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


data = get_json(f"{BASE}/openapi.json")
print("=== SWAGGER DOCS ===")
print("Title   :", data["info"]["title"])
print("Version :", data["info"]["version"])
print()
print("=== ALL ENDPOINTS ===")
for path, methods in data["paths"].items():
    for method in methods:
        summary = methods[method].get("summary", "N/A")
        print(f"  {method.upper():<8} {path:<50} {summary}")

print()
print("=== DATASET ENDPOINTS CHECK ===")
dataset_paths = [p for p in data["paths"] if "dataset" in p]
for p in sorted(dataset_paths):
    print(f"  {p}")
