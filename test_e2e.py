"""End-to-end test script for Task 2.2 — Dataset Analysis & Statistics Module."""
import json
import urllib.request


BASE = "http://127.0.0.1:8000/api/v1"


def upload_dataset(filepath: str) -> dict:
    boundary = "FormBoundaryAegisTest"
    with open(filepath, "rb") as f:
        file_data = f.read()

    filename = filepath.split("/")[-1].split("\\")[-1]
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: text/csv\r\n\r\n"
    ).encode() + file_data + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{BASE}/datasets/upload",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def get(path: str) -> dict:
    req = urllib.request.Request(f"{BASE}{path}")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def section(title: str):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ── 1. Upload ─────────────────────────────────────────────────
section("1. POST /datasets/upload")
upload_result = upload_dataset("test_upload.csv")
print("success:", upload_result["success"])
data = upload_result["data"]
ds_id = data["dataset_id"]
print("dataset_id :", ds_id)
print("rows       :", data["rows"])
print("columns    :", data["columns"])
print("status     :", data["status"])

# ── 2. Statistics endpoint ─────────────────────────────────────
section("2. GET /datasets/{id}/statistics")
stats_result = get(f"/datasets/{ds_id}/statistics")
print("success:", stats_result["success"])
stats = stats_result["data"]["statistics"]
print("total_rows            :", stats["total_rows"])
print("total_columns         :", stats["total_columns"])
print("analysis_time_ms      :", stats["analysis_time_ms"])
print()
print("Quality Score:")
qs = stats["quality_score"]
print("  score:", qs["score"])
print("  grade:", qs["grade"])
print("  penalties:", qs["penalty_breakdown"])
print()
print("Missing Values:")
mv = stats["missing_values"]
print("  total_missing_values:", mv["total_missing_values"])
print("  missing_percentage  :", mv["missing_percentage"])
print()
print("Duplicates:")
dup = stats["duplicates"]
print("  duplicate_rows      :", dup["duplicate_rows"])
print("  duplicate_percentage:", dup["duplicate_percentage"])
print()
print("Feature Types:")
ft = stats["feature_types"]
print("  numeric_count    :", ft["numeric_count"])
print("  categorical_count:", ft["categorical_count"])
print("  boolean_count    :", ft["boolean_count"])
print("  datetime_count   :", ft["datetime_count"])
print()
print("Memory:")
mem = stats["memory"]
print("  memory_bytes:", mem["memory_bytes"])
print("  memory_kb   :", mem["memory_kb"])
print("  memory_mb   :", mem["memory_mb"])
print()
print("Target Analysis:")
ta = stats["target_analysis"]
print("  found          :", ta["found"])
print("  target_column  :", ta["target_column"])
print("  num_classes    :", ta["num_classes"])
print("  class_names    :", ta["class_names"])
print("  class_percentages:", ta["class_percentages"])
if ta.get("warning"):
    print("  WARNING:", ta["warning"])
print()
print("Column Statistics (first 3):")
for col in stats["column_statistics"][:3]:
    print(f"  {col['column_name']}: type={col['data_type']}, null%={col['null_percentage']}, unique={col['unique_values']}, sample={col['sample_value']}")

# ── 3. Preview endpoint ────────────────────────────────────────
section("3. GET /datasets/{id}/preview")
preview_result = get(f"/datasets/{ds_id}/preview")
print("success:", preview_result["success"])
preview = preview_result["data"]
print("shape            :", preview["shape"])
print("preview_row_count:", preview["preview_row_count"])
print("columns          :", preview["columns"])
print("first row        :", preview["rows"][0])

# ── 4. Metadata endpoint ───────────────────────────────────────
section("4. GET /datasets/{id}")
meta_result = get(f"/datasets/{ds_id}")
print("success:", meta_result["success"])
meta = meta_result["data"]
print("dataset_id   :", meta["dataset_id"])
print("dataset_name :", meta["dataset_name"])
print("status       :", meta["status"])
print("encoding     :", meta["encoding"])
print("rows         :", meta["rows"])
print("columns      :", meta["columns"])
print("target_column:", meta["target_column"])
print("quality_score:", meta["quality_score"]["score"], "/", "100", "->", meta["quality_score"]["grade"])
print()
print("Validation:")
val = meta["validation"]
print("  is_valid              :", val["is_valid"])
print("  total_missing_values  :", val["total_missing_values"])
print("  duplicate_rows_count  :", val["duplicate_rows_count"])
print("  warnings              :", val["warnings"])

# ── 5. List endpoint ───────────────────────────────────────────
section("5. GET /datasets (list)")
list_result = get("/datasets")
print("success:", list_result["success"])
print("message:", list_result["message"])
print("first entry:", list_result["data"][0] if list_result["data"] else "empty")

print()
print("=" * 60)
print("  ALL TESTS PASSED")
print("=" * 60)
