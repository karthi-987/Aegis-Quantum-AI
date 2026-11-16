"""
Comprehensive End-to-End Test for Task 2.3 — Data Preprocessing Engine.
"""
import csv
import json
import os
from pathlib import Path
import urllib.request

BASE_URL = "http://127.0.0.1:8000/api/v1"


def create_sample_csv(filename: str = "test_preprocessing.csv") -> str:
    headers = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "species",
        "is_rare",
    ]
    rows = [headers]

    # Generate 100 rows with some missing values, duplicates, and categories
    data_rows = [
        [5.1, 3.5, 1.4, 0.2, "setosa", "no"],
        [4.9, 3.0, 1.4, 0.2, "setosa", "no"],
        [4.7, 3.2, 1.3, 0.2, "setosa", "no"],
        [6.3, 3.3, 4.7, 1.6, "versicolor", "yes"],
        [6.5, 2.8, 4.6, 1.5, "versicolor", "yes"],
        [7.2, 3.6, 6.1, 2.5, "virginica", "no"],
        [None, 3.1, 1.5, 0.2, "setosa", "no"],  # Missing value
        [5.1, 3.5, 1.4, 0.2, "setosa", "no"],    # Duplicate row
    ]

    for i in range(15):
        for r in data_rows:
            rows.append(list(r))

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    return filename


def http_post_file(endpoint: str, filepath: str) -> dict:
    boundary = "----TestBoundary12345"
    filename = Path(filepath).name
    with open(filepath, "rb") as f:
        file_bytes = f.read()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: text/csv\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{BASE_URL}{endpoint}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(endpoint: str, payload: dict) -> dict:
    json_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{endpoint}",
        data=json_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get(endpoint: str) -> dict:
    req = urllib.request.Request(f"{BASE_URL}{endpoint}")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_e2e_test():
    print("=" * 70)
    print("  TASK 2.3 END-TO-END VERIFICATION SUITE")
    print("=" * 70)

    # 1. Create sample dataset CSV
    csv_file = create_sample_csv()
    print(f"\n[1/5] Created test dataset: {csv_file}")

    # 2. Upload dataset
    upload_res = http_post_file("/datasets/upload", csv_file)
    assert upload_res["success"], f"Upload failed: {upload_res}"
    dataset_id = upload_res["data"]["dataset_id"]
    print(f"[2/5] Uploaded dataset successfully. ID: {dataset_id}")

    # 3. Preprocess dataset with custom pipeline config
    pipeline_config = {
        "config": {
            "missing_values": {
                "numeric_strategy": "mean",
                "categorical_strategy": "most_frequent",
            },
            "duplicates": {"keep": "first"},
            "encoding": {"method": "label"},
            "scaling": {"method": "standard"},
            "outliers": {"enabled": True, "method": "iqr", "action": "clip", "threshold": 1.5},
            "feature_selection": {"enabled": False},
            "split": {
                "train_ratio": 0.70,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "random_seed": 42,
                "stratify": False,
            },
        }
    }

    prep_res = http_post_json(f"/datasets/{dataset_id}/preprocess", pipeline_config)
    assert prep_res["success"], f"Preprocessing failed: {prep_res}"
    prep_data = prep_res["data"]
    print(f"[3/5] Preprocessing executed successfully:")
    print(f"      Status             : {prep_data['status']}")
    print(f"      Processing Time    : {prep_data['processing_time_ms']} ms")
    print(f"      Rows               : {prep_data['rows_before']} -> {prep_data['rows_after']}")
    print(f"      Cols               : {prep_data['columns_before']} -> {prep_data['columns_after']}")
    print(f"      Splits (Train/Val/Test): {prep_data['train_rows']} / {prep_data['val_rows']} / {prep_data['test_rows']}")
    print(f"      Output CSVs        : {prep_data['output_paths']['processed_dataset']}")

    # 4. Get Preprocessing Report
    report_res = http_get(f"/datasets/{dataset_id}/preprocessing-report")
    assert report_res["success"], f"Report fetch failed: {report_res}"
    report_data = report_res["data"]
    print(f"\n[4/5] Retrieved Preprocessing Report:")
    print(f"      Pipeline Version   : {report_data['pipeline_version']}")
    print(f"      Missing Imputed    : {len(report_data['missing_values_report'].get('columns_imputed', []))} column(s)")
    print(f"      Duplicates Removed : {report_data['duplicates_report'].get('rows_removed', 0)}")

    # 5. Get Processed Metadata
    proc_meta_res = http_get(f"/datasets/{dataset_id}/processed")
    assert proc_meta_res["success"], f"Processed metadata fetch failed: {proc_meta_res}"
    proc_meta = proc_meta_res["data"]
    print(f"\n[5/5] Retrieved Processed Dataset Metadata:")
    print(f"      Encoding Method    : {proc_meta['encoding_method']}")
    print(f"      Scaling Method     : {proc_meta['scaling_method']}")

    # 6. Verify filesystem artifacts
    out_dir = Path("datasets/processed") / dataset_id
    assert (out_dir / "processed_dataset.csv").exists(), "processed_dataset.csv missing"
    assert (out_dir / "training.csv").exists(), "training.csv missing"
    assert (out_dir / "validation.csv").exists(), "validation.csv missing"
    assert (out_dir / "testing.csv").exists(), "testing.csv missing"
    assert (out_dir / "artifacts" / "scaler.pkl").exists(), "scaler.pkl missing"
    assert (out_dir / "artifacts" / "pipeline_config.json").exists(), "pipeline_config.json missing"
    assert (Path("datasets/reports") / f"{dataset_id}_preprocessing_report.json").exists(), "report JSON missing"

    print("\n" + "=" * 70)
    print("  ALL E2E VERIFICATION CHECKS PASSED PERFECTLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_e2e_test()
