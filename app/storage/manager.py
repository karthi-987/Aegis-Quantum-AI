import json
import shutil
from pathlib import Path
from typing import Dict, Any, List, Optional
from app.core.config import get_settings
from app.core.logging import logger
from app.core.exceptions import StorageException, EntityNotFoundException

settings = get_settings()


class StorageManager:
    """
    Manages local dataset workspace storage layout:
    - datasets/raw/
    - datasets/metadata/
    - datasets/processed/
    - datasets/temp/
    """
    def __init__(self, base_dir: Optional[str] = None):
        self.base_path = Path(base_dir or settings.STORAGE_BASE_DIR).resolve()
        self.raw_dir = self.base_path / "raw"
        self.metadata_dir = self.base_path / "metadata"
        self.processed_dir = self.base_path / "processed"
        self.temp_dir = self.base_path / "temp"
        self.reports_dir = self.base_path / "reports"

        self.ensure_directories()

    def ensure_directories(self) -> None:
        """
        Creates all core storage directories if they do not exist.
        """
        try:
            for directory in [
                self.raw_dir,
                self.metadata_dir,
                self.processed_dir,
                self.temp_dir,
                self.reports_dir,
            ]:
                directory.mkdir(parents=True, exist_ok=True)
                # Ensure a placeholder .gitkeep file exists so git tracks empty dirs
                gitkeep = directory / ".gitkeep"
                if not gitkeep.exists():
                    gitkeep.touch()
            logger.info(f"Storage directories initialized at: {self.base_path}")
        except Exception as e:
            logger.error(f"Failed to create storage directories: {str(e)}")
            raise StorageException(f"Failed to initialize storage folders: {str(e)}")

    # ──────────────────────────────────────────────────────────────────────
    # Preprocessing storage helpers
    # ──────────────────────────────────────────────────────────────────────

    def get_processed_dir(self, dataset_id: str) -> Path:
        """
        Returns the per-dataset processed output directory.
        Path: datasets/processed/{dataset_id}/
        """
        return self.processed_dir / dataset_id

    def get_artifacts_dir(self, dataset_id: str) -> Path:
        """
        Returns the preprocessing artifacts directory for a dataset.
        Path: datasets/processed/{dataset_id}/artifacts/
        """
        return self.processed_dir / dataset_id / "artifacts"

    def get_report_path(self, dataset_id: str) -> Path:
        """
        Returns the preprocessing report JSON file path.
        Path: datasets/reports/{dataset_id}_preprocessing_report.json
        """
        return self.reports_dir / f"{dataset_id}_preprocessing_report.json"

    def ensure_preprocessing_dirs(self, dataset_id: str) -> None:
        """
        Creates per-dataset processed and artifacts directories.
        Called at the start of every preprocessing run.
        """
        for directory in [
            self.get_processed_dir(dataset_id),
            self.get_artifacts_dir(dataset_id),
        ]:
            directory.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Preprocessing directories ready for dataset: {dataset_id}"
        )

    def load_preprocessing_report(self, dataset_id: str) -> Dict[str, Any]:
        """
        Loads the preprocessing report JSON for a given dataset.

        Raises
        ------
        EntityNotFoundException
            If no preprocessing report exists for the dataset.
        """
        report_path = self.get_report_path(dataset_id)
        if not report_path.exists():
            raise EntityNotFoundException(
                "Preprocessing Report", dataset_id
            )
        try:
            with open(report_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:
            logger.error(
                f"Error reading preprocessing report for {dataset_id}: {exc}"
            )
            raise StorageException(
                f"Could not read preprocessing report: {exc}"
            )

    def get_raw_file_path(self, dataset_id: str, filename: str) -> Path:
        """
        Constructs and returns raw dataset file path.
        """
        clean_filename = Path(filename).name
        return self.raw_dir / f"{dataset_id}_{clean_filename}"

    def get_metadata_file_path(self, dataset_id: str) -> Path:
        """
        Constructs metadata JSON file path.
        """
        return self.metadata_dir / f"{dataset_id}.json"

    def find_raw_file(self, dataset_id: str) -> Path:
        """
        Finds raw file matching dataset_id prefix.
        """
        matches = list(self.raw_dir.glob(f"{dataset_id}_*"))
        if not matches:
            raise EntityNotFoundException("Dataset File", dataset_id)
        return matches[0]

    def save_metadata(self, dataset_id: str, metadata: Dict[str, Any]) -> Path:
        """
        Saves dataset metadata dictionary to JSON file.
        """
        meta_path = self.get_metadata_file_path(dataset_id)
        try:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, default=str)
            logger.info(f"Saved metadata for dataset {dataset_id}")
            return meta_path
        except Exception as e:
            logger.error(f"Error saving metadata for dataset {dataset_id}: {str(e)}")
            raise StorageException(f"Could not save metadata: {str(e)}")

    def load_metadata(self, dataset_id: str) -> Dict[str, Any]:
        """
        Loads metadata dictionary for given dataset_id.
        """
        meta_path = self.get_metadata_file_path(dataset_id)
        if not meta_path.exists():
            raise EntityNotFoundException("Dataset Metadata", dataset_id)
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error reading metadata for dataset {dataset_id}: {str(e)}")
            raise StorageException(f"Could not read dataset metadata: {str(e)}")

    def list_all_metadata(self) -> List[Dict[str, Any]]:
        """
        Lists metadata for all stored datasets.
        """
        datasets = []
        for meta_file in self.metadata_dir.glob("*.json"):
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    datasets.append(json.load(f))
            except Exception as e:
                logger.warning(f"Error reading metadata file {meta_file.name}: {str(e)}")
        # Sort by upload_date descending
        datasets.sort(key=lambda x: x.get("upload_date", ""), reverse=True)
        return datasets

    def delete_dataset(self, dataset_id: str) -> bool:
        """
        Deletes raw file, metadata file, and any matching processed/temp files.
        """
        deleted_count = 0
        # Delete raw file(s)
        for raw_file in self.raw_dir.glob(f"{dataset_id}_*"):
            try:
                raw_file.unlink()
                deleted_count += 1
            except Exception as e:
                logger.error(f"Failed to delete raw file {raw_file}: {str(e)}")

        # Delete metadata
        meta_path = self.get_metadata_file_path(dataset_id)
        if meta_path.exists():
            try:
                meta_path.unlink()
                deleted_count += 1
            except Exception as e:
                logger.error(f"Failed to delete metadata file {meta_path}: {str(e)}")

        # Delete processed artifacts
        for proc_file in self.processed_dir.glob(f"{dataset_id}_*"):
            try:
                if proc_file.is_dir():
                    shutil.rmtree(proc_file)
                else:
                    proc_file.unlink()
            except Exception as e:
                logger.error(f"Failed to delete processed artifact {proc_file}: {str(e)}")

        # Delete temp files
        for temp_file in self.temp_dir.glob(f"{dataset_id}_*"):
            try:
                temp_file.unlink()
            except Exception as e:
                logger.error(f"Failed to delete temp file {temp_file}: {str(e)}")

        if deleted_count == 0:
            raise EntityNotFoundException("Dataset", dataset_id)

        logger.info(f"Successfully deleted all files associated with dataset {dataset_id}")
        return True


storage_manager = StorageManager()
