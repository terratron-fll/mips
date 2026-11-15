import hmac
import os
import json
import shutil
import uuid
from datetime import datetime, timezone
from typing import Any, Collection, Dict, List, Optional, Tuple

from core.dataset_config import DatasetRegistry
from core.r2_sync import R2SyncManager


def verify_admin_password(candidate: Optional[str], expected: Optional[str]) -> bool:
    """Constant-time check for coach admin password; fails closed if expected is unset/empty."""
    if not expected or not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


class StorageManager:
    """Manages persistent JSON storage for model evaluation runs, leaderboards, and model artifacts."""

    def __init__(
        self,
        db_path: str = "data/leaderboard_history.json",
        models_dir: str = "data/models",
        r2_sync: Optional[R2SyncManager] = None,
    ) -> None:
        self.db_path = db_path
        self.models_dir = models_dir
        self.r2_sync = r2_sync
        self._ensure_db()

    def _ensure_db(self) -> None:
        parent_dir = os.path.dirname(self.db_path)
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)
        if not os.path.exists(self.db_path):
            with open(self.db_path, "w", encoding="utf-8") as f:
                json.dump([], f)

    def _load_all(self) -> List[Dict[str, Any]]:
        try:
            with open(self.db_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, list):
                    return []
                runs: List[Dict[str, Any]] = []
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    rec = dict(item)
                    if rec.get("split_version") is None:
                        rec["split_version"] = 1
                    else:
                        rec["split_version"] = int(rec["split_version"])
                    if not rec.get("status"):
                        rec["status"] = "candidate"
                    runs.append(rec)
                return runs
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def load_history(self) -> List[Dict[str, Any]]:
        return self._load_all()

    def _save_all(self, runs: List[Dict[str, Any]]) -> None:
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(runs, f, indent=2)

    def _lifecycle_overlay_path(self, dataset_id: str) -> str:
        base_dir = os.path.dirname(os.path.abspath(self.db_path))
        return os.path.join(base_dir, "datasets", dataset_id, "run_lifecycle.json")

    def _update_local_lifecycle_overlay(
        self, dataset_id: str, updates: Dict[str, Dict[str, str]], updated_at: str
    ) -> None:
        overlay_path = self._lifecycle_overlay_path(dataset_id)
        os.makedirs(os.path.dirname(overlay_path), exist_ok=True)
        existing: Dict[str, Any] = {"runs": {}}
        if os.path.exists(overlay_path):
            try:
                with open(overlay_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict) and isinstance(loaded.get("runs"), dict):
                        existing = loaded
            except (json.JSONDecodeError, OSError):
                existing = {"runs": {}}
        runs_map = dict(existing.get("runs", {}))
        for rid, upd in updates.items():
            runs_map[rid] = dict(upd)
        payload = {"runs": runs_map, "updated_at": updated_at}
        with open(overlay_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def save_run(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        record = dict(run_data)
        if "id" not in record or not record["id"]:
            record["id"] = f"run-{uuid.uuid4().hex[:8]}"
        if "timestamp" not in record or not record["timestamp"]:
            record["timestamp"] = datetime.utcnow().isoformat() + "Z"
        if not record.get("dataset_id"):
            record["dataset_id"] = DatasetRegistry.infer_dataset_id(record.get("stage", ""))
        if "split_version" not in record or record["split_version"] is None:
            record["split_version"] = 1
        else:
            record["split_version"] = int(record["split_version"])
        if not record.get("status"):
            record["status"] = "candidate"

        runs = self._load_all()
        runs.append(record)
        self._save_all(runs)
        if self.r2_sync and self.r2_sync.is_configured():
            self.r2_sync.push_run(record)
        return record

    def set_run_status(self, dataset_id: str, run_id: str, status: str) -> Dict[str, Any]:
        """Transition a run between 'candidate' and 'archival' and update lifecycle overlay."""
        if status not in ("candidate", "archival"):
            raise ValueError(f"Invalid lifecycle status '{status}'. Expected 'candidate' or 'archival'.")
        runs = self._load_all()
        target_idx: Optional[int] = None
        for idx, rec in enumerate(runs):
            if rec.get("id") == run_id and self._run_dataset_id(rec) == dataset_id:
                target_idx = idx
                break
        if target_idx is None:
            raise KeyError(f"Run '{run_id}' not found for dataset '{dataset_id}'.")

        now_iso = datetime.now(timezone.utc).isoformat()
        runs[target_idx]["status"] = status
        runs[target_idx]["status_updated_at"] = now_iso
        self._save_all(runs)

        updates = {run_id: {"status": status, "updated_at": now_iso}}
        self._update_local_lifecycle_overlay(dataset_id, updates, now_iso)
        if self.r2_sync and self.r2_sync.is_configured():
            self.r2_sync.push_lifecycle_map(dataset_id, updates)
        return runs[target_idx]

    def archive_runs_for_split(
        self,
        dataset_id: str,
        max_split_version: int,
        exclude_run_ids: Optional[Collection[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Bulk-archive candidate runs for dataset_id with split_version <= max_split_version."""
        excluded = set(exclude_run_ids or ())
        runs = self._load_all()
        now_iso = datetime.now(timezone.utc).isoformat()
        transitioned: List[Dict[str, Any]] = []
        updates: Dict[str, Dict[str, str]] = {}

        for rec in runs:
            if self._run_dataset_id(rec) != dataset_id:
                continue
            if rec.get("status", "candidate") != "candidate":
                continue
            if int(rec.get("split_version", 1) or 1) > int(max_split_version):
                continue
            rid = rec.get("id")
            if not rid or rid in excluded:
                continue
            rec["status"] = "archival"
            rec["status_updated_at"] = now_iso
            transitioned.append(rec)
            updates[rid] = {"status": "archival", "updated_at": now_iso}

        if not transitioned:
            return []

        self._save_all(runs)
        self._update_local_lifecycle_overlay(dataset_id, updates, now_iso)
        if self.r2_sync and self.r2_sync.is_configured():
            self.r2_sync.push_lifecycle_map(dataset_id, updates)
        return transitioned

    @staticmethod
    def _run_dataset_id(run: Dict[str, Any]) -> str:
        return run.get("dataset_id") or DatasetRegistry.infer_dataset_id(run.get("stage", ""))

    def get_leaderboard(
        self,
        stage: str,
        dataset_id: Optional[str] = None,
        split_version: Optional[int] = None,
        sort_by_subset: Optional[str] = None,
        include_archival: bool = True,
    ) -> List[Dict[str, Any]]:
        runs = self._load_all()
        stage_runs = [
            r
            for r in runs
            if r.get("stage") == stage
            and (dataset_id is None or self._run_dataset_id(r) == dataset_id)
            and (split_version is None or int(r.get("split_version", 1) or 1) == int(split_version))
            and (include_archival or r.get("status", "candidate") != "archival")
        ]

        # Sort descending by Candidate > Scored Subset > Complete Stage > F1 > Accuracy
        def sort_key(item: Dict[str, Any]) -> tuple:
            is_candidate = (item.get("status") or "candidate") == "candidate"
            metrics = item.get("metrics", {}) or {}
            if sort_by_subset is None:
                has_subset_score = True
                sub_incomplete = False
                f1 = metrics.get("f1", 0.0)
                acc = metrics.get("accuracy", 0.0)
            else:
                sub_map = item.get("subset_metrics")
                if not isinstance(sub_map, dict):
                    legacy_m = dict(metrics)
                    legacy_m.setdefault(
                        "total_samples",
                        sum(legacy_m.get(k, 0) for k in ("tp", "fp", "tn", "fn"))
                        or (1 if legacy_m else 0),
                    )
                    sub_map = {"default": legacy_m}
                sub_entry = sub_map.get(sort_by_subset)
                if isinstance(sub_entry, dict):
                    total_samples = sub_entry.get(
                        "total_samples",
                        sub_entry.get("tp", 0)
                        + sub_entry.get("fp", 0)
                        + sub_entry.get("tn", 0)
                        + sub_entry.get("fn", 0),
                    )
                    has_subset_score = bool(total_samples > 0)
                else:
                    has_subset_score = False
                sub_incomplete = (
                    bool(sub_entry.get("incomplete_stage", False))
                    if has_subset_score and isinstance(sub_entry, dict)
                    else False
                )
                if has_subset_score and isinstance(sub_entry, dict):
                    f1 = sub_entry.get("f1", 0.0)
                    acc = sub_entry.get("accuracy", 0.0)
                else:
                    f1 = 0.0
                    acc = 0.0

            return (
                is_candidate,
                has_subset_score,
                not sub_incomplete,
                float(f1) if f1 is not None else 0.0,
                float(acc) if acc is not None else 0.0,
            )

        stage_runs.sort(key=sort_key, reverse=True)
        return stage_runs

    def get_history(
        self,
        team_name: Optional[str] = None,
        stage: Optional[str] = None,
        dataset_id: Optional[str] = None,
        split_version: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        runs = self._load_all()
        filtered = runs
        if dataset_id is not None:
            filtered = [r for r in filtered if self._run_dataset_id(r) == dataset_id]
        if split_version is not None:
            filtered = [r for r in filtered if r.get("split_version", 1) == split_version]
        if team_name:
            filtered = [r for r in filtered if r.get("team_name") == team_name]
        if stage:
            filtered = [r for r in filtered if r.get("stage") == stage]
        return filtered

    def _artifact_dir(self, run_id: str, subdir: Optional[str] = None) -> str:
        if subdir:
            return os.path.join(self.models_dir, run_id, subdir)
        return os.path.join(self.models_dir, run_id)

    def save_model_artifact(
        self,
        run_id: str,
        zip_bytes: bytes,
        extracted_model_path: Optional[str] = None,
        labels: Optional[List[str]] = None,
        subdir: Optional[str] = None,
    ) -> Dict[str, str]:
        """Persist uploaded model zip and extracted model/labels under data/models/<run_id>/."""
        target_dir = self._artifact_dir(run_id, subdir=subdir)
        os.makedirs(target_dir, exist_ok=True)

        zip_path = os.path.join(target_dir, "submission.zip")
        with open(zip_path, "wb") as f:
            f.write(zip_bytes)

        artifacts: Dict[str, str] = {
            "model_dir": target_dir,
            "zip_path": zip_path,
        }

        if extracted_model_path and os.path.exists(extracted_model_path):
            dest_model = os.path.join(target_dir, os.path.basename(extracted_model_path))
            shutil.copy2(extracted_model_path, dest_model)
            artifacts["model_path"] = dest_model

        if labels is not None:
            labels_path = os.path.join(target_dir, "labels.txt")
            with open(labels_path, "w", encoding="utf-8") as f:
                for idx, lbl in enumerate(labels):
                    f.write(f"{idx} {lbl}\n")
            artifacts["labels_path"] = labels_path

        if self.r2_sync and self.r2_sync.is_configured():
            self.r2_sync.push_model_artifact(run_id, target_dir, subdir=subdir)

        return artifacts

    def get_model_artifact_bytes(
        self, run_id: str, subdir: Optional[str] = None
    ) -> Optional[Tuple[str, bytes]]:
        """Return (download_filename, bytes) for a run's archived submission.zip, or None."""
        if not run_id:
            return None
        resolved_id = run_id
        for rec in self._load_all():
            if rec.get("id") == run_id and rec.get("artifact_run_id"):
                resolved_id = str(rec["artifact_run_id"])
                break
        zip_path = os.path.join(self._artifact_dir(resolved_id, subdir=subdir), "submission.zip")
        if not os.path.exists(zip_path) and self.r2_sync and self.r2_sync.is_configured():
            self.r2_sync.ensure_model_artifact_local(resolved_id, self.models_dir, subdir=subdir)
        if not os.path.exists(zip_path):
            return None
        with open(zip_path, "rb") as f:
            suffix = f"_{subdir}" if subdir else ""
            return (f"{run_id}{suffix}_model.zip", f.read())
