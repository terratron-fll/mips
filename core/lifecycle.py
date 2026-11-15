import gc
import sys
from typing import Any, Callable, Dict, List, Optional, Set

from core.dataset_config import DatasetConfig
from core.dataset_manager import DatasetManager
from core.evaluator import ModelEvaluator
from core.gemini_benchmark import GeminiBenchmarkRunner
from core.pipeline import PipelineEvaluator
from core.storage import StorageManager


def _cleanup_tf_memory() -> None:
    if "tensorflow" in sys.modules:
        try:
            sys.modules["tensorflow"].keras.backend.clear_session()
        except Exception:
            pass
    gc.collect()


def reevaluate_candidates_for_new_split(
    dataset_id: str,
    dataset_config: DatasetConfig,
    storage: StorageManager,
    dataset_mgr: DatasetManager,
    gemini_runner: GeminiBenchmarkRunner,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Re-evaluate active Candidate runs against the expanded test split and archive parents."""
    target_split = int(dataset_config.split_version)
    from_version = target_split - 1
    if target_split <= 1:
        return {
            "target_split": target_split,
            "from_version": from_version,
            "reevaluated": 0,
            "skipped_existing": 0,
            "archived_parents": 0,
            "errors": [],
        }

    all_dataset_runs = storage.get_history(dataset_id=dataset_id)
    candidates = [
        r
        for r in all_dataset_runs
        if r.get("status", "candidate") == "candidate"
        and int(r.get("split_version", 1) or 1) < target_split
    ]
    migrated_parent_ids = {
        r["parent_run_id"]
        for r in all_dataset_runs
        if int(r.get("split_version", 1) or 1) == target_split and r.get("parent_run_id")
    }

    failed_parent_ids: Set[str] = set()
    archived_parent_ids: Set[str] = set()
    errors: List[str] = []
    reevaluated = 0
    skipped_existing = 0
    total_candidates = len(candidates)

    evaluator = ModelEvaluator(
        test_dataset_dir=dataset_mgr.test_dir,
        dataset_config=dataset_config,
        manifest_path=dataset_mgr.manifest_path,
    )
    pipeline_evaluator = PipelineEvaluator(evaluator=evaluator)

    for idx, run in enumerate(candidates, start=1):
        parent_id = str(run["id"])
        source_artifact_id = str(run.get("artifact_run_id") or parent_id)
        team_label = str(run.get("team_name") or parent_id)
        stage = str(run.get("stage", ""))

        if parent_id in migrated_parent_ids:
            skipped_existing += 1
            storage.set_run_status(dataset_id, parent_id, "archival")
            archived_parent_ids.add(parent_id)
            if progress_callback is not None:
                progress_callback(
                    idx,
                    total_candidates,
                    f"Skipped already migrated {team_label} ({parent_id})",
                )
            continue

        msg = ""
        try:
            if stage == "pipeline":
                s1_art = storage.get_model_artifact_bytes(source_artifact_id, subdir="stage1")
                s2_art = storage.get_model_artifact_bytes(source_artifact_id, subdir="stage2")
                if s1_art is None or s2_art is None:
                    missing = []
                    if s1_art is None:
                        missing.append("stage1")
                    if s2_art is None:
                        missing.append("stage2")
                    raise FileNotFoundError(
                        f"Missing archived {', '.join(missing)} artifact for pipeline run '{parent_id}'"
                    )
                pipe_res = pipeline_evaluator.evaluate_pipeline(s1_art[1], s2_art[1])
                child_record = {
                    "dataset_id": dataset_id,
                    "stage": "pipeline",
                    "team_name": run.get("team_name"),
                    "model_version": run.get("model_version"),
                    "notes": run.get("notes"),
                    "train_mix": run.get("train_mix"),
                    "stage1_train_mix": run.get("stage1_train_mix"),
                    "stage2_train_mix": run.get("stage2_train_mix"),
                    "split_version": target_split,
                    "status": "candidate",
                    "parent_run_id": parent_id,
                    "artifact_run_id": source_artifact_id,
                    "metrics": pipe_res["metrics"],
                    "subset_metrics": pipe_res["subset_metrics"],
                    "stage1_metrics": pipe_res["stage1_metrics"],
                    "stage2_metrics": pipe_res["stage2_metrics"],
                    "stage1_subset_metrics": pipe_res["stage1_subset_metrics"],
                    "stage2_subset_metrics": pipe_res["stage2_subset_metrics"],
                    "errors": pipe_res["errors"],
                }
            else:
                art = storage.get_model_artifact_bytes(source_artifact_id)
                if art is None:
                    raise FileNotFoundError(
                        f"Missing archived artifact for run '{parent_id}' (source '{source_artifact_id}')"
                    )
                eval_res = evaluator.evaluate_submission(art[1], stage=stage)
                child_record = {
                    "dataset_id": dataset_id,
                    "stage": stage,
                    "team_name": run.get("team_name"),
                    "model_version": run.get("model_version"),
                    "notes": run.get("notes"),
                    "train_mix": run.get("train_mix"),
                    "split_version": target_split,
                    "status": "candidate",
                    "parent_run_id": parent_id,
                    "artifact_run_id": source_artifact_id,
                    "metrics": eval_res["metrics"],
                    "subset_metrics": eval_res["subset_metrics"],
                    "errors": eval_res["errors"],
                }

            storage.save_run(child_record)
            reevaluated += 1
            storage.set_run_status(dataset_id, parent_id, "archival")
            archived_parent_ids.add(parent_id)
            msg = f"Re-evaluated {team_label} ({stage}) on v{target_split}"
        except Exception as exc:
            failed_parent_ids.add(parent_id)
            errors.append(f"{parent_id} ({team_label}): {exc}")
            msg = f"Failed re-evaluation for {team_label} ({parent_id}): {exc}"
        finally:
            _cleanup_tf_memory()

        if progress_callback is not None:
            progress_callback(idx, total_candidates, msg)

    for stage_id in dataset_config.stages:
        gemini_runner.archive_split_version(stage_id, max_split_version=from_version)

    swept = storage.archive_runs_for_split(
        dataset_id,
        max_split_version=from_version,
        exclude_run_ids=failed_parent_ids,
    )
    for rec in swept:
        if rec.get("id"):
            archived_parent_ids.add(str(rec["id"]))

    return {
        "target_split": target_split,
        "from_version": from_version,
        "reevaluated": reevaluated,
        "skipped_existing": skipped_existing,
        "archived_parents": len(archived_parent_ids),
        "errors": errors,
    }
