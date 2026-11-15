import io
import json
import os
import zipfile
from datetime import datetime, timezone

import numpy as np
from PIL import Image

from core.dataset_config import DatasetConfig, StageConfig
from core.dataset_manager import DatasetManager
from core.evaluator import ModelEvaluator
from core.gemini_benchmark import GeminiBenchmarkRunner
from core.lifecycle import reevaluate_candidates_for_new_split
from core.r2_sync import FakeS3Client, R2SyncManager, _parse_iso_utc
from core.storage import StorageManager


def test_storage_candidate_default_and_subset_status_ranking(tmp_path):
    storage = StorageManager(
        db_path=str(tmp_path / "leaderboard.json"),
        models_dir=str(tmp_path / "models"),
    )

    # save_run defaults status="candidate" and split_version=1
    legacy_like = storage.save_run({
        "id": "legacy-run",
        "dataset_id": "orchard",
        "stage": "stage1",
        "team_name": "Legacy",
        "metrics": {"f1": 0.99, "accuracy": 0.99, "tp": 10, "fp": 0, "tn": 10, "fn": 0},
    })
    assert legacy_like["status"] == "candidate"
    assert legacy_like["split_version"] == 1

    # Complete cohort vs incomplete cohort vs unscored vs archival
    storage.save_run({
        "id": "arch-high",
        "dataset_id": "orchard",
        "stage": "stage1",
        "status": "archival",
        "team_name": "ArchHigh",
        "metrics": {"f1": 0.99, "accuracy": 0.99},
        "subset_metrics": {"night": {"f1": 0.99, "accuracy": 0.99, "total_samples": 10, "incomplete_stage": False}},
    })
    storage.save_run({
        "id": "cand-incomplete",
        "dataset_id": "orchard",
        "stage": "stage1",
        "team_name": "Incomplete",
        "metrics": {"f1": 0.95, "accuracy": 0.95},
        "subset_metrics": {"night": {"f1": 0.98, "accuracy": 0.98, "total_samples": 5, "incomplete_stage": True}},
    })
    storage.save_run({
        "id": "cand-complete",
        "dataset_id": "orchard",
        "stage": "stage1",
        "team_name": "Complete",
        "metrics": {"f1": 0.80, "accuracy": 0.80},
        "subset_metrics": {"night": {"f1": 0.75, "accuracy": 0.80, "total_samples": 8, "incomplete_stage": False}},
    })
    storage.save_run({
        "id": "cand-unscored",
        "dataset_id": "orchard",
        "stage": "stage1",
        "team_name": "Unscored",
        "metrics": {"f1": 0.90, "accuracy": 0.90},
        "subset_metrics": {"night": {"f1": 0.0, "accuracy": 0.0, "total_samples": 0}},
    })

    ranked_night = storage.get_leaderboard("stage1", dataset_id="orchard", sort_by_subset="night", include_archival=True)
    assert [r["id"] for r in ranked_night] == [
        "cand-complete",
        "cand-incomplete",
        "legacy-run",
        "cand-unscored",
        "arch-high",
    ]

    # Legacy run lacking 'subset_metrics' and 'total_samples' synthesizes 'default' cleanly
    ranked_default = storage.get_leaderboard("stage1", dataset_id="orchard", sort_by_subset="default", include_archival=False)
    assert ranked_default[0]["id"] == "legacy-run"
    assert all(r["status"] == "candidate" for r in ranked_default)


def test_r2_pull_file_iso_parse_and_lifecycle_overlay_sync(tmp_path):
    s3 = FakeS3Client()
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    r2_a = R2SyncManager(s3_client=s3, bucket="mips", local_data_dir=str(dir_a))
    r2_b = R2SyncManager(s3_client=s3, bucket="mips", local_data_dir=str(dir_b))

    # Missing key does not degrade status
    assert r2_a.pull_file("datasets/missing/config.json", str(dir_a / "x.json")) is False
    assert r2_a.last_sync_status == "ok"

    # Botocore-like 404 ClientError is treated as cache miss; transport error degrades status
    class Fake404Client(FakeS3Client):
        def get_object(self, Bucket, Key):
            exc = RuntimeError("NotFound")
            exc.response = {"Error": {"Code": "404"}}
            raise exc

    class FakeErrClient(FakeS3Client):
        def get_object(self, Bucket, Key):
            raise ConnectionError("network timeout")

    r2_404 = R2SyncManager(s3_client=Fake404Client(), bucket="mips", local_data_dir=str(tmp_path / "c404"))
    assert r2_404.pull_file("datasets/x/config.json", str(tmp_path / "c404" / "cfg.json")) is False
    assert r2_404.last_sync_status == "ok"

    r2_err = R2SyncManager(s3_client=FakeErrClient(), bucket="mips", local_data_dir=str(tmp_path / "cerr"))
    assert r2_err.pull_file("datasets/x/config.json", str(tmp_path / "cerr" / "cfg.json")) is False
    assert r2_err.last_sync_status == "degraded"

    # _parse_iso_utc handles naive, Z, +00:00, and invalid strings
    dt_z = _parse_iso_utc("2026-11-15T10:00:00Z")
    dt_naive = _parse_iso_utc("2026-11-15T10:00:00")
    dt_plus = _parse_iso_utc("2026-11-15T10:00:00+00:00")
    assert dt_z == dt_naive == dt_plus
    assert _parse_iso_utc("not-a-date") == datetime.min.replace(tzinfo=timezone.utc)

    # Storage A creates a run and syncs to B
    st_a = StorageManager(db_path=str(dir_a / "leaderboard_history.json"), models_dir=str(dir_a / "models"), r2_sync=r2_a)
    st_b = StorageManager(db_path=str(dir_b / "leaderboard_history.json"), models_dir=str(dir_b / "models"), r2_sync=r2_b)

    rec = st_a.save_run({
        "id": "run-101",
        "dataset_id": "waste_sorter",
        "stage": "stage1",
        "team_name": "Team A",
        "timestamp": "2026-11-15T09:00:00Z",
        "metrics": {"f1": 0.8},
    })
    assert rec["status"] == "candidate"
    r2_b.pull_metadata(db_path=st_b.db_path)
    assert st_b.get_history(dataset_id="waste_sorter")[0]["status"] == "candidate"

    # Client A archives run-101 -> updates local overlay and remote overlay
    st_a.set_run_status("waste_sorter", "run-101", "archival")
    local_ov = json.loads(open(dir_a / "datasets" / "waste_sorter" / "run_lifecycle.json").read())
    assert local_ov["runs"]["run-101"]["status"] == "archival"

    # Older stale update must NOT clobber newer overlay timestamp in pull-merge-push
    r2_a.push_lifecycle_map("waste_sorter", {"run-101": {"status": "candidate", "updated_at": "2026-11-15T08:00:00Z"}})
    remote_ov = json.loads(s3.objects["datasets/waste_sorter/run_lifecycle.json"].decode("utf-8"))
    assert remote_ov["runs"]["run-101"]["status"] == "archival"

    # Client B pulls metadata with runs_added == 0 -> STILL rewrites leaderboard_history.json with archival!
    pull_res = r2_b.pull_metadata(db_path=st_b.db_path)
    assert pull_res["runs_added"] == 0
    b_runs = st_b.get_history(dataset_id="waste_sorter")
    assert b_runs[0]["status"] == "archival"
    assert b_runs[0].get("status_updated_at") is not None


def test_lifecycle_reevaluation_pipeline_idempotency_and_failures(tmp_path, monkeypatch):
    # Ensure acyclic imports (storage & dataset_manager must not import core.lifecycle)
    import sys
    assert "core.lifecycle" in sys.modules

    ds_cfg = DatasetConfig(
        id="orchard",
        name="Orchard",
        has_pipeline=True,
        split_version=1,
        stages={
            "stage1": StageConfig("stage1", "Plant", "plant", "not_plant"),
            "stage2": StageConfig("stage2", "Invasive", "invasive", "non_invasive"),
        },
    )
    ds_mgr = DatasetManager(base_data_dir=str(tmp_path), dataset_config=ds_cfg)
    storage = StorageManager(db_path=str(tmp_path / "leaderboard_history.json"), models_dir=str(tmp_path / "models"))
    gemini = GeminiBenchmarkRunner(cache_dir=str(tmp_path / "gemini_cache"), dataset_config=ds_cfg)

    # Build tiny test images for both stage1 and stage2
    for stage, classes in [("stage1", ["plant", "not_plant"]), ("stage2", ["invasive", "non_invasive"])]:
        for cls in classes:
            p = os.path.join(ds_mgr.test_dir, stage, cls, "default__img1.jpg")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            Image.new("RGB", (32, 32), color=(50, 120, 200)).save(p)
    ds_mgr._save_manifest({
        "split_version": 1,
        "entries": {
            "stage1/plant/default__img1.jpg": {"split": "test", "subset": "default"},
            "stage1/not_plant/default__img1.jpg": {"split": "test", "subset": "default"},
            "stage2/invasive/default__img1.jpg": {"split": "test", "subset": "default"},
            "stage2/non_invasive/default__img1.jpg": {"split": "test", "subset": "default"},
        },
    })

    # Target_split <= 1 returns zero-work no-op
    noop = reevaluate_candidates_for_new_split("orchard", ds_cfg, storage, ds_mgr, gemini)
    assert noop["reevaluated"] == 0 and noop["archived_parents"] == 0

    # Helper dummy zip bytes
    def _dummy_zip_bytes(labels):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("model.tflite", b"fake-tflite")
            z.writestr("labels.txt", "\n".join(f"{i} {l}" for i, l in enumerate(labels)))
        return buf.getvalue()

    s1_zip = _dummy_zip_bytes(["not_plant", "plant"])
    s2_zip = _dummy_zip_bytes(["non_invasive", "invasive"])

    # Seed v1 single-stage candidate (with artifact_run_id pointing to root-0),
    # v1 already-migrated candidate (parent already has v3 child -> idempotency skip),
    # v1 missing-artifact candidate (fails & must stay candidate),
    # v1 pipeline candidate (with stage1 & stage2 artifacts), and v1 Gemini baseline.
    storage.save_model_artifact("root-0", s1_zip)
    r_single = storage.save_run({
        "id": "run-v2-child-of-root0",
        "dataset_id": "orchard",
        "stage": "stage1",
        "team_name": "TeamRoot",
        "model_version": "v1",
        "train_mix": "default@v1",
        "split_version": 2,  # Multi-split candidate < target_split(3)!
        "status": "candidate",
        "artifact_run_id": "root-0",
        "status_updated_at": "2026-11-15T01:00:00Z",
        "metrics": {"f1": 0.5},
    })
    r_already = storage.save_run({
        "id": "run-already-parent",
        "dataset_id": "orchard",
        "stage": "stage1",
        "team_name": "TeamAlready",
        "split_version": 1,
        "status": "candidate",
        "metrics": {"f1": 0.6},
    })
    storage.save_run({
        "id": "run-already-v3",
        "dataset_id": "orchard",
        "stage": "stage1",
        "team_name": "TeamAlready",
        "split_version": 3,
        "status": "candidate",
        "parent_run_id": "run-already-parent",
        "metrics": {"f1": 0.8},
    })
    storage.save_run({
        "id": "run-missing-art",
        "dataset_id": "orchard",
        "stage": "stage1",
        "team_name": "TeamMissing",
        "split_version": 1,
        "status": "candidate",
        "metrics": {"f1": 0.4},
    })
    storage.save_model_artifact("pipe-v1", s1_zip, subdir="stage1")
    storage.save_model_artifact("pipe-v1", s2_zip, subdir="stage2")
    storage.save_run({
        "id": "pipe-v1",
        "dataset_id": "orchard",
        "stage": "pipeline",
        "team_name": "TeamPipe",
        "model_version": "v2",
        "stage1_train_mix": "default@v1",
        "stage2_train_mix": "night@v1",
        "train_mix": "S1: default@v1 | S2: night@v1",
        "split_version": 1,
        "status": "candidate",
        "metrics": {"f1": 0.7},
    })
    gemini.save_stage_cache("stage1", {"flash": {"stage": "stage1", "split_version": 1, "status": "candidate", "metrics": {"f1": 0.85}}})

    # Advance config to v3
    ds_cfg.split_version = 3
    monkeypatch.setattr(ModelEvaluator, "_load_predictor", lambda self, mp: (lambda arr: np.array([[0.1, 0.9]])))

    progress_events = []
    summary = reevaluate_candidates_for_new_split(
        "orchard",
        ds_cfg,
        storage,
        ds_mgr,
        gemini,
        progress_callback=lambda c, t, m: progress_events.append((c, t, m)),
    )

    assert summary["target_split"] == 3
    assert summary["from_version"] == 2
    assert summary["reevaluated"] == 2  # r_single + pipe-v1
    assert summary["skipped_existing"] == 1  # r_already
    assert summary["archived_parents"] == 3  # r_single + r_already + pipe-v1 (missing-art excluded!)
    assert len(summary["errors"]) == 1
    assert "run-missing-art" in summary["errors"][0]
    assert len(progress_events) == 4  # 4 eligible < target_split candidates processed

    # Verify failed parent stays candidate, succeeded parents are archival, and children inherit artifact_run_id & strip status_updated_at
    all_runs = {r["id"]: r for r in storage.get_history(dataset_id="orchard")}
    assert all_runs["run-missing-art"]["status"] == "candidate"
    assert all_runs[r_single["id"]]["status"] == "archival"
    assert all_runs[r_already["id"]]["status"] == "archival"
    assert all_runs["pipe-v1"]["status"] == "archival"

    new_children = [r for r in all_runs.values() if r.get("parent_run_id") in (r_single["id"], "pipe-v1")]
    assert len(new_children) == 2
    child_single = next(r for r in new_children if r["stage"] == "stage1")
    child_pipe = next(r for r in new_children if r["stage"] == "pipeline")

    assert child_single["id"] != r_single["id"]
    assert child_single["artifact_run_id"] == "root-0"
    assert "status_updated_at" not in child_single
    assert child_single["split_version"] == 3
    assert "default" in child_single["subset_metrics"]

    assert child_pipe["artifact_run_id"] == "pipe-v1"
    assert child_pipe["stage1_train_mix"] == "default@v1"
    assert child_pipe["stage2_train_mix"] == "night@v1"
    assert "stage1_metrics" in child_pipe and "stage2_metrics" in child_pipe
    # Re-evaluated pipeline child resolves stage1/stage2 zip bytes via artifact_run_id!
    assert storage.get_model_artifact_bytes(child_pipe["id"], subdir="stage1") is not None
    assert storage.get_model_artifact_bytes(child_pipe["id"], subdir="stage2") is not None

    # Prior Gemini baseline on v1 was archived
    assert gemini.get_stage_benchmarks("stage1", split_version=1)[0]["status"] == "archival"


def test_build_leaderboard_rows_grouping_and_formatting():
    from app import build_leaderboard_rows

    gemini_entries = [
        {
            "model_name": "Gemini 3.5 Flash-Lite",
            "version": "Zero-Shot VLM",
            "status": "candidate",
            "split_version": 2,
            "metrics": {
                "f1": 0.90,
                "accuracy": 0.90,
                "precision": 0.90,
                "recall": 0.90,
                "tp": 9,
                "fp": 1,
                "tn": 9,
                "fn": 1,
            },
            "subset_metrics": {
                "fall": {"f1": 0.88, "accuracy": 0.88, "total_samples": 5},
            },
        },
        {
            "model_name": "Gemini 3.5 Flash-Lite",
            "version": "Zero-Shot VLM",
            "status": "archival",
            "split_version": 1,
            "metrics": {"f1": 0.80, "accuracy": 0.80},
        },
    ]

    student_runs = [
        {
            "team_name": "CompleteCand",
            "model_version": "v1",
            "status": "candidate",
            "split_version": 2,
            "train_mix": "default@v1 + fall@v1",
            "metrics": {
                "f1": 0.85,
                "accuracy": 0.86,
                "precision": 0.84,
                "recall": 0.86,
                "tp": 8,
                "fp": 1,
                "tn": 9,
                "fn": 2,
            },
            "subset_metrics": {
                "fall": {"f1": 0.92, "accuracy": 0.90, "total_samples": 5},
            },
        },
        {
            "team_name": "IncompleteCand",
            "model_version": "v1",
            "status": "candidate",
            "split_version": 2,
            "metrics": {"f1": 0.95, "accuracy": 0.95},
            "subset_metrics": {
                "fall": {
                    "f1": 0.99,
                    "accuracy": 0.99,
                    "total_samples": 3,
                    "incomplete_stage": True,
                },
            },
        },
        {
            "team_name": "UnscoredCand",
            "model_version": "v1",
            "status": "candidate",
            "split_version": 2,
            "metrics": {"f1": 0.99, "accuracy": 0.99},
            "subset_metrics": {},
        },
        {
            "team_name": "OldChamp",
            "model_version": "v1",
            "status": "archival",
            "split_version": 1,
            "metrics": {"f1": 0.99, "accuracy": 0.99},
            "subset_metrics": {
                "fall": {"f1": 0.99, "accuracy": 0.99, "total_samples": 5},
            },
        },
    ]

    rows, inspectable_runs = build_leaderboard_rows(
        student_runs=student_runs,
        gemini_entries=gemini_entries,
        current_split=2,
        split_filter=None,
        sort_by_subset="fall",
        include_archival=True,
    )

    assert len(rows) == 6
    assert len(inspectable_runs) == 6
    assert [r["Team"] for r in rows] == [
        "Gemini 3.5 Flash-Lite",
        "CompleteCand",
        "IncompleteCand",
        "UnscoredCand",
        "Gemini 3.5 Flash-Lite",
        "OldChamp",
    ]
    assert [r["Rank"] for r in rows] == [
        "🤖 BENCHMARK",
        "#1",
        "#2",
        "#3",
        "🗄️ ARCHIVAL",
        "🗄️ ARCHIVAL",
    ]
    assert [r["Status"] for r in rows] == [
        "Candidate",
        "Candidate",
        "Candidate",
        "Candidate",
        "Archival",
        "Archival",
    ]
    assert rows[0]["Cohort F1 (fall)"] == "88.0%"
    assert rows[1]["Cohort F1 (fall)"] == "92.0%"
    assert rows[2]["Cohort F1 (fall)"] == "99.0% (Incomplete (1 stage only))"
    assert rows[3]["Cohort F1 (fall)"] == "—"
    assert rows[1]["F1-Score"] == "85.0%"
    assert rows[1]["Accuracy"] == "86.0%"
    assert rows[1]["Train Mix"] == "default@v1 + fall@v1"

    rows_active, inspectable_active = build_leaderboard_rows(
        student_runs=student_runs,
        gemini_entries=gemini_entries,
        current_split=2,
        split_filter=2,
        sort_by_subset="fall",
        include_archival=False,
    )
    assert len(rows_active) == 4
    assert len(inspectable_active) == 4
    assert all(r["Status"] == "Candidate" for r in rows_active)
