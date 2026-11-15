import json
from core.dataset_config import DatasetConfig, StageConfig
from core.evaluator import ModelEvaluator
from core.gemini_benchmark import GeminiBenchmarkRunner
from core.pipeline import PipelineEvaluator
from core.r2_sync import FakeS3Client, R2SyncManager


def test_model_evaluator_resolves_custom_dataset_labels(tmp_path):
    ds_cfg = DatasetConfig(
        id="waste_sorter",
        name="Waste Sorter",
        stages={
            "stage1": StageConfig(
                stage_id="stage1",
                name="Recyclable vs Trash",
                pos_label="recyclable",
                neg_label="trash",
            )
        },
    )
    evaluator = ModelEvaluator(test_dataset_dir=str(tmp_path), dataset_config=ds_cfg)
    pos_idx, neg_idx = evaluator.resolve_class_indices(["trash", "recyclable"], "stage1")
    assert (pos_idx, neg_idx) == (1, 0)


def test_pipeline_evaluator_accepts_test_dataset_dir(tmp_path):
    pe = PipelineEvaluator(test_dataset_dir=str(tmp_path))
    assert pe.evaluator.test_dataset_dir == str(tmp_path)


def test_gemini_benchmark_runner_per_dataset_cache_and_r2_push(tmp_path):
    s3 = FakeS3Client()
    sync = R2SyncManager(s3_client=s3, bucket="mips", local_data_dir=str(tmp_path))

    ds_cfg = DatasetConfig(
        id="waste_sorter",
        name="Waste Sorter",
        split_version=2,
        stages={
            "stage1": StageConfig(
                stage_id="stage1",
                name="Recyclable vs Trash",
                pos_label="recyclable",
                neg_label="trash",
            )
        },
    )
    runner = GeminiBenchmarkRunner(
        cache_dir=str(tmp_path / "gemini_cache"),
        dataset_config=ds_cfg,
        r2_sync=sync,
    )
    assert "recyclable" in runner.get_default_prompt("stage1", api_type="generate_content")
    spec = runner.get_decision_spec("stage1")
    assert "recyclable" in spec["criteria"] and "trash" in spec["criteria"]

    runner.save_stage_cache("stage1", {"flash": {"stage": "stage1", "split_version": 2, "metrics": {"f1": 0.91}}})
    assert "gemini_cache/waste_sorter/stage1.json" in s3.objects

    # Should not collide with invasive_plants stage1
    benches = runner.get_stage_benchmarks("stage1")
    assert len(benches) == 1
    assert benches[0]["metrics"]["f1"] == 0.91


def test_load_subset_lookup_and_binary_grouped_metrics(tmp_path):
    from core.evaluator import (
        ModelEvaluator,
        compute_subset_grouped_metrics,
        load_subset_lookup,
    )

    ds_dir = tmp_path / "datasets" / "ds1"
    test_dir = ds_dir / "test_dataset"
    stage_dir = test_dir / "stage1"
    stage_dir.mkdir(parents=True)

    manifest = {
        "split_version": 1,
        "entries": {
            "stage1/plant/default__a1_leaf.png": {"split": "test", "subset": "default"},
            "stage1/plant/night__b2_leaf.jpg": {"split": "test", "subset": "night"},
            "stage2/invasive/rain__c3_weed.jpg": {"split": "test", "subset": "rain"},
        },
    }
    (ds_dir / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Parent lookup (with trailing slash) and grandparent stage lookup
    parent_lookup = load_subset_lookup(str(test_dir) + "/", stage="stage1")
    grandparent_lookup = load_subset_lookup(str(stage_dir), stage="stage1")
    assert parent_lookup == {
        "stage1/plant/default__a1_leaf": "default",
        "stage1/plant/night__b2_leaf": "night",
    }
    assert grandparent_lookup == parent_lookup

    # Explicit missing manifest_path returns {} even if default parent manifest exists
    assert load_subset_lookup(str(test_dir), manifest_path=str(tmp_path / "missing.json")) == {}

    # Legacy assignments fallback resolves all entries to "default"
    legacy_path = tmp_path / "legacy_manifest.json"
    legacy_path.write_text(
        json.dumps({"split_version": 1, "assignments": {"stage1/plant/old_img.png": "test"}}),
        encoding="utf-8",
    )
    assert load_subset_lookup(str(test_dir), manifest_path=str(legacy_path), stage="stage1") == {
        "stage1/plant/old_img": "default"
    }

    # compute_subset_grouped_metrics computes [0.0, 1.0] binary metrics with tp..fn counts
    grouped = compute_subset_grouped_metrics([
        {"true_idx": 1, "pred_idx": 1, "subset": "default"},
        {"true_idx": 0, "pred_idx": 0, "subset": "default"},
        {"true_idx": 1, "pred_idx": 0, "subset": "night"},
    ])
    assert grouped["default"] == {
        "accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "tp": 1,
        "fp": 0,
        "tn": 1,
        "fn": 0,
        "total_samples": 2,
    }
    assert grouped["night"]["fn"] == 1
    assert grouped["night"]["accuracy"] == 0.0
    assert grouped["night"]["total_samples"] == 1
    assert isinstance(ModelEvaluator.compute_binary_metrics([1, 0], [1, 1]), dict)


def test_single_pass_evaluator_and_pipeline_recombination(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    ds_cfg = DatasetConfig(
        id="orchard",
        name="Orchard",
        has_pipeline=True,
        stages={
            "stage1": StageConfig("stage1", "Plant", "plant", "not_plant"),
            "stage2": StageConfig("stage2", "Invasive", "invasive", "non_invasive"),
        },
    )
    ds_root = tmp_path / "datasets" / "orchard"
    test_dir = ds_root / "test_dataset"

    # Build 8 stage1 not_plant (night) + 8 stage1 plant (default) -> make high-conf mistakes
    manifest_entries = {}
    for i in range(8):
        p = test_dir / "stage1" / "not_plant" / f"night__np_{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color=(i * 10, 0, 0)).save(p)
        manifest_entries[f"stage1/not_plant/night__np_{i}.png"] = {"split": "test", "subset": "night"}
    for i in range(8):
        p = test_dir / "stage1" / "plant" / f"default__p_{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color=(0, 200, i * 10)).save(p)
        manifest_entries[f"stage1/plant/default__p_{i}.jpg"] = {"split": "test", "subset": "default"}

    (ds_root / "split_manifest.json").write_text(
        json.dumps({"split_version": 1, "entries": manifest_entries}),
        encoding="utf-8",
    )

    ev = ModelEvaluator(test_dataset_dir=str(test_dir), dataset_config=ds_cfg)
    monkeypatch.setattr(ev, "unpack_model_zip", lambda z, d: ("fake.tflite", ["not_plant", "plant"]))
    # Always predict "plant" -> night (not_plant) has 8 errors (FP), default (plant) has 0 errors!
    monkeypatch.setattr(ev, "_load_predictor", lambda mp: (lambda arr: np.array([[0.1, 0.9]])))

    res1 = ev.evaluate_submission(b"dummy-zip", stage="stage1")
    assert set(res1["subset_metrics"].keys()) == {"default", "night"}
    assert res1["subset_metrics"]["default"]["accuracy"] == 1.0
    assert res1["subset_metrics"]["night"]["fp"] == 8
    assert all("stage" not in err and "subset" in err for err in res1["errors"])

    # Combine with partial stage2 result (has 'default' + 'rain_only', omits 'night')
    res2_partial = {
        "stage": "stage2",
        "metrics": {
            "accuracy": 0.9,
            "precision": 0.8,
            "recall": 1.0,
            "f1": 0.8889,
            "tp": 4,
            "fp": 1,
            "tn": 5,
            "fn": 0,
            "total_samples": 10,
        },
        "subset_metrics": {
            "default": {
                "accuracy": 0.9,
                "precision": 0.8,
                "recall": 1.0,
                "f1": 0.8889,
                "tp": 4,
                "fp": 1,
                "tn": 5,
                "fn": 0,
                "total_samples": 10,
            },
            "rain_only": {
                "accuracy": 0.5,
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
                "tp": 1,
                "fp": 1,
                "tn": 1,
                "fn": 1,
                "total_samples": 4,
            },
        },
        "errors": [
            {
                "filename": "rain_err.jpg",
                "true_label": "invasive",
                "predicted_label": "non_invasive",
                "confidence": 0.92,
                "subset": "rain_only",
            }
        ],
    }

    combined = PipelineEvaluator.combine_stage_results(res1, res2_partial)
    pm = combined["metrics"]
    assert pm["stage1_acc"] == res1["metrics"]["accuracy"]
    assert pm["stage2_acc"] == 0.9
    assert pm["total_samples"] == res1["metrics"]["total_samples"] + 10
    assert pm["tp"] + pm["fp"] + pm["tn"] + pm["fn"] == pm["total_samples"]
    assert pm["incomplete_stage"] is False
    assert combined["stage1_result"] is res1
    assert combined["stage2_result"] is res2_partial

    sub_default = combined["subset_metrics"]["default"]
    assert sub_default["incomplete_stage"] is False
    assert "stage1_metrics" not in sub_default and "stage2_metrics" not in sub_default

    assert combined["subset_metrics"]["night"]["incomplete_stage"] is True
    assert combined["subset_metrics"]["night"]["available_stage"] == "stage1"
    assert combined["subset_metrics"]["rain_only"]["incomplete_stage"] is True
    assert combined["subset_metrics"]["rain_only"]["available_stage"] == "stage2"
    assert any(err.get("stage") == "stage1" for err in combined["errors"])
    assert any(err.get("stage") == "stage2" and err.get("subset") == "rain_only" for err in combined["errors"])


def test_gemini_versioned_cache_incremental_predictions_and_archival(tmp_path, monkeypatch):
    import hashlib
    from PIL import Image

    s3 = FakeS3Client()
    r2 = R2SyncManager(s3_client=s3, bucket="mips", local_data_dir=str(tmp_path))
    ds_cfg = DatasetConfig(
        id="citrus",
        name="Citrus",
        split_version=2,
        stages={
            "stage1": StageConfig("stage1", "Stage 1", "canker", "healthy"),
        },
    )
    runner = GeminiBenchmarkRunner(
        cache_dir=str(tmp_path / "gemini_cache"),
        cache_file=str(tmp_path / "gemini_cache.json"),
        api_key=None,  # Explicitly no API key -> tests deferred client when all images are cached!
        dataset_config=ds_cfg,
        r2_sync=r2,
    )

    ds_root = tmp_path / "datasets" / "citrus"
    test_dir = ds_root / "test_dataset"
    (test_dir / "stage1" / "canker").mkdir(parents=True)
    (test_dir / "stage1" / "healthy").mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(200, 50, 50)).save(test_dir / "stage1" / "canker" / "a1.jpg")
    Image.new("RGB", (32, 32), color=(50, 200, 50)).save(test_dir / "stage1" / "healthy" / "b1.jpg")

    manifest = {
        "split_version": 2,
        "entries": {
            "stage1/canker/a1.jpg": {"split": "test", "subset": "default"},
            "stage1/healthy/b1.jpg": {"split": "test", "subset": "night"},
        },
    }
    (ds_root / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Seed legacy single-entry cache WITHOUT 'preset' field (defaults fallback preset to 'flash_lite')
    # plus reserved keys exclusion & pre-populated predictions_by_image for offline v2 eval
    default_prompt = runner.get_default_prompt("stage1", api_type="generate_content")
    prompt_hash = hashlib.sha256(default_prompt.encode("utf-8")).hexdigest()[:12]
    legacy_or_versioned = {
        "presets": {
            "flash": {
                "v1": {
                    "stage": "stage1",
                    "preset": "flash",
                    "split_version": 1,
                    "status": "candidate",
                    "metrics": {"f1": 0.7},
                }
            }
        },
        "predictions_by_image": {
            f"flash_lite__{prompt_hash}": {
                "canker/a1.jpg": {"predicted_label": "canker", "confidence": 0.99, "reasoning": "ok"},
                "healthy/b1.jpg": {"predicted_label": "canker", "confidence": 0.88, "reasoning": "false pos"},
            }
        },
    }
    runner.save_stage_cache("stage1", legacy_or_versioned)

    # Reserved keys MUST NOT be returned as benchmark entries
    benches_all = runner.get_stage_benchmarks("stage1")
    assert len(benches_all) == 1
    assert benches_all[0]["preset"] == "flash"

    # Evaluate flash_lite offline with api_key=None using predictions_by_image!
    res_v2 = runner.evaluate_stage_benchmark("stage1", test_images_dir=str(test_dir), preset="flash_lite")
    assert res_v2["split_version"] == 2
    assert res_v2["status"] == "candidate"
    assert res_v2["subset_metrics"]["default"]["f1"] == 1.0
    assert res_v2["subset_metrics"]["night"]["fp"] == 1
    assert res_v2["errors"][0]["subset"] == "night"

    # Verify v1 preserved alongside v2 and split_version filtering works
    assert len(runner.get_stage_benchmarks("stage1", split_version=1)) == 1
    assert len(runner.get_stage_benchmarks("stage1", split_version=2)) == 1
    assert len(runner.get_stage_benchmarks("stage1")) == 2

    # Archival up to split 1 marks flash v1 archival, keeps flash_lite v2 candidate, and is idempotent
    runner.archive_split_version("stage1", max_split_version=1)
    assert runner.get_stage_benchmarks("stage1", split_version=1)[0]["status"] == "archival"
    assert runner.get_stage_benchmarks("stage1", split_version=2)[0]["status"] == "candidate"

    puts_after_first = s3.put_count
    runner.archive_split_version("stage1", max_split_version=1)
    assert s3.put_count == puts_after_first  # Zero redundant R2 pushes!

    # Check legacy single-dict fallback normalization preserves split_version & defaults preset -> "flash_lite"
    norm_legacy = runner._normalize_stage_data({"metrics": {"f1": 0.65}, "split_version": 2})
    assert norm_legacy["presets"]["flash_lite"]["v2"]["status"] == "candidate"
    assert norm_legacy["presets"]["flash_lite"]["v2"]["split_version"] == 2
