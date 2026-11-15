import io
import json
import os
import zipfile
from PIL import Image, ImageDraw

import pytest

from core.dataset_config import DatasetConfig, StageConfig, SubsetConfig
from core.dataset_manager import (
    DatasetManager,
    _compute_dhash,
    _compute_sha256,
    _hamming_distance,
)
from core.r2_sync import FakeS3Client, R2SyncManager


def _make_grid_image_bytes(
    flip_bits=(),
    size=(720, 640),
    fmt="JPEG",
    exif_orientation=None,
) -> bytes:
    """Create a 9x8 grid image where flipping tuple entries of (row, col) flips dHash bits predictably."""
    cell_w = size[0] // 9
    cell_h = size[1] // 8
    img = Image.new("RGB", size, (128, 128, 128))
    draw = ImageDraw.Draw(img)
    flip_set = set(flip_bits)

    for row in range(8):
        for col in range(9):
            # Baseline ramp rises monotonically left -> right except where flipped
            base_val = 30 + col * 24
            if (row, col) in flip_set:
                base_val = 250 if col % 2 == 0 else 5
            x0, y0 = col * cell_w, row * cell_h
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], fill=(base_val, base_val, base_val))

    buf = io.BytesIO()
    if exif_orientation is not None and fmt == "JPEG":
        exif = Image.Exif()
        exif[274] = exif_orientation  # Orientation tag
        img.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def _make_distinct_image_bytes(idx: int, size=(600, 400)) -> bytes:
    img = Image.new("RGB", size, (25, 45, 65))
    draw = ImageDraw.Draw(img)
    w = 30 + (idx % 6) * 20
    for x in range(0, size[0], w * 2):
        draw.rectangle(
            [x, 0, min(size[0], x + w), size[1]],
            fill=((idx * 53 + 20) % 255, (idx * 97 + 60) % 255, (idx * 139 + 10) % 255),
        )
    bx = (idx * 83) % 450
    by = (idx * 61) % 250
    draw.rectangle([bx, by, bx + 130, by + 130], fill=(245, 245, (idx * 41) % 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _build_two_stage_config() -> DatasetConfig:
    return DatasetConfig(
        id="orchard",
        name="Orchard",
        has_pipeline=True,
        stages={
            "stage1": StageConfig("stage1", "Leaf vs Non", "leaf", "non_leaf"),
            "stage2": StageConfig("stage2", "Healthy vs Blight", "blight", "healthy"),
        },
        subsets={
            "default": SubsetConfig("default", "Default Cohort"),
            "night": SubsetConfig("night", "Night Cohort"),
        },
    )


def test_exif_orientation_sha256_and_dhash_leakage_tiers(tmp_path):
    cfg = _build_two_stage_config()
    s3 = FakeS3Client()
    r2 = R2SyncManager(s3_client=s3, bucket="bkt", local_data_dir=str(tmp_path))
    dm = DatasetManager(base_data_dir=str(tmp_path), dataset_config=cfg, r2_sync=r2)

    # EXIF orientation=6 on a 720x640 landscape grid should transpose cleanly to 640x720 portrait
    exif_bytes = _make_grid_image_bytes(exif_orientation=6, fmt="JPEG")
    saved, errs = dm.save_uploaded_images(
        "stage1",
        "leaf",
        [("my__raw__exif.png", exif_bytes), ("other_leaf.jpg", _make_distinct_image_bytes(11))],
        quality=90,
        subset="default",
    )
    assert saved == 2
    assert errs == []

    # Verify clean filename sanitization stripped "__" inside stem and kept "<subset>__" prefix
    raw_files = sorted(os.listdir(os.path.join(dm.raw_dir, "stage1", "leaf")))
    assert all(f.startswith("default__") for f in raw_files)
    assert all(f.count("__") == 1 for f in raw_files)

    exif_raw_file = [f for f in raw_files if "my_raw_exif" in f][0]
    with Image.open(os.path.join(dm.raw_dir, "stage1", "leaf", exif_raw_file)) as saved_raw:
        assert saved_raw.size[1] > saved_raw.size[0]  # portrait after EXIF transpose

    # Seed opposite class so stage1 has complete test set after split
    dm.save_uploaded_images(
        "stage1",
        "non_leaf",
        [("non1.jpg", _make_distinct_image_bytes(12)), ("non2.jpg", _make_distinct_image_bytes(13))],
    )

    dm.process_and_split_dataset(test_ratio=0.5, seed=42, mode="expand_test", stage="stage1")
    manifest = dm.load_manifest()
    assert manifest["split_version"] == 1  # Initial v1 bootstrap stays 1

    # Pick one split test entry & one train entry to check sha256 placement
    test_entries = [e for e in manifest["entries"].values() if e["split"] == "test"]
    train_entries = [e for e in manifest["entries"].values() if e["split"] == "train"]
    assert all(e.get("sha256") for e in test_entries)
    assert all(e.get("dhash") for e in test_entries)
    assert all("sha256" not in e for e in train_entries)

    # Verify downsampled test_dataset preserves EXIF transpose
    for t_fname in os.listdir(os.path.join(dm.test_dir, "stage1", "leaf")):
        if "my_raw_exif" in t_fname:
            with Image.open(os.path.join(dm.test_dir, "stage1", "leaf", t_fname)) as t_img:
                assert t_img.size[1] > t_img.size[0]

    # Compare upload against known test entry by building a 1-bit & 3/4-bit variant of an uploaded test image
    target_key, target_entry = next(
        (k, e) for k, e in manifest["entries"].items() if e["split"] == "test" and k.startswith("stage1/leaf/")
    )
    target_raw_path = os.path.join(dm.raw_dir, target_key)
    with open(target_raw_path, "rb") as tf:
        exact_dup_bytes = tf.read()

    # Exact duplicate (SHA-256) blocked even when coach lowers dedup_hamming_threshold=2
    s_blocked, w_blocked = dm.save_uploaded_images(
        "stage1",
        "non_leaf",  # Cross-class & cross-stage/subset still blocked
        [("leak_exact.jpg", exact_dup_bytes)],
        subset="night",
        dedup_hamming_threshold=2,
    )
    assert s_blocked == 0
    assert len(w_blocked) == 1
    assert "leak_exact.jpg" in w_blocked[0] and target_key in w_blocked[0]

    # Upload an un-leaked grid baseline into stage2/blight -> make it part of test set
    grid_base = _make_grid_image_bytes(flip_bits=())
    dm.save_uploaded_images("stage2", "blight", [("grid_test.jpg", grid_base)], subset="default")
    dm.save_uploaded_images("stage2", "healthy", [("h1.jpg", _make_distinct_image_bytes(50))], subset="default")
    dm.process_and_split_dataset(test_ratio=1.0, seed=1, mode="expand_test", stage="stage2")

    m_after_s2 = dm.load_manifest()
    # Second stage bootstrap WITH existing test set elsewhere increments split_version to 2!
    assert m_after_s2["split_version"] == 2
    grid_test_key = next(k for k in m_after_s2["entries"] if "grid_test" in k and m_after_s2["entries"][k]["split"] == "test")
    grid_test_dhash = m_after_s2["entries"][grid_test_key]["dhash"]

    # Construct 1-bit near match (dist <= 2) and 3-bit/4-bit soft match (3 <= dist <= 4)
    cand_hard = None
    for row in range(8):
        cand_bytes = _make_grid_image_bytes(flip_bits=((row, 4),))
        with Image.open(io.BytesIO(cand_bytes)) as im:
            d = _hamming_distance(_compute_dhash(im), grid_test_dhash)
        if 1 <= d <= 2:
            cand_hard = cand_bytes
            break
    assert cand_hard is not None

    cand_soft = None
    for mask_bits in [
        ((0, 2), (2, 5), (4, 3)),
        ((0, 2), (2, 5)),
        ((1, 1), (3, 4), (5, 7)),
        ((0, 1), (2, 2), (4, 3), (6, 4)),
    ]:
        cand_bytes = _make_grid_image_bytes(flip_bits=mask_bits)
        with Image.open(io.BytesIO(cand_bytes)) as im:
            d = _hamming_distance(_compute_dhash(im), grid_test_dhash)
        if 3 <= d <= 4:
            cand_soft = cand_bytes
            break
    assert cand_soft is not None

    # Default threshold=4 skips both hard and soft matches
    s0, w0 = dm.save_uploaded_images(
        "stage1",
        "leaf",
        [("hard.jpg", cand_hard), ("soft.jpg", cand_soft)],
        subset="default",
        dedup_hamming_threshold=4,
    )
    assert s0 == 0
    assert len(w0) == 2

    # Coach override threshold=2 allows soft match (3-4), STILL blocks hard match (<=2)
    s_override, w_override = dm.save_uploaded_images(
        "stage1",
        "leaf",
        [("hard.jpg", cand_hard), ("soft.jpg", cand_soft)],
        subset="default",
        dedup_hamming_threshold=2,
    )
    assert s_override == 1
    assert len(w_override) == 1
    assert "hard.jpg" in w_override[0]

    # Verify coach-overridden near-match splits cleanly without split-time exclusion
    split_res = dm.process_and_split_dataset(test_ratio=0.0, seed=42, mode="train_only", stage="stage1")
    assert split_res["stage1"]["new_train_count"] == 1


def test_legacy_manifest_migration_backfill_and_zero_write_reads(tmp_path):
    cfg = _build_two_stage_config()
    s3 = FakeS3Client()
    r2 = R2SyncManager(s3_client=s3, bucket="bkt", local_data_dir=str(tmp_path))
    dm = DatasetManager(base_data_dir=str(tmp_path), dataset_config=cfg, r2_sync=r2)

    # Create legacy test JPEG in test_dir (using PNG stem in assignments to check .jpg stem mapping) and raw train file
    raw_train_path = os.path.join(dm.raw_dir, "stage1", "leaf", "old_train.png")
    test_jpg_path = os.path.join(dm.test_dir, "stage1", "leaf", "old_test.jpg")
    Image.open(io.BytesIO(_make_distinct_image_bytes(1))).save(raw_train_path)
    test_bytes = _make_distinct_image_bytes(2)
    Image.open(io.BytesIO(test_bytes)).save(test_jpg_path)

    legacy_manifest = {
        "split_version": 3,
        "assignments": {
            "stage1/leaf/old_train.png": "train",
            "stage1/leaf/old_test.png": "test",
            "stage1/non_leaf/missing_file.jpg": "test",
        },
    }
    os.makedirs(os.path.dirname(dm.manifest_path), exist_ok=True)
    with open(dm.manifest_path, "w", encoding="utf-8") as f:
        json.dump(legacy_manifest, f)

    puts_before = s3.put_count
    raw_text_before = open(dm.manifest_path, "r", encoding="utf-8").read()

    loaded = dm.load_manifest()
    assert loaded["split_version"] == 3
    assert loaded["train_versions"] == {"stage1": {"default": 1}}
    assert loaded["entries"]["stage1/leaf/old_train.png"]["subset"] == "default"
    assert loaded["entries"]["stage1/leaf/old_train.png"]["train_version"] == 1
    assert loaded["entries"]["stage1/leaf/old_train.png"]["dhash"] is not None
    assert loaded["entries"]["stage1/leaf/old_test.png"]["train_version"] is None
    assert loaded["entries"]["stage1/leaf/old_test.png"]["dhash"] is not None
    assert loaded["entries"]["stage1/leaf/old_test.png"].get("sha256") is None
    assert loaded["entries"]["stage1/non_leaf/missing_file.jpg"]["dhash"] is None

    # load_manifest MUST write zero disk/R2 updates
    assert open(dm.manifest_path, "r", encoding="utf-8").read() == raw_text_before
    assert s3.put_count == puts_before

    # Upload duplicate matching backfilled old_test dHash -> blocked without manifest rewrite
    saved, warnings = dm.save_uploaded_images("stage1", "leaf", [("reupload.jpg", test_bytes)])
    assert saved == 0
    assert len(warnings) == 1
    assert open(dm.manifest_path, "r", encoding="utf-8").read() == raw_text_before


def test_subset_splitting_gating_empty_delta_and_blended_packs(tmp_path):
    cfg = _build_two_stage_config()
    s3 = FakeS3Client()
    r2 = R2SyncManager(s3_client=s3, bucket="bkt", local_data_dir=str(tmp_path / "host"))
    dm = DatasetManager(base_data_dir=str(tmp_path / "host"), dataset_config=cfg, r2_sync=r2)

    # stage1 has test images only in 'leaf', missing 'non_leaf' -> has_test_set("stage1") is False
    dm.save_uploaded_images("stage1", "leaf", [("l1.jpg", _make_distinct_image_bytes(101))], subset="default")
    assert dm.has_test_set("stage1") is False
    with pytest.raises(ValueError):
        dm.process_and_split_dataset(mode="train_only", stage="stage1")

    # Even with only 1 image in 'non_leaf', empty-test class fallback enforces n_test >= 1
    dm.save_uploaded_images("stage1", "non_leaf", [("nl1.jpg", _make_distinct_image_bytes(102))], subset="default")
    assert dm.has_test_set("stage1") is False
    res_boot = dm.process_and_split_dataset(test_ratio=0.1, seed=42, mode="expand_test", stage="stage1")
    assert res_boot["stage1"]["test"] == 2
    assert res_boot["stage1"]["new_train_count"] == 0
    assert dm.has_test_set("stage1") is True
    assert dm.has_test_set(None) is False  # stage2 still empty!

    # Empty delta-pack skip: 0 train images added -> train_versions stays empty, no delta zip written
    assert dm.get_subset_train_versions("stage1") == {}
    assert not any("__default_" in f for f in os.listdir(dm.packs_dir))

    # Upload cohort "night" and "default" images, then split ONLY subset="night"
    dm.save_uploaded_images(
        "stage1",
        "leaf",
        [("n_l1.jpg", _make_distinct_image_bytes(110)), ("n_l2.jpg", _make_distinct_image_bytes(111))],
        subset="night",
    )
    dm.save_uploaded_images(
        "stage1",
        "leaf",
        [("d_l1.jpg", _make_distinct_image_bytes(120))],
        subset="default",
    )
    res_night = dm.process_and_split_dataset(mode="train_only", stage="stage1", subset="night")
    assert res_night["stage1"]["new_train_count"] == 2
    manifest_after_night = dm.load_manifest()
    # default image stayed unassigned in raw/
    assert not any("d_l1" in k for k in manifest_after_night["entries"])
    assert dm.get_subset_train_versions("stage1") == {"night": 1}

    # Now assign remaining "default" v1 image
    dm.process_and_split_dataset(mode="train_only", stage="stage1", subset="default")
    assert dm.get_subset_train_versions("stage1") == {"night": 1, "default": 1}

    # Add a default@v2 image too
    dm.save_uploaded_images(
        "stage1",
        "non_leaf",
        [("d_nl2.jpg", _make_distinct_image_bytes(130))],
        subset="default",
    )
    dm.process_and_split_dataset(mode="train_only", stage="stage1", subset="default")
    assert dm.get_subset_train_versions("stage1") == {"night": 1, "default": 2}

    # Preview makes zero S3 get_object calls
    gets_before = s3.get_count
    preview = dm.get_blended_pack_preview("stage1", {"default": 1, "night": 1})
    assert s3.get_count == gets_before
    assert preview["total_images"] == 3
    assert preview["subsets"]["default"]["count"] == 1
    assert preview["subsets"]["night"]["count"] == 2
    assert preview["subsets"]["default"]["classes"]["leaf"] == 1
    assert preview["subsets"]["default"]["classes"]["non_leaf"] == 0

    # Simulate legacy default@v1 missing delta pack stage1__default_v1.zip while v2 delta pack exists!
    os.remove(os.path.join(dm.packs_dir, "stage1__default_v1.zip"))
    s3.objects.pop("datasets/orchard/training_packs/stage1__default_v1.zip", None)

    # Blend default@v2 + night@v1: pulls v1 from stage1_train.zip (filtered to train_version==1 only!)
    # and v2 from stage1__default_v2.zip -> ZERO duplicates, exact 4 train images!
    blend_bytes, mix_label = dm.build_blended_training_pack("stage1", {"default": 2, "night": 1})
    assert mix_label == "default@v2 + night@v1"
    with zipfile.ZipFile(io.BytesIO(blend_bytes), "r") as bz:
        names = bz.namelist()
        assert len(names) == 4
        assert len(set(names)) == 4

    # Requesting strictly default@v1 MUST NOT leak default@v2 images from cumulative stage1_train.zip
    v1_only_bytes, v1_label = dm.build_blended_training_pack("stage1", {"default": 1})
    assert v1_label == "default@v1"
    with zipfile.ZipFile(io.BytesIO(v1_only_bytes), "r") as v1z:
        assert len(v1z.namelist()) == 1
        assert v1z.namelist()[0].startswith("leaf/")

    # Offline (r2_sync=None) works purely from local training_packs/
    dm_offline = DatasetManager(base_data_dir=str(tmp_path / "host"), dataset_config=cfg, r2_sync=None)
    off_bytes, _ = dm_offline.build_blended_training_pack("stage1", {"night": 1})
    with zipfile.ZipFile(io.BytesIO(off_bytes), "r") as oz:
        assert len(oz.namelist()) == 2
