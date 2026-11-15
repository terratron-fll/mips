import hashlib
import io
import json
import os
import random
import re
import tempfile
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Set, Tuple
from PIL import Image, ImageOps

from core.dataset_config import DatasetConfig, DatasetRegistry
from core.r2_sync import R2SyncManager


def _compute_sha256(data_bytes: bytes) -> str:
    """Return lowercase hex SHA-256 digest of raw image bytes."""
    return hashlib.sha256(data_bytes).hexdigest()


def _compute_dhash(pil_img: Image.Image) -> str:
    """Compute 64-bit difference hash (16-char zero-padded hex) after EXIF orientation."""
    oriented = ImageOps.exif_transpose(pil_img)
    gray = oriented.convert("RGB").convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(8):
        row_start = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[row_start + col + 1] > pixels[row_start + col] else 0)
    return f"{bits:016x}"


def _hamming_distance(hex_a: str, hex_b: str) -> int:
    """Return Hamming bit distance between two hex dHash strings."""
    return bin(int(hex_a, 16) ^ int(hex_b, 16)).count("1")


class DatasetManager:
    """Manages raw intake, downsampling, train/test splitting, and zip packaging."""

    STAGES: Dict[str, List[str]] = {
        "intro": ["cat", "not_cat"],
        "stage1": ["plant", "not_plant"],
        "stage2": ["invasive", "non_invasive"],
    }

    @staticmethod
    def _stages_from_config(cfg: Optional[DatasetConfig]) -> Dict[str, List[str]]:
        if cfg is None:
            return dict(DatasetManager.STAGES)
        return {sid: scfg.classes for sid, scfg in cfg.stages.items()}

    def __init__(
        self,
        base_data_dir: str = "data",
        dataset_config: Optional[DatasetConfig] = None,
        r2_sync: Optional[R2SyncManager] = None,
    ) -> None:
        self.base_data_dir = base_data_dir
        self.dataset_config = dataset_config
        self.r2_sync = r2_sync
        if dataset_config is not None:
            self.dataset_root = os.path.join(base_data_dir, "datasets", dataset_config.id)
        else:
            self.dataset_root = base_data_dir
        self.stages: Dict[str, List[str]] = self._stages_from_config(dataset_config)

        self.raw_dir = os.path.join(self.dataset_root, "raw")
        self.test_dir = os.path.join(self.dataset_root, "test_dataset")
        self.train_dir = os.path.join(self.dataset_root, "train_dataset")
        self.packs_dir = os.path.join(self.dataset_root, "training_packs")
        self.manifest_path = os.path.join(self.dataset_root, "split_manifest.json")
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for stage, classes in self.stages.items():
            for cls in classes:
                os.makedirs(os.path.join(self.raw_dir, stage, cls), exist_ok=True)
                os.makedirs(os.path.join(self.test_dir, stage, cls), exist_ok=True)
                os.makedirs(os.path.join(self.train_dir, stage, cls), exist_ok=True)
        os.makedirs(self.packs_dir, exist_ok=True)

    def get_dataset_stats(self) -> Dict[str, Dict[str, int]]:
        stats: Dict[str, Dict[str, int]] = {}
        for stage, classes in self.stages.items():
            stats[stage] = {}
            for cls in classes:
                folder = os.path.join(self.raw_dir, stage, cls)
                if os.path.exists(folder):
                    files = [
                        f
                        for f in os.listdir(folder)
                        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                    ]
                    stats[stage][cls] = len(files)
                else:
                    stats[stage][cls] = 0
        return stats

    def downsample_and_save_image(
        self, src_path: str, dest_path: str, max_size: int = 448, quality: int = 85
    ) -> bool:
        try:
            with Image.open(src_path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                img.save(dest_path, "JPEG", quality=quality, optimize=True)
            return True
        except Exception:
            return False

    @staticmethod
    def _parse_raw_subset(fname: str) -> str:
        """Extract validated <subset> prefix from '<subset>__<uuid8>_<name>.jpg', else 'default'."""
        if "__" in fname:
            prefix, _ = fname.split("__", 1)
            if DatasetRegistry.validate_subset_slug(prefix):
                return prefix
        return "default"

    def _dhash_from_disk(self, path: str) -> Optional[str]:
        if not os.path.isfile(path):
            return None
        try:
            with Image.open(path) as img:
                return _compute_dhash(img)
        except Exception:
            return None

    def load_manifest(self) -> Dict[str, Any]:
        """Load split_manifest.json with legacy migration and zero-write in-memory dHash backfill."""
        empty_manifest: Dict[str, Any] = {
            "split_version": 1,
            "train_versions": {},
            "entries": {},
            "assignments": {},
        }
        if not os.path.exists(self.manifest_path):
            return empty_manifest

        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, ValueError, TypeError, OSError):
            return empty_manifest

        if not isinstance(data, dict):
            return empty_manifest

        split_version = int(data.get("split_version", 1))
        raw_train_versions = data.get("train_versions")
        train_versions: Dict[str, Dict[str, int]] = {}
        if isinstance(raw_train_versions, dict):
            for st, subs in raw_train_versions.items():
                if isinstance(subs, dict):
                    train_versions[str(st)] = {str(sub): int(ver) for sub, ver in subs.items()}

        raw_entries = data.get("entries")
        raw_assignments = data.get("assignments") or {}
        entries: Dict[str, Dict[str, Any]] = {}

        if isinstance(raw_entries, dict):
            for key, raw_entry in raw_entries.items():
                if not isinstance(raw_entry, dict):
                    continue
                split_val = raw_entry.get("split")
                if split_val not in ("train", "test"):
                    continue
                subset_val = str(raw_entry.get("subset") or "default")
                entry: Dict[str, Any] = {
                    "split": split_val,
                    "subset": subset_val,
                    "train_version": (
                        int(raw_entry.get("train_version") or 1)
                        if split_val == "train"
                        else None
                    ),
                    "dhash": raw_entry.get("dhash"),
                }
                if split_val == "test" and raw_entry.get("sha256"):
                    entry["sha256"] = str(raw_entry["sha256"])
                entries[str(key)] = entry
        elif isinstance(raw_assignments, dict):
            for key, split_val in raw_assignments.items():
                if split_val not in ("train", "test"):
                    continue
                parts = str(key).split("/", 2)
                if len(parts) != 3:
                    continue
                stage_key, _, _ = parts
                if split_val == "train":
                    entries[str(key)] = {
                        "split": "train",
                        "subset": "default",
                        "train_version": 1,
                        "dhash": None,
                    }
                    stage_tv = train_versions.setdefault(stage_key, {})
                    if int(stage_tv.get("default", 0)) < 1:
                        stage_tv["default"] = 1
                else:
                    entries[str(key)] = {
                        "split": "test",
                        "subset": "default",
                        "train_version": None,
                        "dhash": None,
                    }

        # Lazy in-memory dHash backfill for legacy or manually edited entries
        for key, entry in entries.items():
            if entry.get("dhash") is not None:
                continue
            parts = key.split("/", 2)
            if len(parts) != 3:
                continue
            stage_key, cls, fname = parts
            if entry["split"] == "test":
                img_path = os.path.join(self.test_dir, stage_key, cls, os.path.splitext(fname)[0] + ".jpg")
            else:
                img_path = os.path.join(self.raw_dir, stage_key, cls, fname)
            entry["dhash"] = self._dhash_from_disk(img_path)

        assignments: Dict[str, str] = {key: entry["split"] for key, entry in entries.items()}
        return {
            "split_version": split_version,
            "train_versions": train_versions,
            "entries": entries,
            "assignments": assignments,
        }

    def _load_manifest(self) -> Dict[str, Any]:
        return self.load_manifest()

    def get_subset_train_versions(self, stage: str) -> Dict[str, int]:
        """Return {subset_id: latest_version} for a stage from split_manifest.json."""
        manifest = self.load_manifest()
        return {
            str(sid): int(ver)
            for sid, ver in manifest.get("train_versions", {}).get(stage, {}).items()
        }

    def has_test_set(self, stage: Optional[str] = None) -> bool:
        """Return True iff every configured class in stage (or all stages) has test coverage."""
        if stage is not None and stage not in self.stages:
            raise ValueError(f"Unknown stage: {stage}")
        target_stages = {stage: self.stages[stage]} if stage is not None else self.stages
        manifest = self.load_manifest()
        entries = manifest.get("entries", {})
        return self._has_test_set_from_entries(entries, target_stages)

    def _has_test_set_from_entries(
        self, entries: Dict[str, Dict[str, Any]], target_stages: Dict[str, List[str]]
    ) -> bool:
        for stage_s, classes in target_stages.items():
            if not classes:
                return False
            for cls in classes:
                prefix = f"{stage_s}/{cls}/"
                has_manifest_test = any(
                    k.startswith(prefix) and e.get("split") == "test"
                    for k, e in entries.items()
                )
                if has_manifest_test:
                    continue
                t_dir = os.path.join(self.test_dir, stage_s, cls)
                has_disk_test = os.path.isdir(t_dir) and any(
                    f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                    and os.path.isfile(os.path.join(t_dir, f))
                    for f in os.listdir(t_dir)
                )
                if not has_disk_test:
                    return False
        return True

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.manifest_path), exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    def get_split_version(self) -> int:
        return int(self.load_manifest()["split_version"])

    def process_and_split_dataset(
        self,
        test_ratio: float = 0.30,
        seed: int = 42,
        mode: str = "expand_test",
        stage: Optional[str] = None,
        subset: Optional[str] = None,
    ) -> Dict[str, Dict[str, int]]:
        if mode not in ("expand_test", "train_only"):
            raise ValueError(f"Invalid split mode '{mode}'. Expected 'expand_test' or 'train_only'.")

        if self.dataset_config is not None and self.r2_sync and self.r2_sync.is_configured():
            ds_id = self.dataset_config.id
            cfg_path = os.path.join(self.dataset_root, "config.json")
            self.r2_sync.pull_file(f"datasets/{ds_id}/config.json", cfg_path)
            if os.path.exists(cfg_path):
                try:
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        reloaded_cfg = DatasetConfig.from_dict(json.load(f))
                    self.dataset_config = reloaded_cfg
                    self.stages = self._stages_from_config(reloaded_cfg)
                    self._ensure_dirs()
                except Exception:
                    pass
            self.r2_sync.pull_file(f"datasets/{ds_id}/split_manifest.json", self.manifest_path)

        if stage is not None and stage not in self.stages:
            raise ValueError(f"Unknown stage: {stage}")
        if subset is not None:
            if not DatasetRegistry.validate_subset_slug(subset):
                raise ValueError(f"Invalid subset slug '{subset}'.")
            if self.dataset_config is not None and subset not in self.dataset_config.subsets:
                raise ValueError(f"Unknown subset '{subset}' for dataset '{self.dataset_config.id}'.")

        if self.dataset_config is not None and self.r2_sync and self.r2_sync.is_configured():
            self.r2_sync.pull_dataset_prefix(self.dataset_config.id, "raw")

        manifest = self.load_manifest()
        entries: Dict[str, Dict[str, Any]] = manifest["entries"]
        assignments: Dict[str, str] = manifest["assignments"]
        train_versions: Dict[str, Dict[str, int]] = manifest["train_versions"]
        split_version = int(manifest["split_version"])

        target_stages = {stage: self.stages[stage]} if stage is not None else dict(self.stages)

        # Gate train_only: forbid if any target stage with unassigned raw files lacks test coverage
        if mode == "train_only":
            for stage_s, classes in target_stages.items():
                has_unassigned = False
                for cls in classes:
                    raw_folder = os.path.join(self.raw_dir, stage_s, cls)
                    if not os.path.exists(raw_folder):
                        continue
                    for fname in os.listdir(raw_folder):
                        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                            continue
                        key = f"{stage_s}/{cls}/{fname}"
                        if key in entries:
                            continue
                        file_subset = self._parse_raw_subset(fname)
                        if subset is None or file_subset == subset:
                            has_unassigned = True
                            break
                    if has_unassigned:
                        break
                if has_unassigned and not self._has_test_set_from_entries(entries, {stage_s: classes}):
                    raise ValueError(
                        f"Cannot run 'train_only' on stage '{stage_s}' before it has a complete test set."
                    )

        had_existing_test = any(e.get("split") == "test" for e in entries.values())

        summary: Dict[str, Dict[str, int]] = {}
        new_test_paths: List[Tuple[str, str]] = []
        packs_to_push: List[Tuple[str, str]] = []

        for stage_s, classes in target_stages.items():
            summary[stage_s] = {
                "train": 0,
                "test": 0,
                "new_test_count": 0,
                "new_train_count": 0,
            }
            new_train_by_subset: Dict[str, List[Tuple[str, str, str, str, Optional[str]]]] = {}

            for cls in classes:
                t_dir = os.path.join(self.test_dir, stage_s, cls)
                tr_dir = os.path.join(self.train_dir, stage_s, cls)
                os.makedirs(t_dir, exist_ok=True)
                os.makedirs(tr_dir, exist_ok=True)

                raw_folder = os.path.join(self.raw_dir, stage_s, cls)
                if not os.path.exists(raw_folder):
                    continue

                images = sorted(
                    f
                    for f in os.listdir(raw_folder)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                )

                # Separate already-assigned images from newly added images
                unassigned: List[str] = []
                for fname in images:
                    key = f"{stage_s}/{cls}/{fname}"
                    existing_entry = entries.get(key)
                    base_name = os.path.splitext(fname)[0] + ".jpg"
                    src = os.path.join(raw_folder, fname)
                    if existing_entry is not None:
                        existing_split = existing_entry["split"]
                        if existing_split == "test":
                            dest = os.path.join(t_dir, base_name)
                            if os.path.exists(dest) or self.downsample_and_save_image(src, dest):
                                summary[stage_s]["test"] += 1
                        elif existing_split == "train":
                            dest = os.path.join(tr_dir, base_name)
                            if os.path.exists(dest) or self.downsample_and_save_image(src, dest):
                                summary[stage_s]["train"] += 1
                    else:
                        file_subset = self._parse_raw_subset(fname)
                        if subset is None or file_subset == subset:
                            unassigned.append(fname)

                if unassigned:
                    rng = random.Random(seed)
                    rng.shuffle(unassigned)
                    existing_test_count = sum(
                        1
                        for k, e in entries.items()
                        if k.startswith(f"{stage_s}/{cls}/") and e.get("split") == "test"
                    )
                    if mode == "train_only":
                        test_images: List[str] = []
                        train_images: List[str] = unassigned
                    else:
                        n_new = len(unassigned)
                        if existing_test_count == 0 and n_new > 0:
                            n_test = max(1, int(round(n_new * test_ratio)))
                        else:
                            n_test = int(round(n_new * test_ratio))
                        test_images = unassigned[:n_test]
                        train_images = unassigned[n_test:]

                    for fname in test_images:
                        key = f"{stage_s}/{cls}/{fname}"
                        base_name = os.path.splitext(fname)[0] + ".jpg"
                        src = os.path.join(raw_folder, fname)
                        dest = os.path.join(t_dir, base_name)
                        try:
                            with open(src, "rb") as rf:
                                raw_bytes = rf.read()
                            img_sha256 = _compute_sha256(raw_bytes)
                            with Image.open(io.BytesIO(raw_bytes)) as raw_img:
                                oriented = ImageOps.exif_transpose(raw_img).convert("RGB")
                                img_dhash = _compute_dhash(oriented)
                        except Exception:
                            img_sha256 = None
                            img_dhash = None

                        if self.downsample_and_save_image(src, dest):
                            file_subset = self._parse_raw_subset(fname)
                            test_entry: Dict[str, Any] = {
                                "split": "test",
                                "subset": file_subset,
                                "train_version": None,
                                "dhash": img_dhash,
                            }
                            if img_sha256 is not None:
                                test_entry["sha256"] = img_sha256
                            entries[key] = test_entry
                            assignments[key] = "test"
                            summary[stage_s]["test"] += 1
                            summary[stage_s]["new_test_count"] += 1
                            new_test_paths.append((f"{stage_s}/{cls}/{base_name}", dest))

                    for fname in train_images:
                        key = f"{stage_s}/{cls}/{fname}"
                        base_name = os.path.splitext(fname)[0] + ".jpg"
                        src = os.path.join(raw_folder, fname)
                        dest = os.path.join(tr_dir, base_name)
                        img_dhash = self._dhash_from_disk(src)
                        if self.downsample_and_save_image(src, dest):
                            file_subset = self._parse_raw_subset(fname)
                            new_train_by_subset.setdefault(file_subset, []).append(
                                (key, cls, base_name, dest, img_dhash)
                            )

            # Bump train_versions and write delta packs only for subsets that received >= 1 train image
            stage_added_train = False
            for sub_id, items in sorted(new_train_by_subset.items()):
                if not items:
                    continue
                stage_added_train = True
                prev_ver = int(train_versions.get(stage_s, {}).get(sub_id, 0))
                new_ver = prev_ver + 1
                train_versions.setdefault(stage_s, {})[sub_id] = new_ver
                os.makedirs(self.packs_dir, exist_ok=True)
                delta_name = f"{stage_s}__{sub_id}_v{new_ver}.zip"
                delta_path = os.path.join(self.packs_dir, delta_name)
                with zipfile.ZipFile(delta_path, "w", zipfile.ZIP_DEFLATED) as dz:
                    for key, cls, base_name, dest, img_dhash in sorted(items, key=lambda x: (x[1], x[2])):
                        entries[key] = {
                            "split": "train",
                            "subset": sub_id,
                            "train_version": new_ver,
                            "dhash": img_dhash,
                        }
                        assignments[key] = "train"
                        summary[stage_s]["train"] += 1
                        summary[stage_s]["new_train_count"] += 1
                        if os.path.isfile(dest):
                            dz.write(dest, f"{cls}/{base_name}")
                packs_to_push.append((delta_name, delta_path))

            cumul_name = f"{stage_s}_train.zip"
            cumul_path = os.path.join(self.packs_dir, cumul_name)
            if stage_added_train or not os.path.exists(cumul_path):
                self._build_cumulative_stage_pack(stage_s, classes, cumul_path)
                packs_to_push.append((cumul_name, cumul_path))

        total_new_test = sum(s["new_test_count"] for s in summary.values())
        if had_existing_test and total_new_test > 0:
            split_version += 1

        self._save_manifest(
            {
                "split_version": split_version,
                "train_versions": train_versions,
                "entries": entries,
                "assignments": assignments,
            }
        )

        if self.dataset_config is not None:
            self.dataset_config.split_version = split_version
            cfg_path = os.path.join(self.dataset_root, "config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump(self.dataset_config.to_dict(), f, indent=2)

            if self.r2_sync and self.r2_sync.is_configured():
                ds_id = self.dataset_config.id
                for rel_key, dest in new_test_paths:
                    self.r2_sync.push_file(f"datasets/{ds_id}/test_dataset/{rel_key}", dest)
                for pack_name, pack_path in packs_to_push:
                    self.r2_sync.push_file(f"datasets/{ds_id}/training_packs/{pack_name}", pack_path)
                self.r2_sync.push_file(f"datasets/{ds_id}/split_manifest.json", self.manifest_path)
                if os.path.exists(cfg_path):
                    self.r2_sync.push_file(f"datasets/{ds_id}/config.json", cfg_path)

        return summary

    def save_uploaded_images(
        self,
        stage: str,
        cls: str,
        files: List[Tuple[str, bytes]],
        max_size: int = 896,
        quality: int = 90,
        subset: str = "default",
        dedup_hamming_threshold: int = 4,
    ) -> Tuple[int, List[str]]:
        """Validate, orient, check test-leakage hashes, and save uploads into raw/<stage>/<cls>."""
        if stage not in self.stages:
            raise ValueError(f"Unknown stage: {stage}")
        if cls not in self.stages[stage]:
            raise ValueError(f"Invalid class '{cls}' for stage '{stage}'")
        if not DatasetRegistry.validate_subset_slug(subset):
            raise ValueError(f"Invalid subset slug '{subset}'.")
        if self.dataset_config is not None and subset not in self.dataset_config.subsets:
            raise ValueError(f"Unknown subset '{subset}' for dataset '{self.dataset_config.id}'.")

        if self.dataset_config is not None and self.r2_sync and self.r2_sync.is_configured():
            self.r2_sync.pull_file(
                f"datasets/{self.dataset_config.id}/split_manifest.json",
                self.manifest_path,
            )

        manifest = self.load_manifest()
        test_entries = [
            (key, entry)
            for key, entry in manifest.get("entries", {}).items()
            if entry.get("split") == "test"
        ]

        dest_dir = os.path.join(self.raw_dir, stage, cls)
        os.makedirs(dest_dir, exist_ok=True)

        saved_count = 0
        errors: List[str] = []

        for orig_name, data in files:
            safe_base = os.path.basename(orig_name or "upload.jpg")
            stem = re.sub(r"[^A-Za-z0-9_-]", "_", os.path.splitext(safe_base)[0]).strip("_")
            stem = re.sub(r"_+", "_", stem).strip("_") or "image"
            fname = f"{subset}__{uuid.uuid4().hex[:8]}_{stem}.jpg"
            dest_path = os.path.join(dest_dir, fname)

            try:
                with Image.open(io.BytesIO(data)) as img:
                    oriented = ImageOps.exif_transpose(img).convert("RGB")
                    oriented.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    oriented.save(buf, "JPEG", quality=quality, optimize=True)
                    jpeg_bytes = buf.getvalue()
                    img_sha256 = _compute_sha256(jpeg_bytes)
                    img_dhash = _compute_dhash(oriented)

                sha_match_key: Optional[str] = None
                best_dist: Optional[int] = None
                best_key: Optional[str] = None

                for test_key, test_entry in test_entries:
                    t_sha = test_entry.get("sha256")
                    if t_sha and img_sha256 == t_sha:
                        sha_match_key = test_key
                        break
                    t_dhash = test_entry.get("dhash")
                    if isinstance(t_dhash, str) and len(t_dhash) == 16:
                        dist = _hamming_distance(img_dhash, t_dhash)
                        if best_dist is None or dist < best_dist:
                            best_dist = dist
                            best_key = test_key

                if sha_match_key is not None:
                    errors.append(
                        f"Blocked duplicate '{safe_base}': exact SHA-256 match with test image '{sha_match_key}'."
                    )
                    continue
                if best_dist is not None and best_dist <= 2:
                    errors.append(
                        f"Blocked duplicate '{safe_base}': near-identical dHash (distance {best_dist}) to test image '{best_key}'."
                    )
                    continue
                if best_dist is not None and best_dist <= dedup_hamming_threshold:
                    errors.append(
                        f"Skipped near-duplicate '{safe_base}': dHash distance {best_dist} <= {dedup_hamming_threshold} to test image '{best_key}' (coach override allowed)."
                    )
                    continue

                with open(dest_path, "wb") as out_f:
                    out_f.write(jpeg_bytes)
                saved_count += 1
                if self.dataset_config is not None and self.r2_sync and self.r2_sync.is_configured():
                    self.r2_sync.push_file(
                        f"datasets/{self.dataset_config.id}/raw/{stage}/{cls}/{fname}",
                        dest_path,
                    )
            except Exception as exc:
                errors.append(f"{safe_base}: {exc}")

        return saved_count, errors

    def _build_cumulative_stage_pack(
        self, stage: str, classes: List[str], zip_filename: str
    ) -> None:
        os.makedirs(os.path.dirname(zip_filename), exist_ok=True)
        with zipfile.ZipFile(zip_filename, "w", zipfile.ZIP_DEFLATED) as z:
            for cls in classes:
                folder = os.path.join(self.train_dir, stage, cls)
                if os.path.exists(folder):
                    for fname in sorted(os.listdir(folder)):
                        fpath = os.path.join(folder, fname)
                        if os.path.isfile(fpath):
                            z.write(fpath, f"{cls}/{fname}")

    def create_student_training_packs(self) -> Dict[str, str]:
        pack_paths: Dict[str, str] = {}
        os.makedirs(self.packs_dir, exist_ok=True)
        for stage, classes in self.stages.items():
            zip_filename = os.path.join(self.packs_dir, f"{stage}_train.zip")
            self._build_cumulative_stage_pack(stage, classes, zip_filename)
            pack_paths[stage] = zip_filename
            if self.dataset_config is not None and self.r2_sync and self.r2_sync.is_configured():
                self.r2_sync.push_file(
                    f"datasets/{self.dataset_config.id}/training_packs/{stage}_train.zip",
                    zip_filename,
                )
        return pack_paths

    def get_blended_pack_preview(
        self, stage: str, subset_versions: Dict[str, int]
    ) -> Dict[str, Any]:
        """Compute local Cohort Balance Preview from split_manifest.json without downloading .zip packs."""
        if stage not in self.stages:
            raise ValueError(f"Unknown stage: {stage}")
        active = {
            str(sid): int(ver)
            for sid, ver in subset_versions.items()
            if int(ver) > 0
        }
        classes = self.stages[stage]
        subsets_summary: Dict[str, Dict[str, Any]] = {
            sid: {
                "version": ver,
                "count": 0,
                "share_pct": 0.0,
                "classes": {cls: 0 for cls in classes},
            }
            for sid, ver in active.items()
        }
        manifest = self.load_manifest()
        entries = manifest.get("entries", {})
        total_images = 0

        for key, entry in entries.items():
            if entry.get("split") != "train":
                continue
            parts = key.split("/", 2)
            if len(parts) != 3:
                continue
            entry_stage, entry_cls, _ = parts
            if entry_stage != stage:
                continue
            sid = str(entry.get("subset") or "default")
            ver = int(entry.get("train_version") or 1)
            if sid in active and ver <= active[sid]:
                sub_info = subsets_summary[sid]
                sub_info["count"] += 1
                sub_info["classes"][entry_cls] = sub_info["classes"].get(entry_cls, 0) + 1
                total_images += 1

        for sub_info in subsets_summary.values():
            sub_info["share_pct"] = (
                round(sub_info["count"] / total_images * 100.0, 1) if total_images > 0 else 0.0
            )

        return {
            "stage": stage,
            "total_images": total_images,
            "subsets": subsets_summary,
        }

    def build_blended_training_pack(
        self, stage: str, subset_versions: Dict[str, int]
    ) -> Tuple[bytes, str]:
        """Assemble a blended training zip from cumulative cohort delta packs up to requested versions."""
        if stage not in self.stages:
            raise ValueError(f"Unknown stage: {stage}")
        active = {
            str(sid): int(ver)
            for sid, ver in subset_versions.items()
            if int(ver) > 0
        }
        if not active:
            raise ValueError("Select at least one cohort version > 0 to build a blended training pack.")

        seen_arcnames: Set[str] = set()
        fallback_default_versions: Set[int] = set()
        os.makedirs(self.packs_dir, exist_ok=True)

        with tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024) as spooled:
            with zipfile.ZipFile(spooled, "w", zipfile.ZIP_DEFLATED) as out_zip:
                for sid, target_ver in sorted(active.items()):
                    for ver in range(1, target_ver + 1):
                        pack_filename = f"{stage}__{sid}_v{ver}.zip"
                        local_pack = os.path.join(self.packs_dir, pack_filename)
                        if (
                            not os.path.exists(local_pack)
                            and self.dataset_config is not None
                            and self.r2_sync is not None
                            and self.r2_sync.is_configured()
                        ):
                            self.r2_sync.ensure_training_pack_local(
                                self.dataset_config.id, stage, pack_filename=pack_filename
                            )

                        if os.path.exists(local_pack):
                            with zipfile.ZipFile(local_pack, "r") as src_zip:
                                for info in src_zip.infolist():
                                    if info.is_dir():
                                        continue
                                    arcname = info.filename.replace("\\", "/").lstrip("/")
                                    if not arcname or arcname in seen_arcnames:
                                        continue
                                    seen_arcnames.add(arcname)
                                    out_zip.writestr(arcname, src_zip.read(info.filename))
                        elif sid == "default":
                            fallback_default_versions.add(ver)

                if fallback_default_versions:
                    legacy_filename = f"{stage}_train.zip"
                    local_legacy = os.path.join(self.packs_dir, legacy_filename)
                    if (
                        not os.path.exists(local_legacy)
                        and self.dataset_config is not None
                        and self.r2_sync is not None
                        and self.r2_sync.is_configured()
                    ):
                        self.r2_sync.ensure_training_pack_local(
                            self.dataset_config.id, stage, pack_filename=legacy_filename
                        )
                    if os.path.exists(local_legacy):
                        manifest = self.load_manifest()
                        allowed_stems: Set[Tuple[str, str]] = set()
                        for key, entry in manifest.get("entries", {}).items():
                            if entry.get("split") != "train":
                                continue
                            parts = key.split("/", 2)
                            if len(parts) != 3:
                                continue
                            e_stage, e_cls, e_fname = parts
                            if (
                                e_stage == stage
                                and str(entry.get("subset") or "default") == "default"
                                and int(entry.get("train_version") or 1) in fallback_default_versions
                            ):
                                allowed_stems.add((e_cls, os.path.splitext(e_fname)[0]))

                        with zipfile.ZipFile(local_legacy, "r") as legacy_zip:
                            for info in legacy_zip.infolist():
                                if info.is_dir():
                                    continue
                                arcname = info.filename.replace("\\", "/").lstrip("/")
                                if "/" not in arcname or arcname in seen_arcnames:
                                    continue
                                arc_parts = arcname.split("/")
                                cls_part = arc_parts[-2]
                                stem_part = os.path.splitext(arc_parts[-1])[0]
                                if (cls_part, stem_part) in allowed_stems:
                                    seen_arcnames.add(arcname)
                                    out_zip.writestr(arcname, legacy_zip.read(info.filename))

            if not seen_arcnames:
                raise ValueError(
                    f"No training images found for stage '{stage}' with requested cohort versions."
                )

            spooled.seek(0)
            zip_bytes = spooled.read()

        mix_label = " + ".join(f"{sid}@v{ver}" for sid, ver in sorted(active.items()))
        return zip_bytes, mix_label
