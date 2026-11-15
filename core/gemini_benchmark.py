import base64
import hashlib
import io
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image

from core.dataset_config import DatasetConfig
from core.evaluator import ModelEvaluator, compute_subset_grouped_metrics, load_subset_lookup


class GeminiBenchmarkRunner:
    """Evaluates benchmark reference scores using Gemini Flash-Lite, Flash, and Decisions API."""

    BENCHMARK_PRESETS: Dict[str, Dict[str, str]] = {
        "flash_lite": {
            "label": "Gemini 3.5 Flash-Lite",
            "model": "gemini-3.5-flash-lite",
            "api_type": "generate_content",
            "version": "Zero-Shot VLM (SI)",
        },
        "flash": {
            "label": "Gemini 3.8 Flash",
            "model": "gemini-3.8-flash",
            "api_type": "generate_content",
            "version": "Zero-Shot VLM (SI)",
        },
        "decision": {
            "label": "Gemini Decision 1",
            "model": "gemini-decision-1",
            "api_type": "decisions",
            "version": "Decisions API (Zero Output Tokens)",
        },
    }

    SYSTEM_INSTRUCTIONS: Dict[str, str] = {
        "intro": (
            "You are an expert image classifier. Identify whether the given image contains "
            "a cat or if it is not a cat (e.g. dog, other animal, object, or background). "
            "Respond ONLY with a valid JSON object formatted as: "
            "{\"label\": \"cat\" | \"not_cat\", \"confidence\": float (0.0 to 1.0), \"reasoning\": string}"
        ),
        "stage1": (
            "You are an expert botanical image classifier. Identify whether the given image contains "
            "a plant or natural plant foliage, or if it is a non-plant object (e.g. tools, shoes, ground, rocks, artificial items). "
            "Respond ONLY with a valid JSON object formatted as: "
            "{\"label\": \"plant\" | \"not_plant\", \"confidence\": float (0.0 to 1.0), \"reasoning\": string}"
        ),
        "stage2": (
            "You are an expert invasive species botanist. Identify whether the plant shown in the image "
            "is an invasive weed/plant species or a non-invasive (native/harmless) plant. "
            "Respond ONLY with a valid JSON object formatted as: "
            "{\"label\": \"invasive\" | \"non_invasive\", \"confidence\": float (0.0 to 1.0), \"reasoning\": string}"
        ),
    }

    DECISION_CRITERIA: Dict[str, Dict[str, Any]] = {
        "intro": {
            "instructions": "Classify whether this image shows a cat or not a cat.",
            "criteria": {
                "cat": "Image contains a cat (domestic cat or feline).",
                "not_cat": "Image does not contain a cat (e.g., dog, other animal, object, or scenery).",
            },
        },
        "stage1": {
            "instructions": "Classify whether this image shows a real plant or a non-plant object.",
            "criteria": {
                "plant": "Image contains a plant, weed, tree, grass, or natural plant foliage.",
                "not_plant": "Image shows a non-plant object such as tools, shoes, soil, rocks, or artificial items.",
            },
        },
        "stage2": {
            "instructions": "Classify whether the plant in this image is an invasive species or a non-invasive plant.",
            "criteria": {
                "invasive": "An invasive weed or invasive plant species.",
                "non_invasive": "A native, harmless, or non-invasive plant.",
            },
        },
    }

    def __init__(
        self,
        cache_file: str = "data/gemini_cache.json",
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.5-flash-lite",
        dataset_config: Optional[DatasetConfig] = None,
        r2_sync: Optional[Any] = None,
        cache_dir: str = "data/gemini_cache",
    ) -> None:
        self.cache_file = cache_file
        self.cache_dir = cache_dir
        self.dataset_config = dataset_config
        self.r2_sync = r2_sync
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            try:
                import streamlit as st
                self.api_key = st.secrets.get("GEMINI_API_KEY") or None
            except Exception:
                pass
        self.model_name = model_name

    STAGE_CLASSES: Dict[str, Tuple[str, str]] = {
        "intro": ("cat", "not_cat"),
        "stage1": ("plant", "not_plant"),
        "stage2": ("invasive", "non_invasive"),
    }

    def _get_stage_classes(self, stage: str) -> Tuple[str, str]:
        if self.dataset_config is not None:
            if stage not in self.dataset_config.stages:
                raise ValueError(f"Unknown stage: {stage}")
            sc = self.dataset_config.stages[stage]
            return sc.pos_label, sc.neg_label
        if stage not in self.STAGE_CLASSES:
            raise ValueError(f"Unknown stage: {stage}")
        return self.STAGE_CLASSES[stage]

    def get_system_instruction(self, stage: str) -> str:
        use_builtin = (
            self.dataset_config is None
            or self.dataset_config.id in ("invasive_plants", "tutorial_cat")
        )
        if use_builtin and stage in self.SYSTEM_INSTRUCTIONS:
            return self.SYSTEM_INSTRUCTIONS[stage]
        if self.dataset_config is not None and stage in self.dataset_config.stages:
            sc = self.dataset_config.stages[stage]
            return (
                f"You are an expert image classifier for '{self.dataset_config.name}' ({sc.name}). "
                f"Determine if the image belongs to '{sc.pos_label}' or '{sc.neg_label}'. "
                f'Respond ONLY with valid JSON: {{"label": "{sc.pos_label}" | "{sc.neg_label}", "confidence": <float 0.0-1.0>}}.'
            )
        return ""

    def get_decision_spec(self, stage: str) -> Dict[str, Any]:
        use_builtin = (
            self.dataset_config is None
            or self.dataset_config.id in ("invasive_plants", "tutorial_cat")
        )
        if use_builtin and stage in self.DECISION_CRITERIA:
            return self.DECISION_CRITERIA[stage]
        if self.dataset_config is not None and stage in self.dataset_config.stages:
            sc = self.dataset_config.stages[stage]
            return {
                "instructions": f"Classify whether this image is {sc.pos_label} or {sc.neg_label}.",
                "criteria": {
                    sc.pos_label: f"The image clearly shows {sc.pos_label}.",
                    sc.neg_label: f"The image shows {sc.neg_label} (not {sc.pos_label}).",
                },
            }
        return {}

    def get_default_prompt(self, stage: str, api_type: str = "generate_content") -> str:
        """Return the formatted default prompt/instructions for a stage and API type."""
        if api_type == "decisions":
            spec = self.get_decision_spec(stage)
            criteria_lines = "\n".join(
                f"- {k}: {v}" for k, v in spec.get("criteria", {}).items()
            )
            return f"{spec.get('instructions', '')}\n\nCriteria:\n{criteria_lines}".strip()
        return self.get_system_instruction(stage)

    def _stage_cache_path(self, stage: str) -> str:
        if self.dataset_config is not None:
            return os.path.join(self.cache_dir, self.dataset_config.id, f"{stage}.json")
        return self.cache_file

    def save_stage_cache(self, stage: str, stage_data: Dict[str, Any]) -> None:
        if self.dataset_config is not None:
            path = self._stage_cache_path(stage)
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(stage_data, f, indent=2)
            if self.r2_sync is not None and self.r2_sync.is_configured():
                self.r2_sync.push_file(f"gemini_cache/{self.dataset_config.id}/{stage}.json", path)
            return
        cache = self.load_cache()
        cache[stage] = stage_data
        self.save_cache(cache)

    def load_cache(self) -> Dict[str, Any]:
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def save_cache(self, data: Dict[str, Any]) -> None:
        parent = os.path.dirname(self.cache_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    _RESERVED_CACHE_KEYS = ("presets", "predictions_by_image")

    def _load_raw_stage_data(self, stage: str) -> Any:
        if self.dataset_config is not None:
            path = self._stage_cache_path(stage)
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    return None
            if self.dataset_config.id in ("invasive_plants", "tutorial_cat"):
                return self.load_cache().get(stage)
            return None
        return self.load_cache().get(stage)

    def _normalize_stage_data(self, raw_stage_data: Any) -> Dict[str, Any]:
        """Normalize legacy single-entry, legacy flat multi-preset, and versioned stage caches."""
        presets_out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        preds_by_image: Dict[str, Dict[str, Dict[str, Any]]] = {}
        if not isinstance(raw_stage_data, dict):
            return {"presets": presets_out, "predictions_by_image": preds_by_image}

        raw_preds = raw_stage_data.get("predictions_by_image")
        if isinstance(raw_preds, dict):
            for bkey, bval in raw_preds.items():
                if isinstance(bval, dict):
                    preds_by_image[str(bkey)] = {
                        str(ik): dict(iv) for ik, iv in bval.items() if isinstance(iv, dict)
                    }

        def _insert_entry(preset_key: str, entry: Dict[str, Any]) -> None:
            norm = dict(entry)
            sv = int(norm.get("split_version", 1))
            norm["split_version"] = sv
            norm.setdefault("status", "candidate")
            presets_out.setdefault(preset_key, {})[f"v{sv}"] = norm

        if "metrics" in raw_stage_data:
            fallback_preset = str(raw_stage_data.get("preset") or "flash_lite")
            _insert_entry(fallback_preset, raw_stage_data)
            return {"presets": presets_out, "predictions_by_image": preds_by_image}

        # Scan legacy top-level preset keys first (excluding reserved container keys)
        for key, val in raw_stage_data.items():
            if key in self._RESERVED_CACHE_KEYS or not isinstance(val, dict):
                continue
            _insert_entry(str(key), val)

        # Merge canonical nested presets container (presets[preset][vN])
        raw_presets = raw_stage_data.get("presets")
        if isinstance(raw_presets, dict):
            for pkey, pversions in raw_presets.items():
                if not isinstance(pversions, dict):
                    continue
                if "metrics" in pversions:
                    _insert_entry(str(pkey), pversions)
                else:
                    for ventry in pversions.values():
                        if isinstance(ventry, dict):
                            _insert_entry(str(pkey), ventry)

        return {"presets": presets_out, "predictions_by_image": preds_by_image}

    def get_stage_benchmarks(
        self, stage: str, split_version: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Return cached benchmark entries for a stage, optionally filtered to a split version."""
        stage_data = self._load_raw_stage_data(stage)
        if not stage_data:
            return []

        norm = self._normalize_stage_data(stage_data)
        presets_dict = norm["presets"]
        ordered_keys = [k for k in self.BENCHMARK_PRESETS if k in presets_dict]
        extra_keys = [
            k
            for k in presets_dict
            if k not in self.BENCHMARK_PRESETS and k not in self._RESERVED_CACHE_KEYS
        ]

        results: List[Dict[str, Any]] = []
        for pkey in ordered_keys + extra_keys:
            versions = presets_dict[pkey]
            sorted_entries = sorted(
                versions.values(),
                key=lambda e: int(e.get("split_version", 1)),
                reverse=True,
            )
            for entry in sorted_entries:
                if split_version is None or int(entry.get("split_version", 1)) == int(split_version):
                    results.append(entry)
        return results

    def archive_split_version(self, stage: str, max_split_version: int) -> None:
        """Idempotently mark candidate Gemini benchmarks with split_version <= max_split_version archival."""
        raw_stage_data = self._load_raw_stage_data(stage)
        if not raw_stage_data:
            return

        norm_stage = self._normalize_stage_data(raw_stage_data)
        changed = False
        for pversions in norm_stage["presets"].values():
            for entry in pversions.values():
                if (
                    entry.get("status", "candidate") == "candidate"
                    and int(entry.get("split_version", 1)) <= int(max_split_version)
                ):
                    entry["status"] = "archival"
                    changed = True

        if changed:
            self.save_stage_cache(stage, norm_stage)

    def _classify_with_generate_content(
        self, client: Any, types: Any, model: str, pil_img: Image.Image, sys_instruction: str
    ) -> Tuple[str, float, str]:
        response = client.models.generate_content(
            model=model,
            contents=["Classify this image:", pil_img],
            config=types.GenerateContentConfig(
                system_instruction=sys_instruction,
                response_mime_type="application/json",
            ),
        )
        text_resp = response.text or "{}"
        json_match = re.search(r"\{.*\}", text_resp, re.DOTALL)
        json_str = json_match.group(0) if json_match else "{}"
        data = json.loads(json_str)
        return (
            str(data.get("label", "")).lower(),
            float(data.get("confidence", 0.90)),
            str(data.get("reasoning", "")),
        )

    def _classify_with_decisions(
        self,
        client: Any,
        model: str,
        pil_img: Image.Image,
        stage: str,
        instructions_override: Optional[str] = None,
    ) -> Tuple[str, float, str]:
        buf = io.BytesIO()
        pil_img.convert("RGB").save(buf, format="JPEG", quality=90)
        img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        spec = self.get_decision_spec(stage)
        questions = {
            "classification": {
                "type": "choice",
                "instructions": instructions_override or spec["instructions"],
                "criteria": spec["criteria"],
            }
        }
        input_payload = [
            {"type": "text", "text": "Classify this image."},
            {
                "type": "image",
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": img_b64,
                },
            },
        ]

        if hasattr(client, "decisions"):
            result = client.decisions.create(
                model=model,
                input=input_payload,
                questions=questions,
            )
            answer = result.answers["classification"]
            if isinstance(answer, dict):
                pred_label = str(answer.get("choice", answer.get("answer", ""))).lower()
                conf = float(answer.get("confidence", 0.90))
            else:
                pred_label = str(getattr(answer, "choice", getattr(answer, "answer", ""))).lower()
                conf = float(getattr(answer, "confidence", 0.90))
            return pred_label, conf, "Decisions API choice"

        # REST fallback for older google-genai versions (< 3.2)
        payload = json.dumps({
            "model": model,
            "input": input_payload,
            "questions": questions,
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/decisions",
            data=payload,
            headers={
                "x-goog-api-key": self.api_key or "",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        answer = body.get("answers", {}).get("classification", {})
        pred_label = str(answer.get("choice", answer.get("answer", ""))).lower()
        conf = float(answer.get("confidence", 0.90))
        return pred_label, conf, "Decisions API choice"

    def evaluate_stage_benchmark(
        self,
        stage: str,
        test_images_dir: str = "data/test_dataset",
        preset: str = "flash_lite",
        custom_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        pos_class, neg_class = self._get_stage_classes(stage)
        if preset not in self.BENCHMARK_PRESETS:
            raise ValueError(f"Unknown Gemini benchmark preset: {preset}")

        preset_cfg = self.BENCHMARK_PRESETS[preset]
        model = preset_cfg["model"]
        api_type = preset_cfg["api_type"]

        default_prompt = self.get_default_prompt(stage, api_type=api_type)
        prompt_used = (custom_prompt or "").strip() or default_prompt
        sys_instruction = (custom_prompt or "").strip() or self.get_system_instruction(stage)
        prompt_hash = hashlib.sha256((prompt_used or "").encode("utf-8")).hexdigest()[:12]

        stage_dir = os.path.join(test_images_dir, stage)
        if not os.path.exists(stage_dir):
            raise FileNotFoundError(f"Test directory not found: {stage_dir}")

        subset_lookup = load_subset_lookup(test_images_dir, stage=stage)
        norm_stage = self._normalize_stage_data(self._load_raw_stage_data(stage))
        pred_bucket = f"{preset}__{prompt_hash}"
        image_preds: Dict[str, Dict[str, Any]] = dict(
            norm_stage["predictions_by_image"].get(pred_bucket, {})
        )

        client: Any = None
        genai_types: Any = None

        y_true: List[int] = []
        y_pred: List[int] = []
        eval_records: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []

        for cls_name, true_binary in [(neg_class, 0), (pos_class, 1)]:
            cls_folder = os.path.join(stage_dir, cls_name)
            if not os.path.exists(cls_folder):
                continue

            for fname in sorted(os.listdir(cls_folder)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    continue
                img_path = os.path.join(cls_folder, fname)
                stem = Path(fname).stem
                img_subset = subset_lookup.get(f"{stage}/{cls_name}/{stem}", "default")
                cache_key = f"{cls_name}/{stem}.jpg"
                try:
                    if cache_key in image_preds:
                        cached = image_preds[cache_key]
                        pred_label = str(cached.get("predicted_label", "")).lower()
                        conf = float(cached.get("confidence", 0.90))
                        reasoning = str(cached.get("reasoning", ""))
                    else:
                        if client is None:
                            if not self.api_key:
                                raise ValueError(
                                    "GEMINI_API_KEY is not set. Please set GEMINI_API_KEY in .streamlit/secrets.toml or your environment."
                                )
                            from google import genai
                            from google.genai import types as genai_types

                            client_kwargs: Dict[str, Any] = {"api_key": self.api_key}
                            if api_type == "decisions":
                                client_kwargs["http_options"] = {"api_version": "v1beta"}
                            client = genai.Client(**client_kwargs)

                        with Image.open(img_path) as pil_img:
                            if api_type == "decisions":
                                pred_label, conf, reasoning = self._classify_with_decisions(
                                    client,
                                    model,
                                    pil_img,
                                    stage,
                                    instructions_override=(custom_prompt or "").strip() or None,
                                )
                            else:
                                pred_label, conf, reasoning = self._classify_with_generate_content(
                                    client, genai_types, model, pil_img, sys_instruction
                                )
                        image_preds[cache_key] = {
                            "predicted_label": pred_label,
                            "confidence": conf,
                            "reasoning": reasoning,
                        }

                    pred_binary = 1 if pred_label == pos_class else 0

                    y_true.append(true_binary)
                    y_pred.append(pred_binary)
                    eval_records.append({
                        "true_idx": true_binary,
                        "pred_idx": pred_binary,
                        "subset": img_subset,
                    })

                    if pred_binary != true_binary:
                        errors.append({
                            "filename": fname,
                            "image_path": img_path,
                            "true_label": cls_name,
                            "predicted_label": pred_label,
                            "confidence": round(conf, 4),
                            "reasoning": reasoning,
                            "error_type": "False Positive" if pred_binary == 1 else "False Negative",
                            "subset": img_subset,
                        })
                except ValueError:
                    raise
                except Exception:
                    continue

        metrics = ModelEvaluator.compute_binary_metrics(y_true, y_pred)
        subset_metrics = compute_subset_grouped_metrics(eval_records)
        split_version = int(self.dataset_config.split_version) if self.dataset_config is not None else 1

        benchmark_result = {
            "stage": stage,
            "preset": preset,
            "model_name": preset_cfg["label"],
            "model_id": model,
            "version": preset_cfg["version"],
            "prompt": prompt_used,
            "split_version": split_version,
            "status": "candidate",
            "metrics": metrics,
            "subset_metrics": subset_metrics,
            "errors": errors,
        }

        norm_stage["presets"].setdefault(preset, {})[f"v{split_version}"] = benchmark_result
        norm_stage["predictions_by_image"][pred_bucket] = image_preds
        self.save_stage_cache(stage, norm_stage)

        return benchmark_result
