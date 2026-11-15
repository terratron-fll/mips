import os
from typing import Any, Dict, List, Optional, Tuple, Union
from core.evaluator import ModelEvaluator

class PipelineEvaluator:
    """Simulates an end-to-end autonomous field robot by cascading Stage 1 (Plant Filter)

    and Stage 2 (Invasive Classifier).
    """

    def __init__(
        self,
        evaluator: Optional[ModelEvaluator] = None,
        test_dataset_dir: Optional[str] = None,
    ) -> None:
        if evaluator is not None:
            self.evaluator = evaluator
        elif test_dataset_dir is not None:
            self.evaluator = ModelEvaluator(test_dataset_dir=test_dataset_dir)
        else:
            self.evaluator = ModelEvaluator()

    def combine_predictions(
        self,
        stage1_preds: List[Tuple[str, float]],
        stage2_preds: List[Tuple[str, float]],
    ) -> List[str]:
        final_preds: List[str] = []
        for s1, s2 in zip(stage1_preds, stage2_preds):
            s1_label, _ = s1
            s2_label, _ = s2
            # If Stage 1 determines it is not a plant, robot ignores it (not_plant)
            if s1_label == "not_plant":
                final_preds.append("not_plant")
            else:
                # If Stage 1 determines it IS a plant, Stage 2 decides if invasive or non_invasive
                final_preds.append(s2_label)
        return final_preds

    def compute_pipeline_metrics(
        self, y_true_binary: List[int], final_preds: List[str]
    ) -> Dict[str, Any]:
        """Calculates end-to-end invasive detection performance.

        Target: 1 = Invasive, 0 = Non-invasive or Not-plant.
        """
        y_pred_binary = [1 if p == "invasive" else 0 for p in final_preds]

        tp = sum(1 for yt, yp in zip(y_true_binary, y_pred_binary) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true_binary, y_pred_binary) if yt == 0 and yp == 1)
        tn = sum(1 for yt, yp in zip(y_true_binary, y_pred_binary) if yt == 0 and yp == 0)
        fn = sum(1 for yt, yp in zip(y_true_binary, y_pred_binary) if yt == 1 and yp == 0)
        total = len(y_true_binary)

        acc = (tp + tn) / total if total > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        return {
            "total": total,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "pipeline_accuracy": round(acc, 4),
            "pipeline_precision": round(prec, 4),
            "pipeline_recall": round(rec, 4),
            "pipeline_f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "invasive_caught": tp,
            "false_alarms": fp,
            "missed_invasives": fn,
            "correct_ignores": tn,
        }

    @staticmethod
    def _combine_stage_metrics(m1: Dict[str, Any], m2: Dict[str, Any]) -> Dict[str, Any]:
        # Stage 1: Plant filter accuracy and true positives
        # Stage 2: Invasive classifier on detected plants
        # Combined end-to-end metrics:
        # Precision: Probability that a flagged weed is actually an invasive weed
        # Recall: Probability that an actual invasive weed on the field is detected
        combined_prec = (m1["precision"] * m2["precision"]) if (m1["precision"] + m2["precision"]) > 0 else 0.0
        combined_rec = (m1["recall"] * m2["recall"]) if (m1["recall"] + m2["recall"]) > 0 else 0.0
        combined_f1 = (
            (2 * combined_prec * combined_rec) / (combined_prec + combined_rec)
            if (combined_prec + combined_rec) > 0
            else 0.0
        )
        combined_acc = round((m1["accuracy"] + m2["accuracy"]) / 2.0, 4)

        tp_sum = int(m1.get("tp", 0) + m2.get("tp", 0))
        fp_sum = int(m1.get("fp", 0) + m2.get("fp", 0))
        tn_sum = int(m1.get("tn", 0) + m2.get("tn", 0))
        fn_sum = int(m1.get("fn", 0) + m2.get("fn", 0))
        total_samples = int(
            m1.get("total_samples", m1.get("tp", 0) + m1.get("fp", 0) + m1.get("tn", 0) + m1.get("fn", 0))
            + m2.get("total_samples", m2.get("tp", 0) + m2.get("fp", 0) + m2.get("tn", 0) + m2.get("fn", 0))
        )

        return {
            "accuracy": combined_acc,
            "precision": round(combined_prec, 4),
            "recall": round(combined_rec, 4),
            "f1": round(combined_f1, 4),
            "stage1_f1": m1["f1"],
            "stage2_f1": m2["f1"],
            "stage1_acc": m1["accuracy"],
            "stage2_acc": m2["accuracy"],
            "tp": tp_sum,
            "fp": fp_sum,
            "tn": tn_sum,
            "fn": fn_sum,
            "total_samples": total_samples,
            "incomplete_stage": False,
        }

    @staticmethod
    def combine_stage_results(res1: Dict[str, Any], res2: Dict[str, Any]) -> Dict[str, Any]:
        """Recombine Stage 1 and Stage 2 evaluation dicts into unified pipeline metrics and errors."""
        m1 = res1["metrics"]
        m2 = res2["metrics"]
        pipeline_metrics = PipelineEvaluator._combine_stage_metrics(m1, m2)

        s1_subs = res1.get("subset_metrics", {})
        s2_subs = res2.get("subset_metrics", {})
        all_subsets = sorted(set(s1_subs.keys()) | set(s2_subs.keys()))
        subset_metrics: Dict[str, Dict[str, Any]] = {}
        for sub in all_subsets:
            if sub in s1_subs and sub in s2_subs:
                subset_metrics[sub] = PipelineEvaluator._combine_stage_metrics(s1_subs[sub], s2_subs[sub])
            elif sub in s1_subs:
                single = dict(s1_subs[sub])
                single["incomplete_stage"] = True
                single["available_stage"] = "stage1"
                subset_metrics[sub] = single
            else:
                single = dict(s2_subs[sub])
                single["incomplete_stage"] = True
                single["available_stage"] = "stage2"
                subset_metrics[sub] = single

        tagged_s1 = [{**err, "stage": "stage1"} for err in res1.get("errors", [])]
        tagged_s2 = [{**err, "stage": "stage2"} for err in res2.get("errors", [])]
        s1_top = sorted(tagged_s1, key=lambda x: x.get("confidence", 0.0), reverse=True)[:10]
        s2_top = sorted(tagged_s2, key=lambda x: x.get("confidence", 0.0), reverse=True)[:10]
        merged_all = sorted(tagged_s1 + tagged_s2, key=lambda x: x.get("confidence", 0.0), reverse=True)

        merged_errors: List[Dict[str, Any]] = []
        seen_keys: set = set()
        subset_counts: Dict[str, int] = {}
        for err in merged_all:
            sub = str(err.get("subset") or "default")
            if subset_counts.get(sub, 0) < 6:
                ekey = (err.get("stage"), err.get("true_label"), err.get("filename"))
                if ekey not in seen_keys:
                    seen_keys.add(ekey)
                    merged_errors.append(err)
                    subset_counts[sub] = subset_counts.get(sub, 0) + 1

        for err in s1_top + s2_top:
            ekey = (err.get("stage"), err.get("true_label"), err.get("filename"))
            if ekey not in seen_keys:
                seen_keys.add(ekey)
                merged_errors.append(err)

        merged_errors.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)

        return {
            "metrics": pipeline_metrics,
            "subset_metrics": subset_metrics,
            "stage1_result": res1,
            "stage2_result": res2,
            "stage1_metrics": m1,
            "stage2_metrics": m2,
            "stage1_subset_metrics": s1_subs,
            "stage2_subset_metrics": s2_subs,
            "errors": merged_errors,
        }

    def evaluate_pipeline(
        self,
        stage1_zip_or_path: Union[bytes, str],
        stage2_zip_or_path: Union[bytes, str],
        stage1_save_dir: Optional[str] = None,
        stage2_save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Runs the complete cascaded evaluation of both models on the test sets."""
        res1 = self.evaluator.evaluate_submission(
            stage1_zip_or_path, stage="stage1", save_dir=stage1_save_dir
        )
        res2 = self.evaluator.evaluate_submission(
            stage2_zip_or_path, stage="stage2", save_dir=stage2_save_dir
        )
        return self.combine_stage_results(res1, res2)
