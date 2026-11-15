import os
import textwrap
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from PIL import Image
import plotly.express as px
import streamlit as st

from core.dataset_config import DatasetConfig, DatasetRegistry, StageConfig, SubsetConfig
from core.dataset_manager import DatasetManager
from core.evaluator import ModelEvaluator
from core.gemini_benchmark import GeminiBenchmarkRunner
from core.lifecycle import reevaluate_candidates_for_new_split
from core.pipeline import PipelineEvaluator
from core.r2_sync import R2SyncManager
from core.storage import StorageManager, verify_admin_password
from scripts.seed_intro_data import seed_cat_dataset


@st.cache_resource
def get_r2_sync() -> R2SyncManager:
    try:
        secrets = st.secrets
    except Exception:
        secrets = {}
    sync = R2SyncManager.from_secrets(secrets, local_data_dir="data")
    if sync.is_configured():
        sync.pull_metadata()
    return sync


def ensure_dataset_synced(r2_sync: R2SyncManager, dataset_id: str, force: bool = False) -> None:
    if not r2_sync.is_configured():
        return
    pulled = st.session_state.setdefault("pulled_datasets", set())
    if force or dataset_id not in pulled:
        r2_sync.pull_dataset_prefix(dataset_id, "test_dataset")
        r2_sync.pull_dataset_prefix(dataset_id, "gemini_cache")
        pulled.add(dataset_id)


def is_admin_unlocked() -> bool:
    return bool(st.session_state.get("gemini_admin_unlocked", False))


def render_admin_gate(key_prefix: str) -> bool:
    if is_admin_unlocked():
        col_a, col_b = st.columns([4, 1])
        col_a.success("🔓 Admin Unlocked (Live Gemini, Expand Test Set & Near-Match Override enabled)")
        if col_b.button("🔒 Lock", key=f"{key_prefix}_lock"):
            st.session_state["gemini_admin_unlocked"] = False
            st.rerun()
        return True

    with st.expander("🔐 Admin Unlock Required (Teacher / TA)", expanded=False):
        pwd = st.text_input("Admin Password", type="password", key=f"{key_prefix}_pwd")
        if st.button("Unlock Admin Controls", key=f"{key_prefix}_unlock"):
            try:
                expected = st.secrets.get("GEMINI_ADMIN_PASSWORD", "")
            except Exception:
                expected = ""
            if not expected:
                expected = os.environ.get("GEMINI_ADMIN_PASSWORD", "")
            if verify_admin_password(pwd, expected):
                st.session_state["gemini_admin_unlocked"] = True
                st.success("Admin unlocked!")
                st.rerun()
            else:
                st.error("Invalid password or GEMINI_ADMIN_PASSWORD not configured.")
    return False

def render_confusion_matrix(metrics: dict, pos_label: str, neg_label: str, key: str = "cm_chart"):
    tp = metrics.get("tp", 0)
    fp = metrics.get("fp", 0)
    fn = metrics.get("fn", 0)
    tn = metrics.get("tn", 0)

    # Clean label formatting dynamically for any stage (e.g., cat, plant, invasive)
    pos_clean = pos_label.replace("_", " ").title()
    neg_clean = neg_label.replace("_", " ").title()

    # Dynamic status colors (green for correct, amber/red for mistakes)
    fp_color = "#f59e0b" if fp > 0 else "#9ca3af"
    fp_bg = "rgba(245, 158, 11, 0.12)" if fp > 0 else "rgba(156, 163, 175, 0.08)"
    
    fn_color = "#ef4444" if fn > 0 else "#9ca3af"
    fn_bg = "rgba(239, 68, 68, 0.12)" if fn > 0 else "rgba(156, 163, 175, 0.08)"

    tp_color = "#10b981"
    tp_bg = "rgba(16, 185, 129, 0.12)"

    tn_color = "#10b981"
    tn_bg = "rgba(16, 185, 129, 0.12)"

    card_html = textwrap.dedent(f"""
    <div style="font-family: system-ui, -apple-system, sans-serif; margin: 8px 0 16px 0;">
        <div style="font-weight: 700; font-size: 15px; margin-bottom: 8px;">📊 2x2 Performance Scorecard</div>
        
        <!-- Column Headers (Predictions) -->
        <div style="display: grid; grid-template-columns: 110px 1fr 1fr; gap: 8px; margin-bottom: 6px; text-align: center; font-weight: 700; font-size: 12px; opacity: 0.85;">
            <div></div>
            <div style="background: rgba(128, 128, 128, 0.12); padding: 6px; border-radius: 6px;">PREDICTED:<br>{neg_clean}</div>
            <div style="background: rgba(128, 128, 128, 0.12); padding: 6px; border-radius: 6px;">PREDICTED:<br>{pos_clean}</div>
        </div>

        <!-- Row 1: Actual Negative -->
        <div style="display: grid; grid-template-columns: 110px 1fr 1fr; gap: 8px; margin-bottom: 8px;">
            <div style="display: flex; align-items: center; justify-content: center; background: rgba(128, 128, 128, 0.12); border-radius: 6px; font-weight: 700; font-size: 12px; text-align: center; padding: 6px; opacity: 0.85;">
                ACTUAL:<br>{neg_clean}
            </div>
            <!-- TN Card -->
            <div style="background: {tn_bg}; border: 2px solid {tn_color}; border-radius: 8px; padding: 10px; text-align: center;">
                <div style="font-size: 11px; font-weight: 800; color: {tn_color}; letter-spacing: 0.5px;">✅ TRUE NEGATIVE</div>
                <div style="font-size: 32px; font-weight: 900; line-height: 1.1; margin: 4px 0;">{tn}</div>
                <div style="font-size: 11px; opacity: 0.85;">Correctly called {neg_clean}</div>
            </div>
            <!-- FP Card -->
            <div style="background: {fp_bg}; border: 2px solid {fp_color}; border-radius: 8px; padding: 10px; text-align: center;">
                <div style="font-size: 11px; font-weight: 800; color: {fp_color}; letter-spacing: 0.5px;">⚠️ FALSE ALARM (FP)</div>
                <div style="font-size: 32px; font-weight: 900; line-height: 1.1; margin: 4px 0;">{fp}</div>
                <div style="font-size: 11px; opacity: 0.85;">Mistakenly called {pos_clean}</div>
            </div>
        </div>

        <!-- Row 2: Actual Positive -->
        <div style="display: grid; grid-template-columns: 110px 1fr 1fr; gap: 8px;">
            <div style="display: flex; align-items: center; justify-content: center; background: rgba(128, 128, 128, 0.12); border-radius: 6px; font-weight: 700; font-size: 12px; text-align: center; padding: 6px; opacity: 0.85;">
                ACTUAL:<br>{pos_clean}
            </div>
            <!-- FN Card -->
            <div style="background: {fn_bg}; border: 2px solid {fn_color}; border-radius: 8px; padding: 10px; text-align: center;">
                <div style="font-size: 11px; font-weight: 800; color: {fn_color}; letter-spacing: 0.5px;">❌ MISSED TARGET (FN)</div>
                <div style="font-size: 32px; font-weight: 900; line-height: 1.1; margin: 4px 0;">{fn}</div>
                <div style="font-size: 11px; opacity: 0.85;">Actually {pos_clean}, but missed</div>
            </div>
            <!-- TP Card -->
            <div style="background: {tp_bg}; border: 2px solid {tp_color}; border-radius: 8px; padding: 10px; text-align: center;">
                <div style="font-size: 11px; font-weight: 800; color: {tp_color}; letter-spacing: 0.5px;">🎯 TRUE POSITIVE</div>
                <div style="font-size: 32px; font-weight: 900; line-height: 1.1; margin: 4px 0;">{tp}</div>
                <div style="font-size: 11px; opacity: 0.85;">Correctly caught {pos_clean}</div>
            </div>
        </div>
    </div>
    """).strip()

    if hasattr(st, "html"):
        st.html(card_html)
    else:
        st.markdown(card_html, unsafe_allow_html=True)

def _effective_subset_metrics(run: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    sub_map = run.get("subset_metrics")
    if isinstance(sub_map, dict):
        return sub_map
    legacy_m = dict(run.get("metrics", {}) or {})
    if legacy_m:
        legacy_m.setdefault(
            "total_samples",
            sum(legacy_m.get(k, 0) for k in ("tp", "fp", "tn", "fn")) or 1,
        )
        return {"default": legacy_m}
    return {}


def build_leaderboard_rows(
    student_runs: List[Dict[str, Any]],
    gemini_entries: List[Dict[str, Any]],
    current_split: int,
    split_filter: Optional[int] = None,
    sort_by_subset: Optional[str] = None,
    include_archival: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Filter, rank, and format Gemini benchmarks + student runs for leaderboard rendering."""

    def _keep(entry: Dict[str, Any]) -> bool:
        status_val = (entry.get("status") or "candidate").lower()
        if not include_archival and status_val == "archival":
            return False
        if split_filter is not None and int(entry.get("split_version", 1) or 1) != int(split_filter):
            return False
        return True

    def _student_sort_key(item: Dict[str, Any]) -> tuple:
        is_candidate = (item.get("status") or "candidate").lower() == "candidate"
        metrics = item.get("metrics", {}) or {}
        if sort_by_subset is None:
            has_subset_score = True
            sub_incomplete = False
            f1 = metrics.get("f1", 0.0)
            acc = metrics.get("accuracy", 0.0)
        else:
            sub_map = _effective_subset_metrics(item)
            sub_entry = sub_map.get(sort_by_subset)
            if isinstance(sub_entry, dict):
                total_s = sub_entry.get(
                    "total_samples",
                    sub_entry.get("tp", 0)
                    + sub_entry.get("fp", 0)
                    + sub_entry.get("tn", 0)
                    + sub_entry.get("fn", 0),
                )
                has_subset_score = bool(total_s > 0)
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

    filtered_gemini = [g for g in gemini_entries if _keep(g)]
    filtered_students = sorted(
        [r for r in student_runs if _keep(r)],
        key=_student_sort_key,
        reverse=True,
    )

    active_gemini = [g for g in filtered_gemini if (g.get("status") or "candidate").lower() != "archival"]
    archival_gemini = [g for g in filtered_gemini if (g.get("status") or "candidate").lower() == "archival"]
    candidate_students = [r for r in filtered_students if (r.get("status") or "candidate").lower() != "archival"]
    archival_students = [r for r in filtered_students if (r.get("status") or "candidate").lower() == "archival"]

    def _cohort_cell(entry: Dict[str, Any]) -> str:
        assert sort_by_subset is not None
        sub_m = _effective_subset_metrics(entry).get(sort_by_subset)
        if not isinstance(sub_m, dict):
            return "—"
        total_s = sub_m.get(
            "total_samples",
            sub_m.get("tp", 0) + sub_m.get("fp", 0) + sub_m.get("tn", 0) + sub_m.get("fn", 0),
        )
        if total_s <= 0:
            return "—"
        f1_pct = f"{(sub_m.get('f1', 0.0) or 0.0) * 100:.1f}%"
        if sub_m.get("incomplete_stage"):
            return f"{f1_pct} (Incomplete (1 stage only))"
        return f1_pct

    def _build_row(entry: Dict[str, Any], rank_str: str, is_gemini: bool) -> Dict[str, Any]:
        status_label = "Archival" if (entry.get("status") or "candidate").lower() == "archival" else "Candidate"
        m = entry.get("metrics", {}) or {}
        sv = int(entry.get("split_version", 1) or 1)
        row: Dict[str, Any] = {
            "Rank": rank_str,
            "Status": status_label,
            "Team": entry.get("model_name", "Gemini 3.5 Flash-Lite") if is_gemini else entry.get("team_name", ""),
            "Version": entry.get("version", "Zero-Shot VLM (SI)") if is_gemini else entry.get("model_version", ""),
            "Train Mix": "Zero-Shot" if is_gemini else (entry.get("train_mix") or "—"),
            "Split": f"v{sv}",
        }
        if sort_by_subset is not None:
            row[f"Cohort F1 ({sort_by_subset})"] = _cohort_cell(entry)
        row.update({
            "F1-Score": f"{(m.get('f1', 0.0) or 0.0) * 100:.1f}%",
            "Accuracy": f"{(m.get('accuracy', 0.0) or 0.0) * 100:.1f}%",
            "Precision": f"{(m.get('precision', 0.0) or 0.0) * 100:.1f}%",
            "Recall": f"{(m.get('recall', 0.0) or 0.0) * 100:.1f}%",
            "TP": m.get("tp", 0),
            "FP": m.get("fp", 0),
            "TN": m.get("tn", 0),
            "FN": m.get("fn", 0),
            "Submitted": "Coach Baseline" if is_gemini else entry.get("timestamp", "")[:16].replace("T", " "),
            "Notes": "Google Foundation Model Reference" if is_gemini else (entry.get("notes") or ""),
        })
        return row

    rows: List[Dict[str, Any]] = []
    inspectable_runs: List[Dict[str, Any]] = []

    for g in active_gemini:
        rows.append(_build_row(g, "🤖 BENCHMARK", is_gemini=True))
        g_name = g.get("model_name", "Gemini 3.5 Flash-Lite")
        g_ver = g.get("version", "Zero-Shot VLM")
        sv = int(g.get("split_version", 1) or 1)
        inspectable_runs.append({
            "label": f"🤖 Benchmark: {g_name} ({g_ver}) — v{sv}",
            "run": g,
            "is_benchmark": True,
        })

    for rank, r in enumerate(candidate_students, 1):
        rows.append(_build_row(r, f"#{rank}", is_gemini=False))
        team = r.get("team_name", "Team")
        ver = r.get("model_version", "")
        f1 = (r.get("metrics", {}) or {}).get("f1", 0.0) or 0.0
        inspectable_runs.append({
            "label": f"#{rank}: {team} ({ver}) — F1: {f1 * 100:.1f}%",
            "run": r,
            "is_benchmark": False,
        })

    for g in archival_gemini:
        rows.append(_build_row(g, "🗄️ ARCHIVAL", is_gemini=True))
        g_name = g.get("model_name", "Gemini 3.5 Flash-Lite")
        g_ver = g.get("version", "Zero-Shot VLM")
        sv = int(g.get("split_version", 1) or 1)
        inspectable_runs.append({
            "label": f"🗄️ Archival Benchmark: {g_name} ({g_ver}) — v{sv}",
            "run": g,
            "is_benchmark": True,
        })

    for r in archival_students:
        rows.append(_build_row(r, "🗄️ ARCHIVAL", is_gemini=False))
        team = r.get("team_name", "Team")
        ver = r.get("model_version", "")
        f1 = (r.get("metrics", {}) or {}).get("f1", 0.0) or 0.0
        sv = int(r.get("split_version", 1) or 1)
        inspectable_runs.append({
            "label": f"🗄️ ARCHIVAL (v{sv}): {team} ({ver}) — F1: {f1 * 100:.1f}%",
            "run": r,
            "is_benchmark": False,
        })

    return rows, inspectable_runs


def render_board(
    storage: StorageManager,
    dataset_config: DatasetConfig,
    stage: str,
    stage_name: str,
    pos_label: str,
    neg_label: str,
    r2_sync: Optional[R2SyncManager] = None,
):
    st.header(f"{stage_name} Leaderboard")
    current_split = int(dataset_config.split_version or 1)

    split_options = ["current"] + [f"v{v}" for v in range(current_split, 0, -1)] + ["all"]

    def _format_split_opt(opt: str) -> str:
        if opt == "current":
            return f"Current Split (v{current_split})"
        if opt == "all":
            return "All Split Versions"
        return f"Split {opt}"

    f_col1, f_col2, f_col3 = st.columns([2, 2, 1])
    with f_col1:
        split_choice = st.selectbox(
            "Test Split Version",
            options=split_options,
            format_func=_format_split_opt,
            key=f"split_filter_{dataset_config.id}_{stage}",
        )
    if split_choice == "current":
        split_filter: Optional[int] = current_split
    elif split_choice == "all":
        split_filter = None
    else:
        split_filter = int(split_choice[1:])

    subset_keys = list(dataset_config.subsets.keys())
    with f_col2:
        rank_by = st.selectbox(
            "Rank By",
            options=["overall"] + subset_keys,
            format_func=lambda k: (
                "Overall (All Test Images)"
                if k == "overall"
                else f"Cohort: {dataset_config.subsets[k].name} ({k})"
            ),
            key=f"rank_by_{dataset_config.id}_{stage}",
        )
    sort_by_subset = None if rank_by == "overall" else rank_by

    with f_col3:
        st.write("")
        include_archival = st.checkbox(
            "Include Archival",
            value=True,
            key=f"include_archival_{dataset_config.id}_{stage}",
        )

    leaderboard = storage.get_leaderboard(
        stage=stage,
        dataset_id=dataset_config.id,
        split_version=split_filter,
        sort_by_subset=sort_by_subset,
        include_archival=include_archival,
    )

    gemini_runner = GeminiBenchmarkRunner(dataset_config=dataset_config, r2_sync=r2_sync)
    gemini_entries = (
        [] if stage == "pipeline" else gemini_runner.get_stage_benchmarks(stage, split_version=split_filter)
    )

    rows, inspectable_runs = build_leaderboard_rows(
        student_runs=leaderboard,
        gemini_entries=gemini_entries,
        current_split=current_split,
        split_filter=split_filter,
        sort_by_subset=sort_by_subset,
        include_archival=include_archival,
    )

    if not rows:
        st.info(f"No models submitted matching current filters on {stage_name} yet.")
        return

    # Top summary metrics
    if leaderboard:
        top_run = leaderboard[0]
        if sort_by_subset is not None:
            top_metrics = _effective_subset_metrics(top_run).get(sort_by_subset, {})
        else:
            top_metrics = top_run.get("metrics", {})
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("🥇 Top Student F1", f"{(top_metrics.get('f1', 0.0) or 0.0) * 100:.1f}%")
        col2.metric("🎯 Top Accuracy", f"{(top_metrics.get('accuracy', 0.0) or 0.0) * 100:.1f}%")
        col3.metric("🏆 Top Team", f"{top_run.get('team_name', 'Unknown')} ({top_run.get('model_version', '')})")
        col4.metric("📊 Total Submissions", len(leaderboard))

    df = pd.DataFrame(rows)

    def _style_archival_row(row: pd.Series) -> List[str]:
        if row.get("Status") == "Archival":
            return ["color: #6b7280; background-color: #f3f4f6" for _ in row]
        return ["" for _ in row]

    styled_df = df.style.apply(_style_archival_row, axis=1)

    st.caption("💡 **Tip:** Click on any row in the table below to inspect its Confusion Matrix & Bloopers!")
    selection = st.dataframe(
        styled_df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"leaderboard_table_{dataset_config.id}_{stage}",
    )

    sel_state_key = f"selected_run_idx_{dataset_config.id}_{stage}"
    selected_idx = 0
    if selection:
        sel = getattr(selection, "selection", selection)
        if isinstance(sel, dict):
            selected_rows = sel.get("rows", [])
        else:
            selected_rows = getattr(sel, "rows", [])
        if selected_rows and len(selected_rows) > 0:
            row_clicked = selected_rows[0]
            if 0 <= row_clicked < len(inspectable_runs):
                selected_idx = row_clicked
                st.session_state[sel_state_key] = selected_idx
        elif sel_state_key in st.session_state:
            saved_idx = st.session_state[sel_state_key]
            if 0 <= saved_idx < len(inspectable_runs):
                selected_idx = saved_idx

    # Hill-climbing line chart
    st.subheader("📈 Hill-Climbing Progress Over Time")
    history = storage.get_history(
        stage=stage,
        dataset_id=dataset_config.id,
        split_version=split_filter,
    )
    chart_data = []
    for h in history:
        if not include_archival and (h.get("status") or "candidate").lower() == "archival":
            continue
        m = h.get("metrics", {}) or {}
        chart_data.append({
            "Submission": h.get("timestamp", "")[:16].replace("T", " "),
            "Team": h.get("team_name", "Team"),
            "F1-Score": round((m.get("f1", 0.0) or 0.0) * 100.0, 1),
            "Accuracy": round((m.get("accuracy", 0.0) or 0.0) * 100.0, 1),
        })

    if chart_data:
        chart_df = pd.DataFrame(chart_data)
        fig_line = px.line(
            chart_df,
            x="Submission",
            y="F1-Score",
            color="Team",
            markers=True,
            title="Team F1-Score Progress (%)",
        )
        st.plotly_chart(fig_line, use_container_width=True, key=f"progress_chart_{dataset_config.id}_{stage}")

    # Detailed inspection of selected run
    if inspectable_runs:
        st.divider()
        st.subheader("🔍 Run Deep Dive & Bloopers Inspection")

        chosen_idx = st.selectbox(
            "👉 Select a submission to inspect its Confusion Matrix & Bloopers:",
            options=list(range(len(inspectable_runs))),
            format_func=lambda i: inspectable_runs[i]["label"],
            index=selected_idx,
            key=f"select_run_sb_{dataset_config.id}_{stage}",
        )
        if chosen_idx != selected_idx:
            st.session_state[sel_state_key] = chosen_idx
            selected_idx = chosen_idx

        target_item = inspectable_runs[selected_idx]
        target_run = target_item["run"]
        run_id = target_run.get("id")

        if target_run.get("train_mix"):
            st.caption(f"🧪 **Train Mix:** `{target_run['train_mix']}`")

        notes = target_run.get("notes")
        if notes:
            st.info(f"📝 **Team Hypothesis & Experiment Notes:** {notes}")

        if target_run.get("prompt") or target_run.get("preset") or target_item.get("is_benchmark"):
            preset_key = target_run.get("preset", "flash_lite")
            api_type = GeminiBenchmarkRunner.BENCHMARK_PRESETS.get(preset_key, {}).get("api_type", "generate_content")
            prompt_text = target_run.get("prompt") or gemini_runner.get_default_prompt(stage, api_type=api_type)
            if prompt_text:
                with st.expander("📝 Gemini Prompt / Instructions Used", expanded=False):
                    st.code(prompt_text, language="text")

        if not target_item.get("is_benchmark") and run_id:
            with st.expander("🛠️ Coach Controls", expanded=False):
                if render_admin_gate(f"coach_run_{dataset_config.id}_{stage}_{run_id}"):
                    curr_status = (target_run.get("status") or "candidate").lower()
                    next_status = "archival" if curr_status == "candidate" else "candidate"
                    btn_label = (
                        "🗄️ Mark Run as Archival"
                        if next_status == "archival"
                        else "↩️ Restore Run to Candidate"
                    )
                    if st.button(
                        btn_label,
                        key=f"toggle_status_{dataset_config.id}_{stage}_{run_id}_{selected_idx}",
                    ):
                        storage.set_run_status(dataset_config.id, run_id, next_status)
                        st.rerun()

        if stage == "pipeline" and run_id:
            s1_art = storage.get_model_artifact_bytes(run_id, subdir="stage1")
            s2_art = storage.get_model_artifact_bytes(run_id, subdir="stage2")
            if s1_art or s2_art:
                dl_c1, dl_c2 = st.columns(2)
                if s1_art:
                    dl_c1.download_button(
                        "⬇️ Download Stage 1 Model (.zip)",
                        data=s1_art[1],
                        file_name=s1_art[0],
                        mime="application/zip",
                        key=f"dl_{dataset_config.id}_{stage}_{run_id}_s1_{selected_idx}",
                    )
                if s2_art:
                    dl_c2.download_button(
                        "⬇️ Download Stage 2 Model (.zip)",
                        data=s2_art[1],
                        file_name=s2_art[0],
                        mime="application/zip",
                        key=f"dl_{dataset_config.id}_{stage}_{run_id}_s2_{selected_idx}",
                    )
        elif run_id:
            artifact = storage.get_model_artifact_bytes(run_id)
            if artifact:
                st.download_button(
                    "⬇️ Download Saved Model (.zip)",
                    data=artifact[1],
                    file_name=artifact[0],
                    mime="application/zip",
                    key=f"dl_{dataset_config.id}_{stage}_{run_id}_{selected_idx}",
                )

        eff_subsets = _effective_subset_metrics(target_run)
        raw_errors = target_run.get("errors", []) or []
        avail_cohorts = set(eff_subsets.keys()) | {
            str(e.get("subset") or "default") for e in raw_errors
        }
        ordered_cohorts = [c for c in dataset_config.subsets if c in avail_cohorts] + sorted(
            c for c in avail_cohorts if c not in dataset_config.subsets
        )
        chosen_cohort = "overall"
        if ordered_cohorts:
            chosen_cohort = st.selectbox(
                "🔬 Inspect Cohort Breakdown",
                options=["overall"] + ordered_cohorts,
                format_func=lambda c: (
                    "Overall (All Test Images)"
                    if c == "overall"
                    else f"Cohort: {dataset_config.subsets[c].name} ({c})"
                    if c in dataset_config.subsets
                    else f"Cohort: {c}"
                ),
                key=f"deep_dive_cohort_{dataset_config.id}_{stage}_{selected_idx}",
            )

        col_cm, col_err = st.columns([1, 1])
        with col_cm:
            if chosen_cohort == "overall":
                cm_metrics = target_run.get("metrics", {}) or {}
            else:
                cm_metrics = eff_subsets.get(chosen_cohort, {}) or {}
                if cm_metrics.get("incomplete_stage"):
                    avail_st = cm_metrics.get("available_stage", "partial")
                    st.caption(f"⚠️ Partial cohort coverage ({avail_st} only in test set).")
            render_confusion_matrix(
                cm_metrics,
                pos_label=pos_label,
                neg_label=neg_label,
                key=f"board_cm_{dataset_config.id}_{stage}_{selected_idx}",
            )

            if stage == "pipeline":
                s1_cfg = dataset_config.stages.get("stage1")
                s2_cfg = dataset_config.stages.get("stage2")
                if chosen_cohort == "overall":
                    s1_m = target_run.get("stage1_metrics")
                    s2_m = target_run.get("stage2_metrics")
                else:
                    s1_m = (target_run.get("stage1_subset_metrics") or {}).get(chosen_cohort)
                    s2_m = (target_run.get("stage2_subset_metrics") or {}).get(chosen_cohort)
                if s1_m or s2_m:
                    sc1, sc2 = st.columns(2)
                    if s1_m and s1_cfg:
                        with sc1:
                            st.caption(f"**Stage 1 ({s1_cfg.name})**")
                            render_confusion_matrix(
                                s1_m,
                                pos_label=s1_cfg.pos_label,
                                neg_label=s1_cfg.neg_label,
                                key=f"board_cm_s1_{dataset_config.id}_{selected_idx}_{chosen_cohort}",
                            )
                    if s2_m and s2_cfg:
                        with sc2:
                            st.caption(f"**Stage 2 ({s2_cfg.name})**")
                            render_confusion_matrix(
                                s2_m,
                                pos_label=s2_cfg.pos_label,
                                neg_label=s2_cfg.neg_label,
                                key=f"board_cm_s2_{dataset_config.id}_{selected_idx}_{chosen_cohort}",
                            )

        with col_err:
            st.write("<b>Bloopers Gallery (Model Errors on Test Dataset):</b>", unsafe_allow_html=True)
            if not raw_errors:
                st.success("🎉 Perfect score! No errors found on the test dataset.")
            else:
                display_errors = (
                    raw_errors
                    if chosen_cohort == "overall"
                    else [e for e in raw_errors if (e.get("subset") or "default") == chosen_cohort]
                )
                if not display_errors:
                    st.info(f"No recorded mistakes for cohort `{chosen_cohort}`.")
                else:
                    st.caption(f"Showing up to 6 mistakes ({len(display_errors)} shown / {len(raw_errors)} recorded):")
                    err_cols = st.columns(min(3, len(display_errors)))
                    for idx, err in enumerate(display_errors[:6]):
                        ecol = err_cols[idx % len(err_cols)]
                        with ecol:
                            err_path = err.get("image_path")
                            conf = err.get("confidence")
                            conf_str = f" ({conf * 100:.1f}%)" if conf is not None else ""
                            sub_tag = f"[Cohort: {err.get('subset', 'default')}] "
                            st_tag = f"[{err['stage']}] " if err.get("stage") else ""
                            caption = f"{st_tag}{sub_tag}{err.get('error_type')}: True='{err.get('true_label')}', Pred='{err.get('predicted_label')}'{conf_str}"
                            if err_path and os.path.exists(err_path):
                                st.image(err_path, caption=caption, use_container_width=True)
                            else:
                                st.write(f"- {caption} ({err.get('filename')})")

def render_submit_tab(
    storage: StorageManager,
    evaluator: ModelEvaluator,
    dataset_config: DatasetConfig,
    dataset_mgr: DatasetManager,
    r2_sync: Optional[R2SyncManager] = None,
):
    st.header(f"📤 Submit Your Teachable Machine Model ({dataset_config.icon} {dataset_config.name})")

    with st.expander("❓ Exactly Which Export Option to Pick in Google Teachable Machine", expanded=True):
        st.markdown(
            """
            ### 🌟 Recommended Export: TensorFlow Lite (Floating point)
            Google Teachable Machine's legacy Keras (`.h5`) format has known graph incompatibilities with modern TensorFlow.  
            **Always use TensorFlow Lite:**

            1. In Teachable Machine, click **Export Model**.
            2. Click the **TensorFlow Lite** tab at the top.
            3. Select the **Floating point** radio button.
            4. Click **Download my model** (this will download a `.zip` containing `model_unquant.tflite` and `labels.txt`).
            5. Drop that downloaded `.zip` file below!

            ---
            *Why TensorFlow Lite?* It is a self-contained FlatBuffer model that runs 5x faster, uses less memory, and completely avoids Keras Python version incompatibilities.
            """
        )

    col1, col2 = st.columns(2)
    with col1:
        team_name = st.text_input("Team Name", placeholder="e.g., Team Kudzu Hunters")
        model_version = st.text_input("Model Version", placeholder="e.g., v1.2")
    stage_keys = list(dataset_config.stages.keys())
    with col2:
        stage = st.selectbox(
            "Which board are you submitting to?",
            options=stage_keys,
            format_func=lambda x: dataset_config.stages[x].name,
            key=f"submit_stage_{dataset_config.id}",
        )
        notes = st.text_input("Experiment Notes (What did you change?)", placeholder="e.g., Added 20 photos with sun glare and shadows")

    uploaded_zip = st.file_uploader("Upload Teachable Machine exported .zip", type=["zip"])

    sub_versions = dataset_mgr.get_subset_train_versions(stage)
    mix_options = [
        f"{sid}@v{v}"
        for sid, latest_v in sorted(sub_versions.items())
        for v in range(1, int(latest_v) + 1)
    ]
    mix_c1, mix_c2 = st.columns(2)
    with mix_c1:
        selected_mix_tags = st.multiselect(
            "Cohorts Used in Training (optional)",
            options=mix_options,
            key=f"submit_mix_ms_{dataset_config.id}_{stage}",
        )
    with mix_c2:
        custom_mix_note = st.text_input(
            "Custom Train Mix Note (optional)",
            placeholder="e.g., default@v2 + night@v1",
            key=f"submit_mix_txt_{dataset_config.id}_{stage}",
        )
    mix_parts = list(selected_mix_tags)
    if custom_mix_note.strip():
        mix_parts.append(custom_mix_note.strip())
    train_mix = " + ".join(mix_parts) if mix_parts else None

    if st.button("🚀 Run Evaluation & Post to Leaderboard", type="primary"):
        if not team_name:
            st.error("Please enter your Team Name.")
            return
        if not uploaded_zip:
            st.error("Please upload your exported model .zip file.")
            return

        with st.spinner("Unpacking model, loading locked test suite, and calculating ML metrics..."):
            try:
                if r2_sync is not None and r2_sync.is_configured():
                    ensure_dataset_synced(r2_sync, dataset_config.id)
                zip_bytes = uploaded_zip.read()
                run_id = f"run-{uuid.uuid4().hex[:8]}"
                save_dir = os.path.join(storage.models_dir, run_id)
                results = evaluator.evaluate_submission(zip_bytes, stage=stage, save_dir=save_dir)
                storage.save_model_artifact(run_id, zip_bytes)

                metrics = results["metrics"]
                errors = results["errors"]

                run_record = {
                    "id": run_id,
                    "dataset_id": dataset_config.id,
                    "split_version": dataset_config.split_version,
                    "status": "candidate",
                    "stage": stage,
                    "team_name": team_name,
                    "model_version": model_version or "v1.0",
                    "train_mix": train_mix,
                    "notes": notes,
                    "metrics": metrics,
                    "subset_metrics": results.get("subset_metrics", {}),
                    "errors": errors,
                    "artifacts": results.get("saved_artifacts", {}),
                }
                storage.save_run(run_record)

                st.success(
                    f"🎉 Evaluation Complete! F1-Score: {metrics['f1'] * 100:.1f}% | "
                    f"Accuracy: {metrics['accuracy'] * 100:.1f}%"
                )

                col_res1, col_res2 = st.columns([1, 1])
                sc = dataset_config.stages[stage]
                pos_label = sc.pos_label
                neg_label = sc.neg_label

                with col_res1:
                    render_confusion_matrix(
                        metrics,
                        pos_label=pos_label,
                        neg_label=neg_label,
                        key=f"submit_cm_{stage}",
                    )
                with col_res2:
                    st.write("<b>Your Model's Bloopers (Errors to study for next time):</b>", unsafe_allow_html=True)
                    if not errors:
                        st.balloons()
                        st.success("No mistakes! 100% test accuracy!")
                    else:
                        for err in errors[:3]:
                            caption = f"{err.get('error_type')}: True='{err.get('true_label')}', Pred='{err.get('predicted_label')}' ({err.get('confidence') * 100:.1f}% conf)"
                            if err.get("image_path") and os.path.exists(err.get("image_path")):
                                st.image(err.get("image_path"), caption=caption, width=200)
                            else:
                                st.write(f"- {caption} ({err.get('filename')})")

            except Exception as e:
                st.error(f"Evaluation Error: {str(e)}")

def render_pipeline_board(
    storage: StorageManager,
    evaluator: ModelEvaluator,
    dataset_config: DatasetConfig,
    dataset_mgr: Optional[DatasetManager] = None,
    r2_sync: Optional[R2SyncManager] = None,
):
    st.header("🏆 Field Robot Pipeline Simulation")
    st.markdown(
        """
        **End-to-End Robotics Test:** Combines your Stage 1 Filter (*"Is it a plant?"*) with your 
        Stage 2 Classifier (*"Is it invasive?"*) to test how your Lego robot performs in the wild!
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        team_name = st.text_input("Pipeline Team Name", placeholder="e.g., Terratron Champions")
        stage1_file = st.file_uploader("Upload Stage 1 Model (.zip)", type=["zip"], key=f"p_s1_{dataset_config.id}")
    with col2:
        version_label = st.text_input("Pipeline Run Label", placeholder="e.g., Robot Run 1")
        stage2_file = st.file_uploader("Upload Stage 2 Model (.zip)", type=["zip"], key=f"p_s2_{dataset_config.id}")

    notes = st.text_input(
        "Pipeline Experiment Notes (optional)",
        placeholder="e.g., Stage 1 trained on night+default, Stage 2 weighted on orchard blight",
        key=f"p_notes_{dataset_config.id}",
    )

    def _pipeline_mix_input(stage_key: str, label: str) -> str:
        if dataset_mgr is not None:
            sub_versions = dataset_mgr.get_subset_train_versions(stage_key)
            opts = [
                f"{sid}@v{v}"
                for sid, latest_v in sorted(sub_versions.items())
                for v in range(1, int(latest_v) + 1)
            ]
            chosen = st.multiselect(
                f"{label} Cohorts (optional)",
                options=opts,
                key=f"p_mix_ms_{dataset_config.id}_{stage_key}",
            )
            custom = st.text_input(
                f"{label} Custom Mix (optional)",
                key=f"p_mix_txt_{dataset_config.id}_{stage_key}",
            )
            parts = list(chosen)
            if custom.strip():
                parts.append(custom.strip())
            return " + ".join(parts)
        return st.text_input(
            f"{label} Train Mix (optional)",
            key=f"p_mix_txt_{dataset_config.id}_{stage_key}",
        ).strip()

    pm1, pm2 = st.columns(2)
    with pm1:
        s1_mix = _pipeline_mix_input("stage1", "Stage 1")
    with pm2:
        s2_mix = _pipeline_mix_input("stage2", "Stage 2")

    train_mix = " | ".join(
        part
        for part in [
            f"S1: {s1_mix}" if s1_mix else "",
            f"S2: {s2_mix}" if s2_mix else "",
        ]
        if part
    ) or None

    if st.button("🤖 Simulate Field Robot Test", type="primary"):
        if not stage1_file or not stage2_file:
            st.error("Please upload BOTH Stage 1 and Stage 2 models to test the pipeline.")
            return

        with st.spinner("Simulating robot traversal across field samples..."):
            try:
                if r2_sync is not None and r2_sync.is_configured():
                    ensure_dataset_synced(r2_sync, dataset_config.id)
                pe = PipelineEvaluator(evaluator)
                run_id = f"run-{uuid.uuid4().hex[:8]}"
                s1_bytes = stage1_file.read()
                s2_bytes = stage2_file.read()
                s1_save_dir = os.path.join(storage.models_dir, run_id, "stage1")
                s2_save_dir = os.path.join(storage.models_dir, run_id, "stage2")
                pipeline_run = pe.evaluate_pipeline(
                    s1_bytes,
                    s2_bytes,
                    stage1_save_dir=s1_save_dir,
                    stage2_save_dir=s2_save_dir,
                )
                storage.save_model_artifact(run_id, s1_bytes, subdir="stage1")
                storage.save_model_artifact(run_id, s2_bytes, subdir="stage2")
                pipeline_metrics = pipeline_run["metrics"]

                storage.save_run({
                    "id": run_id,
                    "dataset_id": dataset_config.id,
                    "split_version": dataset_config.split_version,
                    "status": "candidate",
                    "stage": "pipeline",
                    "team_name": team_name or "Terratron Robot",
                    "model_version": version_label or "Pipeline v1",
                    "notes": notes.strip() or "Cascaded Field Robot Test",
                    "train_mix": train_mix,
                    "stage1_train_mix": s1_mix or None,
                    "stage2_train_mix": s2_mix or None,
                    "metrics": pipeline_metrics,
                    "subset_metrics": pipeline_run.get("subset_metrics", {}),
                    "stage1_metrics": pipeline_run.get("stage1_metrics", {}),
                    "stage2_metrics": pipeline_run.get("stage2_metrics", {}),
                    "stage1_subset_metrics": pipeline_run.get("stage1_subset_metrics", {}),
                    "stage2_subset_metrics": pipeline_run.get("stage2_subset_metrics", {}),
                    "errors": pipeline_run["errors"],
                    "artifacts": {
                        "stage1": pipeline_run["stage1_result"].get("saved_artifacts", {}),
                        "stage2": pipeline_run["stage2_result"].get("saved_artifacts", {}),
                    },
                })

                st.success(
                    f"🎉 Field Robot Test Complete! Combined F1: {pipeline_metrics['f1'] * 100:.1f}% | "
                    f"Accuracy: {pipeline_metrics['accuracy'] * 100:.1f}% | "
                    f"Precision: {pipeline_metrics['precision'] * 100:.1f}% | "
                    f"Recall: {pipeline_metrics['recall'] * 100:.1f}%"
                )
                s1_acc = pipeline_metrics.get(
                    "stage1_acc", pipeline_run.get("stage1_metrics", {}).get("accuracy", 0.0)
                )
                s2_acc = pipeline_metrics.get(
                    "stage2_acc", pipeline_run.get("stage2_metrics", {}).get("accuracy", 0.0)
                )
                c1, c2 = st.columns(2)
                c1.metric("🌿 Stage 1 Accuracy", f"{s1_acc * 100:.1f}%")
                c2.metric("⚠️ Stage 2 Accuracy", f"{s2_acc * 100:.1f}%")

            except Exception as e:
                st.error(f"Pipeline Execution Error: {str(e)}")

    st.subheader("Field Robot Simulation Leaderboard")
    s2_stage = dataset_config.stages.get("stage2")
    pos_l = s2_stage.pos_label if s2_stage else "invasive"
    neg_l = f"not_{s2_stage.pos_label}" if s2_stage else "safe/harmless"
    render_board(
        storage,
        dataset_config=dataset_config,
        stage="pipeline",
        stage_name="Field Robot",
        pos_label=pos_l,
        neg_label=neg_l,
        r2_sync=r2_sync,
    )

STAGE_LABELS = {
    "intro": "🐱 Tutorial: Cat vs Not-Cat",
    "stage1": "🌿 Stage 1: Plant vs Not-Plant",
    "stage2": "⚠️ Stage 2: Invasive vs Non-Invasive",
}


def render_training_pack_download(
    dataset_mgr: DatasetManager,
    stage: str,
    label: str,
    key: str,
    empty_message: Optional[str] = None,
):
    pack_path = os.path.join(dataset_mgr.packs_dir, f"{stage}_train.zip")
    if not os.path.exists(pack_path) and dataset_mgr.r2_sync is not None and dataset_mgr.r2_sync.is_configured():
        dataset_mgr.r2_sync.ensure_training_pack_local(dataset_mgr.dataset_config.id, stage)
    if os.path.exists(pack_path):
        with open(pack_path, "rb") as f:
            st.download_button(
                label=label,
                data=f.read(),
                file_name=f"{stage}_train.zip",
                mime="application/zip",
                key=key,
            )
    else:
        st.info(
            empty_message
            or f"`{stage}_train.zip` has not been generated yet. Head to **🗂️ Dataset Manager** to upload photos and generate splits."
        )


def render_dataset_tab(
    dataset_mgr: DatasetManager,
    dataset_config: DatasetConfig,
    registry: DatasetRegistry,
    storage: Optional[StorageManager] = None,
):
    st.header(f"🗂️ Dataset Manager — {dataset_config.icon} {dataset_config.name}")
    st.caption(f"Dataset ID: `{dataset_config.id}` | Current Split Version: **v{dataset_config.split_version}**")

    flash_key = f"dataset_flash_{dataset_config.id}"
    flash = st.session_state.pop(flash_key, None)
    if flash:
        level, msg = flash
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    st.markdown(
        "Manage named dataset cohorts (subsets), upload new training photos with duplicate leakage protection, "
        "assign new photos to Train Only or Expand Test Set, and build blended training packs."
    )

    with st.expander("🏷️ Manage Cohorts (Subsets)", expanded=False):
        st.caption(
            "Group photos by collection batch, season, or condition (for example, `default` or `fall_2026`). "
            "Cohorts enable targeted blended training packs and per-cohort leaderboard breakdowns."
        )
        cohort_rows = [
            {"Slug": sid, "Display Name": sub.name}
            for sid, sub in dataset_config.subsets.items()
        ]
        st.dataframe(pd.DataFrame(cohort_rows), use_container_width=True, hide_index=True)

        with st.form(f"add_cohort_form_{dataset_config.id}", clear_on_submit=True):
            c_col1, c_col2 = st.columns(2)
            with c_col1:
                cohort_name = st.text_input(
                    "New Cohort Display Name",
                    placeholder="e.g., Fall 2026 Sunny Day",
                    key=f"new_cohort_name_{dataset_config.id}",
                )
            with c_col2:
                cohort_slug_input = st.text_input(
                    "Cohort Slug (optional, auto-slugified if blank)",
                    placeholder="e.g., fall_2026_sunny",
                    key=f"new_cohort_slug_{dataset_config.id}",
                )
            if st.form_submit_button("➕ Add Cohort"):
                resolved_slug = (
                    DatasetRegistry.slugify_subset(cohort_slug_input)
                    if cohort_slug_input.strip()
                    else DatasetRegistry.slugify_subset(cohort_name)
                )
                try:
                    updated_cfg = registry.add_subset(
                        dataset_config.id,
                        SubsetConfig(subset_id=resolved_slug, name=cohort_name.strip()),
                    )
                    dataset_config.subsets = updated_cfg.subsets
                    st.session_state[flash_key] = (
                        "success",
                        f"✅ Added cohort `{resolved_slug}` ({cohort_name.strip()}) to `{dataset_config.id}`!",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not add cohort: {exc}")

    stage_keys = list(dataset_config.stages.keys())
    subset_keys = list(dataset_config.subsets.keys()) or ["default"]
    st.subheader("📸 Upload Photos to Dataset")
    up_col1, up_col2, up_col3 = st.columns(3)
    with up_col1:
        upload_stage = st.selectbox(
            "Dataset Stage",
            options=stage_keys,
            format_func=lambda s: dataset_config.stages[s].name,
            key=f"dataset_upload_stage_{dataset_config.id}",
        )
    with up_col2:
        upload_class = st.selectbox(
            "Class Label",
            options=dataset_config.stages[upload_stage].classes,
            format_func=lambda c: c.replace("_", " ").title(),
            key=f"dataset_upload_class_{dataset_config.id}",
        )
    with up_col3:
        upload_subset = st.selectbox(
            "Cohort (Subset)",
            options=subset_keys,
            format_func=lambda sid: (
                f"{dataset_config.subsets[sid].name} ({sid})"
                if sid in dataset_config.subsets
                else sid
            ),
            key=f"dataset_upload_subset_{dataset_config.id}",
        )

    allow_soft_matches = False
    if is_admin_unlocked():
        allow_soft_matches = st.checkbox(
            "Allow soft near-matches (dHash 3–4) on upload",
            value=False,
            key=f"allow_soft_matches_{dataset_config.id}",
            help="Coach override: admits photos with dHash distance 3–4 to locked test photos; exact SHA-256 and near-identical (<= 2) remain strictly blocked.",
        )

    uploaded_photos = st.file_uploader(
        "Select photos to add (.jpg, .jpeg, .png, .webp)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key=f"dataset_photo_uploader_{dataset_config.id}",
    )

    if st.button("📤 Add Photos to Dataset", type="primary", key=f"add_photos_btn_{dataset_config.id}"):
        if not uploaded_photos:
            st.warning("Please select at least one photo to upload.")
        else:
            file_payload = [(f.name, f.read()) for f in uploaded_photos]
            dedup_threshold = 2 if (is_admin_unlocked() and allow_soft_matches) else 4
            saved_count, upload_errors = dataset_mgr.save_uploaded_images(
                upload_stage,
                upload_class,
                file_payload,
                subset=upload_subset,
                dedup_hamming_threshold=dedup_threshold,
            )
            if saved_count:
                st.success(
                    f"✅ Added {saved_count} photo(s) to `{upload_stage}/{upload_class}` (cohort `{upload_subset}`)! "
                    "Use **⚙️ Dataset Split & Lifecycle** below to assign them to Train Only or Expand Test Set."
                )
            dup_msgs = [
                err for err in upload_errors
                if err.startswith("Blocked duplicate") or err.startswith("Skipped near-duplicate")
            ]
            other_errs = [err for err in upload_errors if err not in dup_msgs]
            if dup_msgs:
                st.warning(
                    "⚠️ Test-leakage guard blocked/skipped potential duplicate photo(s):\n- "
                    + "\n- ".join(dup_msgs)
                )
            if other_errs:
                st.error("Skipped invalid file(s): " + "; ".join(other_errs))

    st.divider()
    stats = dataset_mgr.get_dataset_stats()

    st.subheader(f"📊 Current Raw Dataset Pool (`data/datasets/{dataset_config.id}/raw/`)")
    cols = st.columns(max(1, len(stage_keys)))
    for idx, skey in enumerate(stage_keys):
        sc = dataset_config.stages[skey]
        with cols[idx]:
            st.markdown(f"**{sc.name}**")
            st.write(f"- `{sc.pos_label}/`: **{stats.get(skey, {}).get(sc.pos_label, 0)}** photos")
            st.write(f"- `{sc.neg_label}/`: **{stats.get(skey, {}).get(sc.neg_label, 0)}** photos")
            if dataset_config.id == "tutorial_cat" and skey == "intro":
                if st.button("⚡ Fetch Cat vs. Not-Cat from Hugging Face", key="seed_hf_cat_btn"):
                    with st.spinner("Fetching samples from Hugging Face Datasets (Bingsu/Cat_and_Dog)..."):
                        intro_raw = os.path.join(dataset_mgr.raw_dir, "intro")
                        seed_res = seed_cat_dataset(target_dir=intro_raw)
                        if dataset_mgr.r2_sync is not None and dataset_mgr.r2_sync.is_configured():
                            for cls_name in sc.classes:
                                cls_dir = os.path.join(intro_raw, cls_name)
                                if os.path.isdir(cls_dir):
                                    for fname in os.listdir(cls_dir):
                                        fpath = os.path.join(cls_dir, fname)
                                        if os.path.isfile(fpath):
                                            dataset_mgr.r2_sync.push_file(
                                                f"datasets/{dataset_config.id}/raw/intro/{cls_name}/{fname}",
                                                fpath,
                                            )
                        st.success(f"Fetched {seed_res['cat_saved']} cats and {seed_res['not_cat_saved']} not-cats from {seed_res['source']}!")
                        st.rerun()

    st.divider()
    current_split = int(dataset_config.split_version or 1)
    pending_candidates: List[Dict[str, Any]] = []
    if storage is not None and current_split > 1:
        pending_candidates = [
            r
            for r in storage.load_history()
            if (r.get("dataset_id") or DatasetRegistry.infer_dataset_id(r.get("stage", ""))) == dataset_config.id
            and (r.get("status") or "candidate").lower() == "candidate"
            and int(r.get("split_version", 1) or 1) < current_split
        ]

    def _run_candidate_migration(target_split: int) -> Dict[str, Any]:
        progress_bar = st.progress(0.0, text=f"Re-evaluating active candidates for Split v{target_split}...")

        def _on_progress(done: int, total: int, msg: str) -> None:
            frac = (done / total) if total > 0 else 1.0
            progress_bar.progress(min(1.0, frac), text=f"({done}/{total}) {msg}")

        gemini_runner = GeminiBenchmarkRunner(dataset_config=dataset_config, r2_sync=dataset_mgr.r2_sync)
        return reevaluate_candidates_for_new_split(
            dataset_id=dataset_config.id,
            dataset_config=dataset_config,
            storage=storage,
            dataset_mgr=dataset_mgr,
            gemini_runner=gemini_runner,
            progress_callback=_on_progress,
        )

    if pending_candidates:
        st.warning(
            f"⚠️ **Pending Re-evaluations:** {len(pending_candidates)} active Candidate run(s) from earlier split "
            f"version(s) still need evaluation on **Split v{current_split}**."
        )
        if render_admin_gate(f"resume_reeval_{dataset_config.id}"):
            if st.button(
                "🔄 Resume Pending Re-evaluations",
                type="primary",
                key=f"resume_reeval_btn_{dataset_config.id}",
            ):
                if dataset_mgr.r2_sync is not None:
                    ensure_dataset_synced(dataset_mgr.r2_sync, dataset_config.id, force=True)
                mig_res = _run_candidate_migration(current_split)
                summary_msg = (
                    f"Split v{current_split} resume complete: re-evaluated {mig_res['reevaluated']}, "
                    f"skipped {mig_res['skipped_existing']}, archived {mig_res['archived_parents']} parent run(s)."
                )
                if mig_res["errors"]:
                    st.session_state[flash_key] = (
                        "warning",
                        f"⚠️ {summary_msg} Errors ({len(mig_res['errors'])}): {'; '.join(mig_res['errors'][:3])}",
                    )
                else:
                    st.session_state[flash_key] = ("success", f"✅ {summary_msg}")
                st.rerun()

    st.subheader("⚙️ Dataset Split & Lifecycle")
    st.write(
        "Assign newly uploaded photos either to **Train Only** (preserves the locked test set and current leaderboard) "
        "or **Expand Test Set** (adds ~30% of new photos to test, bumps Split Version, and re-evaluates active candidates)."
    )

    sp_col1, sp_col2 = st.columns(2)
    with sp_col1:
        stage_choice = st.selectbox(
            "Target Stage",
            options=["__all__"] + stage_keys,
            format_func=lambda s: "All Stages" if s == "__all__" else dataset_config.stages[s].name,
            key=f"split_target_stage_{dataset_config.id}",
        )
        target_stage = None if stage_choice == "__all__" else stage_choice
    with sp_col2:
        cohort_choice = st.selectbox(
            "Target Cohort",
            options=["__all__"] + subset_keys,
            format_func=lambda sid: (
                "All Cohorts (Mixed Raw Pool)"
                if sid == "__all__"
                else (f"{dataset_config.subsets[sid].name} ({sid})" if sid in dataset_config.subsets else sid)
            ),
            key=f"split_target_cohort_{dataset_config.id}",
        )
        target_cohort = None if cohort_choice == "__all__" else cohort_choice

    stage_has_test = dataset_mgr.has_test_set(stage=target_stage)
    test_ratio = st.slider(
        "Test Set Split Ratio (for Test Expansion / Initial Bootstrap)",
        min_value=0.15,
        max_value=0.40,
        value=0.30,
        step=0.05,
        key=f"test_ratio_{dataset_config.id}",
    )

    if st.button(
        "➕ Add New Photos to Train Only (Keep Test Set Locked)",
        type="primary" if stage_has_test else "secondary",
        disabled=not stage_has_test,
        key=f"train_only_split_{dataset_config.id}",
    ):
        try:
            with st.spinner("Processing new training photos and building cohort delta packs..."):
                summary = dataset_mgr.process_and_split_dataset(
                    test_ratio=test_ratio,
                    mode="train_only",
                    stage=target_stage,
                    subset=target_cohort,
                )
            new_train_total = sum(s.get("new_train_count", 0) for s in summary.values())
            st.session_state[flash_key] = (
                "success",
                f"✅ Added {new_train_total} new photo(s) to Train Only (Locked test set unchanged on Split v{dataset_mgr.get_split_version()}).",
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Could not run Train Only split: {exc}")

    if not stage_has_test:
        st.caption(
            "Train Only is disabled until the target stage(s) have an initial locked test set. "
            "Use the initial bootstrap button below first."
        )
        if st.button(
            "⚡ Bootstrap Initial 70/30 Split",
            type="primary",
            key=f"bootstrap_split_{dataset_config.id}",
        ):
            prev_split = int(dataset_config.split_version or 1)
            with st.spinner("Bootstrapping initial 70/30 split and generating cohort packs..."):
                summary = dataset_mgr.process_and_split_dataset(
                    test_ratio=test_ratio,
                    mode="expand_test",
                    stage=target_stage,
                    subset=target_cohort,
                )
                new_split = int(dataset_mgr.get_split_version())
                dataset_config.split_version = new_split
            new_train_total = sum(s.get("new_train_count", 0) for s in summary.values())
            new_test_total = sum(s.get("new_test_count", 0) for s in summary.values())
            msg = f"Initial split complete (Split v{new_split}): +{new_train_total} train, +{new_test_total} test photo(s)."
            if new_split > prev_split and storage is not None:
                mig_res = _run_candidate_migration(new_split)
                msg += (
                    f" Re-evaluated {mig_res['reevaluated']} candidate(s), "
                    f"archived {mig_res['archived_parents']} old run(s)."
                )
                if mig_res["errors"]:
                    st.session_state[flash_key] = (
                        "warning",
                        f"⚠️ {msg} Errors ({len(mig_res['errors'])}): {'; '.join(mig_res['errors'][:3])}",
                    )
                    st.rerun()
            st.session_state[flash_key] = ("success", f"✅ {msg}")
            st.rerun()
    else:
        with st.expander("⚠️ Coach Only: Expand Test Set (Bumps Split Version & Re-evaluates Candidates)", expanded=False):
            st.caption(
                "Adds newly uploaded photos across train/test using the ratio above, preserves all existing train/test assignments, "
                "increments `split_version` when test grows, and re-evaluates active Candidate models."
            )
            if render_admin_gate(f"expand_test_{dataset_config.id}"):
                if st.button(
                    "🔄 Expand Test Set (70/30 Split on New Photos)",
                    type="primary",
                    key=f"expand_test_btn_{dataset_config.id}",
                ):
                    prev_split = int(dataset_config.split_version or 1)
                    with st.spinner("Expanding split and generating cohort delta packs..."):
                        summary = dataset_mgr.process_and_split_dataset(
                            test_ratio=test_ratio,
                            mode="expand_test",
                            stage=target_stage,
                            subset=target_cohort,
                        )
                        new_split = int(dataset_mgr.get_split_version())
                        dataset_config.split_version = new_split
                    new_train_total = sum(s.get("new_train_count", 0) for s in summary.values())
                    new_test_total = sum(s.get("new_test_count", 0) for s in summary.values())
                    msg = f"Split v{new_split}: +{new_train_total} train, +{new_test_total} test photo(s)."
                    if new_split > prev_split and storage is not None:
                        mig_res = _run_candidate_migration(new_split)
                        msg += (
                            f" Re-evaluated {mig_res['reevaluated']} candidate(s), "
                            f"archived {mig_res['archived_parents']} old run(s)."
                        )
                        if mig_res["errors"]:
                            st.session_state[flash_key] = (
                                "warning",
                                f"⚠️ {msg} Errors ({len(mig_res['errors'])}): {'; '.join(mig_res['errors'][:3])}",
                            )
                            st.rerun()
                    st.session_state[flash_key] = ("success", f"✅ {msg}")
                    st.rerun()

    st.divider()
    st.subheader("📦 Blended Training Pack Builder")
    st.caption(
        "Choose cumulative cohort versions (or `0` to exclude) for each stage, preview class & cohort balance locally, "
        "and build a downloadable `.zip` pack without downloading unused cohorts."
    )
    for skey in stage_keys:
        sc = dataset_config.stages[skey]
        with st.container(border=True):
            st.markdown(f"#### {sc.name} (`{skey}`)")
            avail_versions = dataset_mgr.get_subset_train_versions(skey)
            if not avail_versions:
                render_training_pack_download(
                    dataset_mgr,
                    stage=skey,
                    label=f"📥 Download {sc.name} Pack (.zip)",
                    key=f"dl_admin_{dataset_config.id}_{skey}",
                    empty_message=f"{sc.name} training pack not generated yet.",
                )
            else:
                ordered_sids = [sid for sid in dataset_config.subsets if sid in avail_versions] + [
                    sid for sid in avail_versions if sid not in dataset_config.subsets
                ]
                selected_mix: Dict[str, int] = {}
                c_cols = st.columns(min(3, max(1, len(ordered_sids))))
                for idx, sid in enumerate(ordered_sids):
                    max_ver = int(avail_versions[sid])
                    label_name = dataset_config.subsets[sid].name if sid in dataset_config.subsets else sid
                    with c_cols[idx % len(c_cols)]:
                        chosen_ver = st.selectbox(
                            f"{label_name} (`{sid}`)",
                            options=list(range(0, max_ver + 1)),
                            index=max_ver,
                            format_func=lambda v: "0 (Exclude)" if v == 0 else f"v{v} (Through v{v})",
                            key=f"blend_ver_{dataset_config.id}_{skey}_{sid}",
                        )
                        if chosen_ver > 0:
                            selected_mix[sid] = int(chosen_ver)

                preview = dataset_mgr.get_blended_pack_preview(skey, selected_mix)
                total_imgs = int(preview.get("total_images", 0))
                if total_imgs <= 0:
                    st.info("Select at least one cohort version > 0 to preview balance and build a training pack.")
                else:
                    mix_str = " + ".join(f"{sid}@v{ver}" for sid, ver in sorted(selected_mix.items()))
                    st.markdown(f"**Cohort Balance Preview** — Total: **{total_imgs}** training photos (`{mix_str}`)")
                    preview_rows = []
                    for sid, info in preview.get("subsets", {}).items():
                        row_d: Dict[str, Any] = {
                            "Cohort": f"{dataset_config.subsets[sid].name} ({sid})" if sid in dataset_config.subsets else sid,
                            "Version": f"v{info['version']}",
                            "Images": info["count"],
                            "Share": f"{info['share_pct']:.1f}%",
                        }
                        for cls_name, cls_cnt in info.get("classes", {}).items():
                            row_d[cls_name] = cls_cnt
                        preview_rows.append(row_d)
                    st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

                    cache_key = f"blended_pack_{dataset_config.id}_{skey}"
                    if st.button(
                        "🔨 Build Blended Pack (.zip)",
                        type="primary",
                        key=f"build_blend_btn_{dataset_config.id}_{skey}",
                    ):
                        with st.spinner(f"Building blended training pack ({mix_str})..."):
                            zip_bytes, built_label = dataset_mgr.build_blended_training_pack(skey, selected_mix)
                            st.session_state[cache_key] = (zip_bytes, built_label)

                    cached_pack = st.session_state.get(cache_key)
                    if isinstance(cached_pack, tuple) and len(cached_pack) == 2:
                        zip_bytes, built_label = cached_pack
                        if built_label != mix_str:
                            st.caption(
                                f"Note: Cached download below was built for `{built_label}`. "
                                f"Click **🔨 Build Blended Pack (.zip)** to rebuild for `{mix_str}`."
                            )
                        else:
                            st.caption(
                                f"Ready: `{built_label}` — select or enter `{built_label}` as Train Mix on **📤 Submit Model**."
                            )
                        safe_fname = f"{skey}__{built_label.replace(' + ', '__').replace('@', '_')}_train.zip"
                        st.download_button(
                            label=f"📥 Download {sc.name} Blended Pack ({built_label})",
                            data=zip_bytes,
                            file_name=safe_fname,
                            mime="application/zip",
                            key=f"dl_blend_{dataset_config.id}_{skey}",
                        )

    st.divider()
    with st.expander("🤖 Coach Reference: Gemini Foundation Model Benchmarks", expanded=False):
        st.write(
            "Run **Gemini 3.5 Flash-Lite**, **Gemini 3.8 Flash**, and/or **Gemini Decision 1 (Decisions API)** "
            "across the locked test set to establish reference bars on the Leaderboard. "
            "Results are cached per dataset/stage and synced to R2 when configured."
        )
        if render_admin_gate(f"gemini_{dataset_config.id}"):
            api_key_input = st.text_input(
                "Gemini API Key (optional if set in .streamlit/secrets.toml or GEMINI_API_KEY)",
                type="password",
                key=f"gemini_key_{dataset_config.id}",
            )
            b_col1, b_col2 = st.columns(2)
            with b_col1:
                bench_stage = st.selectbox(
                    "Stage to benchmark",
                    options=stage_keys,
                    format_func=lambda s: dataset_config.stages[s].name,
                    key=f"bench_stage_{dataset_config.id}",
                )
            with b_col2:
                preset_options = ["all"] + list(GeminiBenchmarkRunner.BENCHMARK_PRESETS.keys())
                bench_preset = st.selectbox(
                    "Gemini Benchmark Model / API",
                    options=preset_options,
                    format_func=lambda p: (
                        "All 3 Benchmarks (Flash-Lite + Flash + Decision 1)"
                        if p == "all"
                        else f"{GeminiBenchmarkRunner.BENCHMARK_PRESETS[p]['label']} ({GeminiBenchmarkRunner.BENCHMARK_PRESETS[p]['model']})"
                    ),
                    key=f"bench_preset_{dataset_config.id}",
                )

            preview_runner = GeminiBenchmarkRunner(
                api_key=api_key_input or None,
                dataset_config=dataset_config,
                r2_sync=dataset_mgr.r2_sync,
            )
            custom_prompt: Optional[str] = None
            if bench_preset == "all":
                st.markdown("**📝 Prompts / Instructions Sent to Gemini:**")
                st.caption("VLM System Instruction (used by Flash-Lite & Flash):")
                st.code(preview_runner.get_default_prompt(bench_stage, api_type="generate_content"), language="text")
                st.caption("Decisions API Instructions & Criteria (used by Decision 1):")
                st.code(preview_runner.get_default_prompt(bench_stage, api_type="decisions"), language="text")
            else:
                api_type = GeminiBenchmarkRunner.BENCHMARK_PRESETS[bench_preset]["api_type"]
                default_prompt = preview_runner.get_default_prompt(bench_stage, api_type=api_type)
                prompt_label = (
                    "📝 Decisions API Instructions (editable)"
                    if api_type == "decisions"
                    else "📝 VLM System Instruction Prompt (editable)"
                )
                if api_type == "decisions":
                    spec = preview_runner.get_decision_spec(bench_stage)
                    default_prompt = spec.get("instructions", "")
                    st.caption("Decisions API Criteria:")
                    st.json(spec.get("criteria", {}))
                custom_prompt = st.text_area(
                    prompt_label,
                    value=default_prompt,
                    height=110,
                    key=f"gemini_prompt_{dataset_config.id}_{bench_stage}_{bench_preset}",
                )

            if st.button("⚡ Run Gemini Benchmark & Cache", type="secondary", key=f"run_gemini_{dataset_config.id}"):
                targets = list(GeminiBenchmarkRunner.BENCHMARK_PRESETS.keys()) if bench_preset == "all" else [bench_preset]
                with st.spinner("Connecting to Gemini API and running benchmark evaluation..."):
                    try:
                        runner = GeminiBenchmarkRunner(
                            api_key=api_key_input or None,
                            dataset_config=dataset_config,
                            r2_sync=dataset_mgr.r2_sync,
                        )
                        for target_preset in targets:
                            bench_res = runner.evaluate_stage_benchmark(
                                stage=bench_stage,
                                test_images_dir=dataset_mgr.test_dir,
                                preset=target_preset,
                                custom_prompt=custom_prompt,
                            )
                            st.success(
                                f"✅ {bench_res['model_name']} Recorded! "
                                f"F1: {bench_res['metrics']['f1'] * 100:.1f}% | Accuracy: {bench_res['metrics']['accuracy'] * 100:.1f}%"
                            )
                            st.json(bench_res["metrics"])
                    except Exception as e:
                        st.error(f"Gemini Benchmark Error: {str(e)}")


def render_sidebar(r2_sync: R2SyncManager, registry: DatasetRegistry) -> DatasetConfig:
    st.sidebar.header("📂 Datasets")
    datasets = registry.list_datasets()
    ds_map = {d.id: d for d in datasets}
    ds_ids = [d.id for d in datasets]

    default_id = st.session_state.get("active_dataset_id", ds_ids[0])
    if default_id not in ds_map:
        default_id = ds_ids[0]

    selected_id = st.sidebar.selectbox(
        "Active Dataset",
        options=ds_ids,
        index=ds_ids.index(default_id),
        format_func=lambda did: f"{ds_map[did].icon} {ds_map[did].name}",
        key="sidebar_dataset_selector",
    )
    st.session_state["active_dataset_id"] = selected_id
    active_dataset = ds_map[selected_id]

    with st.sidebar.expander("➕ Create New Dataset", expanded=False):
        with st.form("create_dataset_form"):
            new_name = st.text_input("Dataset Name", placeholder="e.g., Waste Sorter")
            new_slug_raw = st.text_input("Dataset Slug (optional)", placeholder="auto-generated if blank")
            new_icon = st.text_input("Icon Emoji", value="📦")
            new_desc = st.text_input("Description", placeholder="Short description of the challenge")
            num_stages = st.radio("Number of Stages", options=[1, 2], horizontal=True)

            st.markdown("**Stage 1**")
            s1_name = st.text_input("Stage 1 Name", value="Stage 1: Primary Classifier")
            s1_pos = st.text_input("Stage 1 Positive Label", value="target")
            s1_neg = st.text_input("Stage 1 Negative Label", value="other")

            s2_name = st.text_input("Stage 2 Name (if 2 stages)", value="Stage 2: Fine Classifier")
            s2_pos = st.text_input("Stage 2 Positive Label", value="positive")
            s2_neg = st.text_input("Stage 2 Negative Label", value="negative")
            enable_pipeline = st.checkbox("Enable Cascaded Pipeline Board (2-stage only)", value=False)

            submitted = st.form_submit_button("Create Dataset")
            if submitted:
                try:
                    slug = (new_slug_raw.strip() or DatasetRegistry.slugify(new_name))
                    DatasetRegistry.validate_slug(slug)
                    if slug in ds_map:
                        st.error(f"Dataset '{slug}' already exists.")
                    elif not new_name.strip():
                        st.error("Dataset Name is required.")
                    else:
                        stages = {
                            "stage1": StageConfig(
                                stage_id="stage1",
                                name=s1_name.strip() or "Stage 1",
                                pos_label=DatasetRegistry.slugify(s1_pos),
                                neg_label=DatasetRegistry.slugify(s1_neg),
                            )
                        }
                        if num_stages == 2:
                            stages["stage2"] = StageConfig(
                                stage_id="stage2",
                                name=s2_name.strip() or "Stage 2",
                                pos_label=DatasetRegistry.slugify(s2_pos),
                                neg_label=DatasetRegistry.slugify(s2_neg),
                            )
                        created = DatasetConfig(
                            id=slug,
                            name=new_name.strip(),
                            icon=new_icon.strip() or "📦",
                            description=new_desc.strip(),
                            stages=stages,
                            has_pipeline=(num_stages == 2 and enable_pipeline),
                            split_version=1,
                        )
                        registry.register_dataset(created)
                        st.session_state["active_dataset_id"] = created.id
                        st.success(f"Created dataset '{created.name}'!")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not create dataset: {exc}")

    st.sidebar.divider()
    st.sidebar.subheader("☁️ Storage & Sync")
    if r2_sync.is_configured():
        st.sidebar.success(f"R2 Connected (`{r2_sync.bucket}`)")
        if r2_sync.last_sync_at:
            st.sidebar.caption(f"Last sync: {r2_sync.last_sync_at[:19].replace('T', ' ')} ({r2_sync.last_sync_status})")
        if r2_sync.last_sync_error:
            st.sidebar.warning(f"Sync warning: {r2_sync.last_sync_error}")
        if st.sidebar.button("🔄 Sync Now", key="sidebar_sync_now"):
            r2_sync.pull_metadata()
            ensure_dataset_synced(r2_sync, active_dataset.id, force=True)
            st.rerun()
    else:
        st.sidebar.info("Local Storage Mode (R2 not configured)")

    return active_dataset


def main():
    st.set_page_config(
        page_title="MIPS: Machine Learning Leaderboard",
        page_icon="🌿",
        layout="wide",
    )
    r2_sync = get_r2_sync()
    registry = DatasetRegistry(datasets_dir="data/datasets", r2_sync=r2_sync)
    active_dataset = render_sidebar(r2_sync, registry)
    ensure_dataset_synced(r2_sync, active_dataset.id)

    st.title(f"{active_dataset.icon} MIPS: {active_dataset.name}")
    subtitle = active_dataset.description or "First Lego League (FLL) Team 🤖 | Machine Learning Experiment Tracker & Leaderboards"
    st.caption(f"{subtitle} | Split v{active_dataset.split_version}")

    storage = StorageManager(r2_sync=r2_sync)
    dataset_mgr = DatasetManager(dataset_config=active_dataset, r2_sync=r2_sync)
    evaluator = ModelEvaluator(test_dataset_dir=dataset_mgr.test_dir, dataset_config=active_dataset)

    stage_items = list(active_dataset.stages.items())
    tab_labels = [sc.name for _, sc in stage_items]
    if active_dataset.has_pipeline:
        tab_labels.append("🏆 Field Robot Pipeline")
    tab_labels.extend(["📤 Submit Model", "🗂️ Dataset Manager"])

    tabs = st.tabs(tab_labels)
    tab_idx = 0

    for skey, sc in stage_items:
        with tabs[tab_idx]:
            if active_dataset.id == "tutorial_cat" and skey == "intro":
                st.markdown(
                    """
                    > **Welcome to the MIPS Machine Learning Tutorial!** 🎓  
                    > Practice the entire machine learning workflow using the **Cat vs. Not-Cat** dataset before moving to invasive plants.  
                    > 
                    > ⚠️ **Important Step for Google Teachable Machine:**  
                    > Teachable Machine accepts **image files**, not `.zip` files!  
                    > 1. **Download & UNZIP** `intro_train.zip` on your computer (double-click it to extract the `cat` and `not_cat` folders).  
                    > 2. Open [Google Teachable Machine (Image Project)](https://teachablemachine.withgoogle.com/).  
                    > 3. Name your classes `cat` and `not_cat`, then drag/upload the images from each folder into its matching class.  
                    > 4. Click **Train Model**, then **Export Model**:  
                    >    - Choose **TensorFlow Lite** tab $\\rightarrow$ select **Floating point** $\\rightarrow$ **Download my model**.  
                    >    - *(Avoid Keras, TensorFlow.js, SavedModel, or EdgeTPU).*  
                    > 5. Upload that downloaded `.zip` file in the **📤 Submit Model** tab to evaluate!
                    """
                )
            render_training_pack_download(
                dataset_mgr,
                stage=skey,
                label=f"📥 Download {sc.name} Training Pack ({skey}_train.zip)",
                key=f"dl_{active_dataset.id}_{skey}_tab",
            )
            render_board(
                storage,
                dataset_config=active_dataset,
                stage=skey,
                stage_name=sc.name,
                pos_label=sc.pos_label,
                neg_label=sc.neg_label,
                r2_sync=r2_sync,
            )
        tab_idx += 1

    if active_dataset.has_pipeline:
        with tabs[tab_idx]:
            render_pipeline_board(
                storage,
                evaluator,
                dataset_config=active_dataset,
                dataset_mgr=dataset_mgr,
                r2_sync=r2_sync,
            )
        tab_idx += 1

    with tabs[tab_idx]:
        render_submit_tab(storage, evaluator, dataset_config=active_dataset, dataset_mgr=dataset_mgr, r2_sync=r2_sync)
    tab_idx += 1

    with tabs[tab_idx]:
        render_dataset_tab(dataset_mgr, dataset_config=active_dataset, registry=registry, storage=storage)


if __name__ == "__main__":
    main()
