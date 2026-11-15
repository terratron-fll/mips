# Dataset Subsets, Blended Training Packs, Per-Subset Evaluation, Duplicate Leakage Guard, and Candidate/Archival Lifecycle

* **Author:** Chetan Ahuja
* **Status:** Proposed
* **Date:** 2026-11-14

--------------------------------------------------------------------------------

## Overview

**MIPS** (*Model for Invasive Plant Species Detection*) is a Streamlit classroom model-training and leaderboard application built on Teachable Machine Keras `.zip` exports and backed by local disk (`data/datasets/<dataset_id>/...`, including local-only `train_dataset/` excluded from cloud sync) and Cloudflare **R2** object storage (`datasets/<dataset_id>/...` and bucket-scoped `runs/<run_id>.json`, alongside cached **Gemini baselines** stored in `data/gemini_cache/<dataset_id>/<stage>.json`). Each dataset defines one or more classification **stages** — for example, `Stage 1: Plant Detector` (`plant` vs. `not_plant`) and `Stage 2: Species Classifier` (plant species classes). Students submit either a single-stage `.zip` model or a two-stage **`Field Robot Pipeline`** pair that chains a Stage 1 `.zip` detector with a Stage 2 `.zip` classifier. Throughout this document, **cohort** is the UI label for an internal **subset**, and **coach** denotes an instructor authenticated via the `GEMINI_ADMIN_PASSWORD` Admin Unlock gate.

Students working on the same dataset (such as `Invasive Plants`) need a way to organize training and test images into named photo cohorts — such as `maine`, `all_us`, `rare_plants`, and `glare_hard_cases` — without splitting into disconnected leaderboards. This design adds intra-dataset subsets with per-`(stage, subset)` training versioning, immutable per-version training archives that blend into student downloads, an upload duplicate leakage guard, single-pass evaluation across combined and per-subset test sets, and a coach-managed `Candidate` vs. `Archival` model lifecycle.

--------------------------------------------------------------------------------

## The Problem

MIPS currently supports only two extremes:
1. **Separate datasets per experiment:** Creating `Maine`, `All-US`, and `Rare Plants` as separate datasets isolates their leaderboards and locked test sets. Students cannot compare models side-by-side or blend training images across cohorts.
2. **One flat pool inside a dataset:** Putting every photo into a single dataset merges all regions and edge cases together. Students cannot download cohort-specific training packs, measure how a model performs on hard cases or rare species, or track which training data mix produced each model.

Under the existing storage layout (`raw/<stage>/<class>/` holding `896px` source JPEGs, local-only `train_dataset/` holding `448px` training JPEGs, `training_packs/` holding `.zip` archives of `448px` JPEGs, `test_dataset/<stage>/<class>/` holding locked `448px` test JPEGs, `runs/<run_id>.json` and `leaderboard_history.json` storing student evaluation records on a `[0.0, 1.0]` metric scale, and `data/gemini_cache/<dataset_id>/<stage>.json` storing cached Gemini API reference benchmarks per prompt preset), MIPS also lacks two safeguards:
* It cannot prevent students from uploading copies of locked test images into training pools or running **"Add to Train Only"** before a stage has a test set.
* It provides no workflow for coaches to separate contender models from older experiments and re-score contenders when a test suite expands.

--------------------------------------------------------------------------------

## Goals

* **Intra-dataset named subsets:** Support creating and selecting named photo cohorts (such as `maine`, `all_us`, `rare_plants`, and `glare_hard_cases`) inside any dataset while sharing the dataset's stage definitions and class labels.
* **Per-`(stage, subset)` training versions and blended packs:** Publish immutable per-version **delta packs** (archives holding only newly added training images for one stage, subset, and version, distinct from cumulative `subset@vN` recipe tags such as `maine@v2`). Assemble single-subset or blended `.zip` packs (an unweighted union of image files without resampling) from local or R2 delta archives alongside a Cohort Balance Preview showing image counts and percentage share per cohort.
* **Training mix provenance (`Train Mix`):** Let students record which `subset@vN` recipe (and Stage 1 / Stage 2 mixes plus notes for `Field Robot Pipeline` runs) produced each submission, and display those tags on leaderboards.
* **Upload duplicate leakage guard:** Compare perceptual **dHash** values (64-bit perceptual difference hashes compared by bit Hamming distance) and `SHA-256` byte hashes on upload against existing test images across all stages and subsets in the dataset. Always block exact/near-exact test matches (`SHA-256` or `dHash <= 2`), skip soft near-matches (`dHash` 3–4) unless overridden by an unlocked coach, and disable **"Add to Train Only"** per stage until every class in that stage has test images.
* **Single-pass combined and per-subset evaluation:** Evaluate submitted single-stage `.zip` models and `Field Robot Pipeline` pairs once across the locked test set on the canonical `[0.0, 1.0]` metric scale to record overall and per-subset evaluation metrics (plus confusion counts), retain stratified per-subset **bloopers** (highest-confidence misclassified test images) for **Run Deep Dive** (the per-run scorecard, confusion matrix, and mistake-inspection view), and rank leaderboards by Overall or any individual subset.
* **Coach-managed `Candidate` vs. `Archival` lifecycle and additive test expansion:** Let unlocked coaches toggle runs between `Candidate` and `Archival` (timestamp-merged across sessions), render `Archival` rows with muted gray-out styling below `Candidate` rows, keep existing `v1..vN` test images locked during coach-gated additive expansion (splitting only new unassigned photos `70/30`), re-evaluate active `Candidate` `.zip` models (both single-stage and `Field Robot Pipeline` pairs) against `Test v{N+1}` into new `v{N+1}` `Candidate` records referencing the original `.zip` artifacts (zero duplicate `.zip` uploads), and transition prior `v1..vN` runs and prior `v1..vN` Gemini baselines to `Archival`.

--------------------------------------------------------------------------------

## Non-Goals

* **Pack size caps or resampling:** This design does not cap total pack image counts, oversample small subsets, or rebalance classes/cohorts inside blended training packs.
* **Automated `Candidate` caps or age/count pruning rules:** Per-team `Candidate` count limits and age-based or count-based pruning rules are excluded; coaches curate contenders in person.
* **Cross-dataset subsets:** Each subset belongs to one `dataset_id` and cannot span multiple datasets with different labels.
* **Multi-subset membership for one image:** Each uploaded photo belongs to exactly one subset so per-subset training versions and test scores remain unambiguous.

--------------------------------------------------------------------------------

## Open Questions

None. All product decisions from [concepts_brief.md](../../../concepts_brief.md) were resolved prior to drafting, with three architectural refinements incorporated into this specification: (1) deriving cumulative `@vN` files from manifest entries plus immutable delta packs instead of storing cumulative `"snapshots"` arrays; (2) splitting upload duplicate handling into always-blocked exact/near-exact matches (`SHA-256` or `dHash <= 2`) vs. coach-overridable soft near-matches (`dHash` 3–4); and (3) reusing original `.zip` artifacts by reference ID across `v{N+1}` `Candidate` re-evaluations and caching per-image Gemini predictions across split expansions.

--------------------------------------------------------------------------------

## Critical User Journeys (CUJs)

### CUJ 1: Student Uploads Photos to a Named Subset with Duplicate Guard
* **Given:** A dataset (`Invasive Plants`) exists with or without an initial test set, and a student opens **Dataset Manager** and selects a target stage, class label, and subset (for example `maine`, or creates `rare_plants`).
* **When:**
  * The student selects a batch of photos, uploads them into the chosen stage, class, and cohort, and runs a split action (`"Expand Test Set (70/30)"` when initializing a stage's test set; `"Add to Train Only"` when adding subsequent training data).
* **Then:**
  * If any class in that stage still lacks test images, the UI disables **"Add to Train Only"** so the student runs the open `70/30` initial split to establish test coverage (`@v1` and initial test images; if another stage already had test images, the dataset test version advances to `v{N+1}` and re-evaluates active `Candidate` runs while archiving prior `Candidate` runs and Gemini baselines). Once every class in the stage has test coverage, further `"Expand Test Set (70/30)"` actions require Coach Unlock.
  * Incoming photos matching any existing test image across any stage or subset in the dataset trigger duplicate checks: exact/hard matches (`SHA-256` or `dHash <= 2`) are always blocked, while soft near-matches (`dHash` 3–4) are skipped with a warning naming the file and matched test image unless an unlocked coach explicitly checks **"Allow soft near-matches (`dHash 3–4`) on upload"** (intended for visually similar distinct field specimens, never copies of test photos).
  * Accepted photos are EXIF-oriented and saved immediately as immutable raw files tagged with the target subset without mutating the manifest during upload; splitting increments that `(stage, subset)` training version (establishing `@v1` initially, or `@vN -> @v{N+1}`).

### CUJ 2: Student Builds & Downloads a Blended Training Pack
* **Given:** Multiple subsets (`maine@v2`, `all_us@v1`, `rare_plants@v1`) have generated training delta packs in local storage or Cloudflare R2 for a stage.
* **When:** A student opens the **Blended Training Pack Builder**, selects one or more subset checkboxes along with each subset's target cumulative version (`@v1..@vN`, defaulting to the latest version), previews the Cohort Balance table (computed from local manifest metadata without downloading zip archives), and clicks **Download Training Pack**.
* **Then:** MIPS fetches any missing delta archives from R2 (falling back to the legacy `<stage>_train.zip` pack by stem name when migrating pre-subset datasets), merges their image files into one temporary disk-backed `.zip` archive named and labeled in the UI with the selected recipe (`maine@v2 + all_us@v1`), and serves it for download.

### CUJ 3: Student Submits a Single-Stage Model or Pipeline Pair & Ranks by Subset
* **Given:** A student trains a Teachable Machine `.zip` model (or a Stage 1 + Stage 2 pair for `Field Robot Pipeline`) and opens **Submit Model** or **Field Robot Pipeline**.
* **When:** They record the optional training mix tag (choosing from a `subset@vN` selector or entering custom text, or recording Stage 1 / Stage 2 mixes plus notes for a Pipeline submission), upload their `.zip` file(s), and run evaluation.
* **Then:**
  * Evaluation runs once over the locked combined test set, records overall and per-subset `[0.0, 1.0]` evaluation metrics and confusion counts (flagging subsets present in only one Pipeline stage as `Incomplete (1 stage only)` with that stage's available scorecard rather than zero-multiplying missing stage metrics), retains a stratified budget of bloopers per subset so minority-cohort mistakes are preserved, and saves the run with `Candidate` status alongside the uploaded `.zip` artifact(s).
  * On the leaderboard, users can filter by test split version or `"Include Archival"`, rank runs by **Overall** or any **individual subset** (runs containing scores for the selected subset rank ahead of runs lacking it, with complete two-stage subset runs outranking single-stage `Incomplete` rows), and inspect per-subset scorecards, confusion matrices, and bloopers in **Run Deep Dive**.

### CUJ 4: Coach Manages `Candidate`/`Archival` Status & Runs Additive Test Expansion
* **Given:** The leaderboard holds runs on `Test v1` (some curated as `Candidate` by coaches, older ones in `Archival`, plus `v1` cached Gemini reference benchmarks). New unassigned photos await splitting.
* **When:**
  * An unlocked coach toggles runs between `Candidate` and `Archival`.
  * An unlocked coach triggers **Expand Test Set (`70/30`, creates `Test v2`)**.
* **Then:**
  * Lifecycle toggles persist locally, merge by latest timestamp per run into R2's shared lifecycle overlay, and render `Archival` runs (and `Archival` Gemini baselines) with muted gray-out styling below `Candidate` runs.
  * Existing `v1..vN` test images remain locked in `Test v{N+1}`, while newly uploaded unassigned photos are shuffled deterministically per `(stage, class)` and split `70/30` between train and test (guaranteeing at least one test image whenever an empty-test class receives photos).
  * Active `Candidate` `.zip` models (single-stage and `Field Robot Pipeline` pairs) run model inference against `Test v{N+1}` into new `v{N+1}` `Candidate` records referencing the original artifact (zero duplicate `.zip` uploads).
  * Each parent run moves to `Archival` immediately after its `v{N+1}` child record is saved, followed by a final archival sweep across all non-failed prior student runs and prior `v1..vN` Gemini baselines; **"Resume Pending Re-evaluations"** deduplicates already-migrated children by parent ID to recover any interrupted batch idempotently, and subsequent Gemini API runs reuse cached per-image predictions for locked `v1..vN` images so only newly added test photos call the Gemini API.

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

### 1. System Architecture & Data Flow

```text
  Student / Coach UI (app.py)
     │
     ├──► Upload Photos (Student or Coach)
     │      └─► DatasetManager: pull split manifest; EXIF-orient; dedup;
     │          always block SHA-256 / dHash <= 2, skip dHash 3-4
     │          unless Coach override; write raw/<stage>/<class>/
     │          (immutable raw JPEG; zero upload manifest writes)
     │
     ├──► Split Batch (Student initial 70/30; Coach Expand 70/30)
     │      ├─► DatasetManager: pull manifest & config; train-only
     │      │   OR additive 70/30 on unassigned photos;
     │      │   write non-empty delta .zips -> R2
     │      └─► When test set grows (core/lifecycle.py orchestrator):
     │            ├─► Evaluator / Pipeline: re-score active Candidates
     │            ├─► Gemini cache: archive prior split baselines
     │            └─► Archive prior parents after each child + sweep
     │
     ├──► Blended Training Pack Builder
     │      ├─► Local Preview: counts & shares from split_manifest.json
     │      └─► Export: fetch delta .zip (or legacy <stage>_train.zip)
     │          -> merge into temp-file .zip on disk
     │
     └──► Evaluation, Lifecycle Sync & Leaderboard
            ├─► ModelEvaluator & PipelineEvaluator (dataset manifest lookup)
            │   -> [0..1] Overall + per-subset metrics & errors
            ├─► GeminiBenchmarkRunner (dataset manifest + cache)
            ├─► StorageManager + R2SyncManager
            │   ├─ Pull/merge/put lifecycle overlay -> R2
            │   ├─ Pull overlays after run history; force rewrite
            │   └─ Rank: Candidate -> scored subset -> complete -> F1
            └─► Leaderboard View (runs + Gemini rows; Archival gray-out)
```

### 2. Component Architecture

#### A. Subset Configuration (`core/dataset_config.py`)
* Add subset metadata (slug identifier and display name) to the dataset configuration schema, seeding `"default"` automatically whenever legacy configs omit subsets.
* Validate new subset identifiers as lowercase alphanumeric words separated by single underscores (forbidding double underscores `__` so `<subset>__` raw upload prefixes parse unambiguously, while preserving hyphen support on dataset, stage, and class slugs).
* Keep dynamic per-`(stage, subset)` training version integers solely inside `split_manifest.json` (keeping cohorts structural inside `config.json`), retain dataset-level test split version inside `DatasetConfig` with `DatasetManager` as its sole mutator across both files, and reload `config.json` from R2 via single-file sync before mutations to prevent duplicate or stale config overwrites.

#### B. Split Manifest, Path-Encoded Subsets & Delta Packs (`core/dataset_manager.py`)
* **Zero-contention raw intake:** Tag uploaded files via `<subset>__` filename prefixes (unprefixed legacy files resolve to `"default"`), EXIF-orient pixel data before downsampling to `896px` JPEGs, refresh `split_manifest.json` from R2 via single-file sync before checking duplicates, and push raw files without mutating `split_manifest.json`.
* **Two-tier duplicate guard:** Compare incoming normalized uploads against all existing `"test"` entries across every stage and subset in the dataset: always block normalized `SHA-256` or `dHash <= 2` matches, and skip `dHash` 3–4 soft matches unless an unlocked coach passes the override flag.
* **Single-authority manifest & additive splitting:** Store dataset test split version, per-`(stage, subset)` training versions, unified manifest entries (recording split, subset, training version, and `dHash`, plus normalized `SHA-256` on `"test"` entries, with lazy in-memory `dHash` backfill on legacy `"test"` from `test_dataset/` and legacy `"train"` from `raw/`), and mirrored legacy assignment mappings. Refresh both `config.json` and `split_manifest.json` before splitting. Within a `(stage, class)` queue, keep all upload-approved photos eligible and split unassigned photos deterministically (`100%` to train in train-only mode, or `70/30` between train and test in expand-test mode). Require every class in a stage to hold test coverage before enabling `"Add to Train Only"`, guarantee at least one test assignment per populated empty-test class, and retire legacy full-reshuffle mode.
* **Delta archives & blended exports:** Write non-empty per-`(stage, subset, vN)` delta `.zip` archives under `training_packs/` during splitting (skipping subsets that received zero new training images) so ephemeral cloud containers never need `train_dataset/` in R2. Compute Cohort Balance Previews solely from local `split_manifest.json` entries without R2 zip fetches, and assemble requested blends into a temporary disk-backed `.zip` (falling back to stem-matched `<stage>_train.zip` entries for unmigrated `"default"` data).

#### C. Single-Pass Evaluation, Pipeline Recombination & Gemini Cache (`core/evaluator.py`, `core/pipeline.py`, `core/gemini_benchmark.py`)
* **Pure evaluation & shared binary metrics:** Keep `core/evaluator.py` decoupled from storage and pipeline logic. Both `ModelEvaluator` and `GeminiBenchmarkRunner` resolve `split_manifest.json` at the dataset root through a shared stem-normalized lookup helper (matching legacy `.png`/`.webp` manifest keys to `.jpg` test files), emit overall and per-subset binary metric dictionaries on the canonical `[0.0, 1.0]` scale (confusion-matrix counts and sample totals), and retain a stratified mistake slice per subset for Run Deep Dive.
* **Pipeline evaluation & per-subset combination:** Combine Stage 1 and Stage 2 `[0.0, 1.0]` metrics analytically using product precision/recall, harmonic F1, and mean accuracy into one uniform combined metric dictionary per subset alongside stage-tagged error entries, Stage 1 / Stage 2 breakdowns, and partial-stage flags for single-stage-only subsets.
* **Versioned Gemini cache (`core/gemini_benchmark.py`):** Cache per-image predictions under reserved metadata keys so re-running a stage only queries newly added test photos; default legacy entries missing version/status metadata to `split_version=1` and `"candidate"` (rendered as `Candidate`), exclude cache metadata keys from benchmark preset listings, and mark prior `v1..vN` baselines `"archival"` (`Archival`) when the dataset split version advances.

#### D. Resumable Lifecycle Orchestration, R2 Merge Sync & Leaderboard UI (`core/lifecycle.py`, `core/storage.py`, `core/r2_sync.py`, `app.py`)
* **Acyclic migration orchestrator (`core/lifecycle.py`):** Coordinate both student runs and Gemini baselines for `vN -> v{N+1}` test expansion: deduplicate already-migrated children by parent ID, run TensorFlow inference on active `Candidate` single-stage and Pipeline runs (loading artifacts via original artifact ID without duplicating `.zip` blobs and releasing memory between models), mark each parent run `Archival` right after saving its child, transition prior Gemini baselines to `Archival`, and finish with a batch archival sweep (excluding any run whose evaluation failed).
* **Run records & subset ranking (`core/storage.py`):** Persist lifecycle status (`"candidate"` / `"archival"`), single-stage and Pipeline training-mix tags, top-level per-stage pipeline summaries, per-subset scorecards, and parent/artifact run references; resolve original `.zip` artifacts through the referenced artifact ID; apply legacy read defaults (`"candidate"`, `v1`, `"default"` subset fallback); and sort leaderboards descending by `"candidate"` status, presence of samples in the selected subset, two-stage completeness, F1, and accuracy.
* **Single-file & lifecycle overlay sync (`core/r2_sync.py`):** Expose a public lock-guarded single-file pull helper alongside pull-merge-put updates for per-dataset lifecycle overlays merged by latest timestamp per run; during bucket metadata sync, pull lifecycle overlays **after** merging individual run records and rewrite `leaderboard_history.json` whenever any run's status mutates even if zero new run files arrived.
* **Unified UI integration (`app.py`):** Expose cohort creation, duplicate warnings + coach override checkbox, stage-level train-only vs. `70/30` gating, unified split/resume orchestration through `core/lifecycle.py`, Blended Pack Builder (`@vN` pickers + local preview), automatic tab refresh after dataset/split writes, `Train Mix` inputs on both single-stage and Pipeline submission tabs, and one shared leaderboard table grouping active `Candidate` rows (student + Gemini) ahead of muted gray-out `Archival` rows (`Include Archival` default checked, `Split` filter, manual Coach Controls scoped to student runs, and stage-separated cohort confusion scorecards + cohort mistake filtering in Run Deep Dive).

--------------------------------------------------------------------------------

## Alternatives Considered

### Alternative A: Separate Top-Level Datasets per Cohort (`maine`, `all_us`, `rare_plants`)
* **Pros:** Requires zero changes to `DatasetManager` or `ModelEvaluator` because each cohort already gets its own `DatasetConfig`, test set, and storage prefix.
* **Cons:** Keeps cohorts in isolated leaderboards, prevents blending multiple cohorts into one training `.zip`, and forces teams to re-upload the same model across datasets to compare performance on rare or hard cases.
* **Reason for Rejection:** Models trained on individual cohorts and blended mixes must compete on the same leaderboard and be scored against both combined and per-subset test sets.

### Alternative B: Duplicating Full Cumulative Training Trees per Subset Version (`train_dataset/<subset>@v1/`, `@v2/`)
* **Pros:** Reading a specific cumulative version requires zipping only one folder without filtering or merging versions.
* **Cons:** Copies every prior version's image bytes on disk and in R2 whenever a subset grows (`O(V * N)` storage and sync cost), inflating R2 traffic.
* **Reason for Rejection:** Deriving cumulative `@vN` files from `split_manifest.json` paired with small immutable per-version delta packs keeps R2 storage `O(N)` while letting cold-booted cloud workers assemble any `subset@vN` blend without pushing local-only `train_dataset/` trees to R2.

### Alternative C: Delete Old `vN` Runs or Re-Evaluate All Historical Runs on `v{N+1}` Expansion
* **Pros:** Deleting `vN` runs removes stale rows immediately; re-evaluating all historical runs gives every past submission a `v{N+1}` score.
* **Cons:** Deleting `vN` runs destroys student hill-climbing history and bloopers, whereas re-evaluating 20–50 historical `.zip` models inside one Streamlit request risks timeouts and memory exhaustion on Streamlit Community Cloud.
* **Reason for Rejection:** Coaches curate active `Candidate` runs and leave older attempts as `Archival`, so each `vN -> v{N+1}` test expansion re-evaluates active `Candidate` `.zip` models while preserving `vN` run history and `vN` Gemini baselines in `Archival` with gray-out styling.

### Alternative D: Re-Download Every Run Record on Every Bucket Sync
* **Pros:** Needs no separate `run_lifecycle.json` file because each run JSON could be overwritten and re-fetched directly.
* **Cons:** Forces metadata pulls to fetch every run JSON on cold start and manual syncs, scaling linearly with run count and slowing startup on Streamlit Cloud.
* **Reason for Rejection:** Immutable `runs/<run_id>.json` objects plus a lightweight pull-merge-pushed `datasets/<dataset_id>/run_lifecycle.json` overlay sync `Candidate`/`Archival` updates in one fetch per dataset while remaining functional locally without R2.

--------------------------------------------------------------------------------

## Risks & Mitigations

* **Stale warm-container manifests and dataset configs:** Warm Streamlit containers cache metadata at boot, so uploading photos or expanding a test set against stale local files could bypass `v{N+1}` test duplicate checks or overwrite concurrent cohort additions. **Mitigation:** Refresh `split_manifest.json` from R2 via the single-file sync helper before upload validation, refresh `config.json` via single-file sync before cohort creation, and refresh both before dataset splitting, reloading `DatasetConfig` before persisting `split_version`.
* **Concurrent `run_lifecycle.json` edits and metadata sync skips:** Unconditional object writes (`put_object`) leave a narrow sub-second race window if two coaches toggle different runs simultaneously, and boot syncs that only rewrite `leaderboard_history.json` on new run files miss status-only changes. **Mitigation:** `run_lifecycle.json` merges per-run states by timestamp (limiting races to sub-second overlaps; conditional `ETag` locking is a straightforward future hardening if multi-coach concurrency grows), and bucket metadata sync always pulls per-dataset lifecycle overlays and rewrites `leaderboard_history.json` whenever any lifecycle state changes.
* **Streamlit Cloud 1 GB RAM and request timeout ceilings:** Assembling large blended `.zip` packs purely in memory alongside loaded TensorFlow graphs or synchronously re-evaluating too many `Candidate` models can hit OOM or request timeouts. **Mitigation:** Stream blended `.zip` construction through temporary files on disk, free TensorFlow sessions between re-evaluated models, keep active `Candidate` counts bounded operationally (recommended `<= 10–15` per stage), and rely on parent-run deduplication in **"Resume Pending Re-evaluations"** to recover interrupted batches without duplicate inference.
* **Over-strict `dHash <= 2` false positives and open initial `70/30` bootstrap:** Blocking `SHA-256` and `dHash <= 2` matches without a UI override can reject an occasional distinct field photo that collides at low perceptual resolution, favoring zero test leakage over recall (`dHash` 3–4 remains coach-overridable). Leaving initial `70/30` test creation open to students lets classrooms bootstrap new stages without coach intervention, while locking all post-bootstrap test growth behind Coach Unlock.
* **Append-only expansion recovery:** Because `vN -> v{N+1}` splits never delete `vN` test manifests, run records, or Gemini baselines, teams can inspect historical `Test vN` results via the leaderboard `Split` filter and coaches can re-promote `vN` runs to `Candidate` if a split expansion is abandoned.

--------------------------------------------------------------------------------

## Non-Functional Requirements

* **Security & Access Control:** Privileged actions (coach `"Expand Test Set (70/30)"` once a stage has full per-class test coverage, toggling `Candidate` vs. `Archival`, allowing soft `dHash 3–4` upload near-matches, and running live Gemini API benchmarks) remain gated behind `GEMINI_ADMIN_PASSWORD` using constant-time digest verification (fail-closed). Hard duplicate blocking (`SHA-256` and `dHash <= 2`) executes server-side inside `DatasetManager` before saving files.
* **Performance & Memory (Streamlit Cloud):** Per-subset scoring executes inside the single `ModelEvaluator` inference pass with zero extra model loads. Test-expansion re-evaluation executes sequentially across active `Candidate` models (up to typical classroom `Candidate` sets of ~10–15 models per request), freeing model memory between runs and recovering any cloud timeout via **"Resume Pending Re-evaluations"**.
* **Backward Compatibility & Recovery:** Existing datasets lacking subsets in `config.json`, legacy unprefixed filenames in `raw/`, legacy flat `split_manifest.json` maps or `<stage>_train.zip` packs without delta archives, legacy cached Gemini baselines without version/status fields, and historical `leaderboard_history.json` rows missing lifecycle, split, mix, artifact, or per-subset fields load without error using `"default"` subset defaults (`split_version=1`, `status="candidate"`, rendered as `Candidate`) while keeping prior `Test vN` histories selectable for recovery.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Persisted JSON lifecycle statuses use lowercase `"candidate"` and `"archival"`, while `app.py` renders Title Case display labels `Candidate` and `Archival`.

### Scope & Write Allowlist Boundary

* **Create:** `core/lifecycle.py`, `tests/test_subsets_and_leakage.py`, `tests/test_lifecycle_and_r2.py`
* **Modify:** `core/r2_sync.py`, `core/dataset_config.py`, `core/dataset_manager.py`, `core/evaluator.py`, `core/pipeline.py`, `core/gemini_benchmark.py`, `core/storage.py`, `app.py`, `tests/test_dataset_config.py`, `tests/test_dataset_manager.py`, `tests/test_storage_r2_and_datasets.py`, `tests/test_multidataset_eval.py`
* **Leave Untouched:** `requirements.txt` (zero third-party dependency additions), `scripts/seed_intro_data.py`, `tests/test_evaluator.py`, `tests/test_pipeline.py`, `tests/test_gemini_benchmark.py`, `tests/test_r2_sync.py`, `tests/test_storage.py`, `tests/test_gemini_gate.py`

### Phase 1: Foundation Sync & Subset Config Schema

#### 1. `core/r2_sync.py` — Part A: Single-File Pull & Delta Pack Helper (Modify)
* **Type / Scope:** Lock-Safe Single-Object Fetch & Pack Download Parameterization
* **Proposed Changes:**
  * Add `pull_file(self, remote_key: str, local_path: str) -> bool` (mirroring `push_file`): acquire `self._lock`, return `False` when R2 is unconfigured, treat missing keys (`KeyError` or `botocore.exceptions.ClientError` with `exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound")`) as a cache miss returning `False` without degrading `self.last_sync_status`, write retrieved bytes via `_atomic_write_bytes` setting `self.last_sync_status = "ok"` and `self.last_sync_error = None` and returning `True`, and set `self.last_sync_status = "degraded"` + `self.last_sync_error = self._sanitize_error(exc)` returning `False` on transport or permission errors.
  * Update `ensure_training_pack_local(self, dataset_id: str, stage: str, pack_filename: Optional[str] = None) -> bool` (defaulting `pack_filename` to `f"{stage}_train.zip"`) so blended pack assembly downloads `datasets/{dataset_id}/training_packs/{pack_filename}` (`<stage>__<subset>_v<N>.zip` or legacy `<stage>_train.zip`).

#### 2. `core/dataset_config.py` (Modify)
* **Type / Scope:** Subset Schema Serialization & Validation
* **Proposed Changes:**
  * Keep `SLUG_PATTERN = re.compile(r"^[a-z0-9_-]+$")` unchanged for `dataset_id`, `stage_id`, and class labels. Add `SUBSET_SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")` for `subset_id` (forbidding double underscores `__` so `<subset>__` raw filename prefixes parse unambiguously).
  * Add `SubsetConfig` dataclass (`subset_id: str`, `name: str`) with `to_dict()` / `from_dict()` returning/reading `{"subset_id": str, "name": str}`.
  * Add `subsets: Dict[str, SubsetConfig] = field(default_factory=dict)` to `DatasetConfig`, seeding `"default": SubsetConfig("default", "Default Cohort")` in `DatasetConfig.__post_init__` and `DatasetConfig.from_dict()` whenever `subsets` is omitted or empty, and serializing `"subsets": {sid: s.to_dict() for sid, s in self.subsets.items()}` in `to_dict()`. Dynamic per-`(stage, subset)` training version integers live inside `split_manifest.json`, while `DatasetConfig.split_version: int` is updated only by `DatasetManager.process_and_split_dataset()`. Keep deprecated `DatasetRegistry.update_split_version()` intact for test compatibility without new callers.
  * Add `DatasetRegistry.validate_subset_slug(value: str) -> bool` (`SUBSET_SLUG_PATTERN`), `DatasetRegistry.slugify_subset(text: str) -> str` (lowercasing `text.strip()`, replacing non-`[a-z0-9]` runs—including spaces and `-`—with `"_"`, collapsing repeated `"_"`, and stripping leading/trailing `"_"`), and `DatasetRegistry.add_subset(self, dataset_id: str, subset: SubsetConfig) -> DatasetConfig`:
    * If `self.r2_sync and self.r2_sync.is_configured()`, call `self.r2_sync.pull_file(f"datasets/{dataset_id}/config.json", self._config_path(dataset_id))` before loading.
    * Validate `ds = self.get_dataset(dataset_id)` exists (`ValueError` if missing), `validate_subset_slug(subset.subset_id)` is `True` (`ValueError` otherwise), `subset.subset_id not in ds.subsets` (`ValueError` if duplicate), and `bool(subset.name and subset.name.strip())` (`ValueError` if empty), then add and persist via `_write_config(ds, push_r2=True)`.

#### 3. `tests/test_dataset_config.py` (Modify)
* **Type / Scope:** Subset Config Serialization, Slug Normalization & Sync Refresh Tests
* **Proposed Changes:**
  * Verify `SubsetConfig` serialization, `DatasetConfig.subsets` JSON shape and auto-seeded `"default"`, `slugify_subset()` normalization, `SUBSET_SLUG_PATTERN` rejection of `__` and hyphens while preserving `SLUG_PATTERN` hyphens on datasets/stages/classes, and `add_subset()` single-file `pull_file()` refresh plus missing-dataset, duplicate-subset, and blank-name `ValueError` checks.

* **Phase 1 Checkpoint:** `.venv/bin/python3 -m py_compile app.py core/*.py && .venv/bin/pytest tests/test_r2_sync.py tests/test_dataset_config.py -v`

---

### Phase 2: Raw Intake, Leakage Guard, Splitting & Delta Packs

#### 4. `core/dataset_manager.py` (Modify)
* **Type / Scope:** Manifest Schema, EXIF/Hash Intake Guard, Additive Splitting & Blended Exports
* **Proposed Changes:**
  * **Manifest schema & legacy migration:**
    * Schema keys: `"split_version": int`, `"train_versions": Dict[str, Dict[str, int]]` (`stage -> subset_id -> int >= 1`), `"entries": Dict[str, Dict[str, Any]]` keyed by `f"{stage}/{cls}/{fname}"` (`{"split": "train" | "test", "subset": str, "train_version": Optional[int], "dhash": Optional[str]}` plus `"sha256": str` on `"test"` entries; `"train_version"` is `None` on `"test"` entries and `int >= 1` on `"train"` entries, omitting unused `"sha256"` on `"train"` entries), and mirrored `"assignments": Dict[str, str]` (`f"{stage}/{cls}/{fname}" -> "train" | "test"`).
    * On `load_manifest()`, migrate legacy flat `"assignments"` manifests without `"entries"` into `"entries"` (`subset="default"`, `train_version=1` for `"train"` or `None` for `"test"`, initializing `train_versions[stage]["default"] = 1` when migrated `"train"` entries exist for `stage`), and lazily backfill in memory (persisting on the next split, writing zero disk/R2 updates during `load_manifest()` or upload) any entry lacking `"dhash"`: read `"test"` entries from `os.path.join(self.test_dir, stage, cls, os.path.splitext(fname)[0] + ".jpg")` and `"train"` entries from `os.path.join(self.raw_dir, stage, cls, fname)` when present on disk (leaving `"dhash": None` if unavailable and omitting `"sha256"` backfill because `448px` bytes differ from normalized `896px` upload hashes).
    * Expose public helpers `load_manifest(self) -> Dict[str, Any]` and `get_subset_train_versions(self, stage: str) -> Dict[str, int]` so `app.py` avoids `_load_manifest()`. Extract `self._stages_from_config(cfg)` from `DatasetManager.__init__` (`lines 35–37`).
  * **Hash & orientation helpers:**
    * Add `_compute_sha256(data_bytes: bytes) -> str`, `_compute_dhash(pil_img: Image.Image) -> str` (`ImageOps.exif_transpose(pil_img).convert("RGB").convert("L").resize((9, 8), Image.Resampling.LANCZOS)` returning 16-char zero-padded hex `f"{bits:016x}"` comparing `pixels[:, 1:] > pixels[:, :-1]`), and `_hamming_distance(hex_a: str, hex_b: str) -> int`.
    * Call `ImageOps.exif_transpose(pil_img).convert("RGB")` (transposing before `.convert("RGB")`) before resizing/saving in both `save_uploaded_images()` (`896px` raw JPEG) and `downsample_and_save_image()` (`448px` train/test JPEG).
  * **Raw filename parsing:** Encode uploads as `raw/<stage>/<cls>/<subset>__<uuid8>_<clean_name>.jpg` (collapsing `__` -> `_` inside `clean_name`). When parsing a raw filename, extract `<subset>` from `fname.split("__", 1)` only if the prefix matches `SUBSET_SLUG_PATTERN`; otherwise treat it as an unprefixed legacy filename resolving to `"default"`.
  * **Duplicate-guarded `save_uploaded_images(...)`:**
    * Signature: `save_uploaded_images(self, stage: str, cls: str, files: List[Tuple[str, bytes]], max_size: int = 896, quality: int = 90, subset: str = "default", dedup_hamming_threshold: int = 4) -> Tuple[int, List[str]]`.
    * Validate `stage`, `cls`, and `subset` (`DatasetRegistry.validate_subset_slug(subset)` and `subset in self.dataset_config.subsets` when `self.dataset_config` is set; raise `ValueError` otherwise).
    * When `self.dataset_config` and `self.r2_sync and self.r2_sync.is_configured()`, call `self.r2_sync.pull_file(f"datasets/{self.dataset_config.id}/split_manifest.json", self.manifest_path)` and reload manifest in memory before checking duplicates (skipping `config.json` pull and writing zero manifest changes on upload).
    * For each uploaded file, apply `ImageOps.exif_transpose(pil_img).convert("RGB")`, resize to `max_size=896` (`LANCZOS`), and encode JPEG bytes in memory (`quality=quality`) **before** computing `img_sha256 = _compute_sha256(jpeg_bytes)` and `img_dhash = _compute_dhash(pil_img)` on that EXIF-oriented `896px` PIL image.
    * Compare (handling `None` / missing hashes on legacy entries) against all `entry.get("split") == "test"` entries across all stages and subsets: always reject hard matches (`img_sha256 == entry.get("sha256")` or `hamming <= 2`), reject soft matches (`2 < hamming <= dedup_hamming_threshold`, bypassed when unlocked coach passes `dedup_hamming_threshold=2`), append warnings naming file and matched test key for both hard blocks and soft skips into `warnings_and_errors`, and write/push to R2 only accepted normalized `896px` files.
  * **Stage-level coverage helper & `process_and_split_dataset(...)`:**
    * Add `has_test_set(self, stage: Optional[str] = None) -> bool` returning `True` only when every configured class in `stage` (or across all `self.stages` when `stage is None`) has at least one `"test"` entry in `manifest["entries"]` or one image file in `test_dataset/<stage>/<cls>/`.
    * Update signature: `process_and_split_dataset(self, test_ratio: float = 0.30, seed: int = 42, mode: str = "expand_test", stage: Optional[str] = None, subset: Optional[str] = None) -> Dict[str, Dict[str, int]]` (retiring `force_resplit`, with `app.py` callers updated in Phase 5; raising `ValueError` when `mode not in ("expand_test", "train_only")`, `stage` is not in `self.stages`, or `subset` fails `validate_subset_slug` / is absent from `self.dataset_config.subsets`).
    * Refresh before splitting: when configured, call `r2_sync.pull_file()` for `config.json` and `split_manifest.json`, reload `self.dataset_config` and `self.stages = self._stages_from_config(self.dataset_config)` if `os.path.exists(cfg_path)`, and preserve `r2_sync.pull_dataset_prefix(ds_id, "raw")`. Raise `ValueError` if `mode == "train_only"` targets any stage with targeted unassigned raw files where `has_test_set(s)` is `False`.
    * Record `had_existing_test = any(e.get("split") == "test" for e in entries.values())`. Keep all existing `"train"` and `"test"` entries locked (writing/syncing missing `448px` JPEGs).
    * Per `(stage_s, cls)`: collect unassigned raw filenames (when `subset is not None`, filter to `file_subset == subset` while leaving non-`subset` files untouched in `raw/` and unassigned), sort ascending, and shuffle with `random.Random(seed)`. Let `existing_test_count` be the number of locked `"test"` entries in `(stage_s, cls)`. For `mode == "train_only"`, assign all targeted unassigned files to `"train"`. For `mode == "expand_test"`, compute `n_test = max(1, int(round(len(unassigned) * test_ratio)))` when `existing_test_count == 0` and `len(unassigned) > 0`, else `int(round(len(unassigned) * test_ratio))` (`unassigned[:n_test]` -> `"test"`, `unassigned[n_test:]` -> `"train"`). For each newly split entry, compute `"dhash"` from the `896px` EXIF-oriented image and compute `"sha256"` from `896px` raw JPEG bytes only when `"test"` is assigned.
    * For each `(stage_s, subset_s)` with `len(new_train_images) > 0`, increment `train_versions[stage_s][subset_s] += 1`, tag those new `"train"` entries with that `train_version`, and write/push delta pack `<stage_s>__<subset_s>_v<N>.zip` (storing `<cls>/<fname>` `448px` JPEGs under `training_packs/`); skip `train_versions` bumps and empty delta `.zip` writes when `len(new_train_images) == 0`. Rebuild cumulative `<stage_s>_train.zip` when any subset in `stage_s` added training images.
    * **Initial `v1` guard:** Increment `split_version += 1` **only if `had_existing_test` is `True` and `sum(new_test_count.values()) > 0`**; persist updated `split_version` to both `split_manifest.json` and `config.json` (guarded by `if os.path.exists(cfg_path)`), push both + new `test_dataset/` JPEGs + non-empty packs to R2, and return `{s: {"train": int, "test": int, "new_test_count": int, "new_train_count": int}}` reporting cumulative stage totals (`"train"`, `"test"`) and newly split counts (`"new_train_count"`, `"new_test_count"`) for each processed stage `s`.
  * **Blended training packs:**
    * Add `get_blended_pack_preview(self, stage: str, subset_versions: Dict[str, int]) -> Dict[str, Any]` reading local `split_manifest.json` `"entries"` (zero R2 `.zip` fetches), filtering to `entry.get("split") == "train"` in `stage` where `entry.get("subset") == sid` and `int(entry.get("train_version") or 1) <= target_ver` for each `(sid, target_ver)` with `int(target_ver) > 0`, and returning `{"stage": stage, "total_images": int, "subsets": {subset_id: {"version": int, "count": int, "share_pct": float, "classes": {cls: int}}}}` (`share_pct = round(count / total_images * 100, 1)` or `0.0`).
    * Add `build_blended_training_pack(self, stage: str, subset_versions: Dict[str, int]) -> Tuple[bytes, str]`: validate selected subsets (`active = {k: int(v) for k, v in subset_versions.items() if int(v) > 0}`; raise `ValueError` if empty), check `os.path.exists(os.path.join(self.packs_dir, pack_filename))` locally first and call `self.r2_sync.ensure_training_pack_local(self.dataset_config.id, stage, pack_filename=pack_filename)` for `<stage>__<subset>_v<ver>.zip` (`ver = 1..target_ver`) only when missing locally and `self.dataset_config is not None and self.r2_sync is not None and self.r2_sync.is_configured()`, fall back solely for `"default"` missing `<stage>__default_v<missing_v>.zip` to `<stage>_train.zip` filtered to stem-normalized `(cls, Path(fname).stem)` manifest entries where `subset == "default"` **and `train_version == missing_v`** (avoiding duplicates with newer delta packs), write `<cls>/<fname>` image files into a `zipfile.ZipFile` backed by `tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024)` guarded by `seen_arcnames: set[str]`, raise `ValueError` if 0 image files result, seek to `0` to read `zip_bytes`, and return `(zip_bytes, " + ".join(f"{sid}@v{ver}" for sid, ver in sorted(active.items())))`.

#### 5. Phase 2 Tests (`tests/test_dataset_manager.py`, `tests/test_storage_r2_and_datasets.py`, `tests/test_subsets_and_leakage.py`) (Create / Modify)
* **Type / Scope:** Hash Guard, Manifest Migration, Additive Splitting & Blended Pack Tests
* **Proposed Changes:**
  * **`tests/test_dataset_manager.py` (Modify):** Update `dummy_raw_dataset` to generate visually distinct patterned images per index (vertical stripes or 2D blocks per `i`) so horizontal gradient `dHash` stays non-zero and distinct while preserving existing `14 train / 6 test` assertions.
  * **`tests/test_storage_r2_and_datasets.py` (Modify):** Generate patterned non-uniform JPEGs in `_make_jpeg_bytes` (distinct seed/pattern per call), update **`lines 83 and 95`** (`mode="expand_test"` instead of `force_resplit=False`), and upload at least `2` new distinct patterned images per class before updating **`line 103`** (`mode="expand_test"` checks replacing `force_resplit=True`) so `split_version` increments to `2` while preserving `v1` `"test"` entries.
  * **`tests/test_subsets_and_leakage.py` (Create):** Cover EXIF orientation before RGB conversion/hashing/resizing, normalized `"sha256"` stored on `"test"` entries and omitted on `"train"` entries, legacy `assignments` migration initializing `train_versions[stage]["default"] = 1` + in-memory `.jpg` stem `dhash` backfill (zero upload manifest writes), `SHA-256` & `dHash <= 2` hard blocks vs. `dHash` 3–4 coach override (`quality=90` preserved, raw `__` clean-name sanitization), splitting of upload-overridden near-matches without split-time `"test"` exclusion, single-subset `subset="..."` splitting leaving other cohorts raw and unassigned, `has_test_set(stage)` stage gating + `mode="train_only"` `ValueError`, initial `v1` bootstrap keeping `split_version == 1` vs. second-stage bootstrap advancing to `v2`, empty-test class fallback (`n_test >= 1`), empty delta-pack skip (`len(new_train_images) == 0`), legacy `default@v1` (`<stage>_train.zip`) + `default@v2` (`<stage>__default_v2.zip`) zero-duplicate blend, local-only `get_blended_pack_preview()`, and `SpooledTemporaryFile` `build_blended_training_pack()` (including `r2_sync=None` offline execution).

* **Phase 2 Checkpoint:** `.venv/bin/python3 -m py_compile app.py core/*.py && .venv/bin/pytest tests/test_dataset_manager.py tests/test_storage_r2_and_datasets.py tests/test_subsets_and_leakage.py -v`

---

### Phase 3: Single-Pass Evaluation & Versioned Gemini Cache

#### 6. `core/evaluator.py` (Modify)
* **Type / Scope:** Pure Single-Pass Binary Multi-Subset Evaluation & Shared Helpers
* **Proposed Changes:**
  * Keep imports pure (`core.dataset_config` only; zero `core.storage`, `core.pipeline`, `core.dataset_manager`, or `core.gemini_benchmark` imports).
  * Add `load_subset_lookup(test_dir: str, manifest_path: Optional[str] = None, stage: Optional[str] = None) -> Dict[str, str]`: if explicit `manifest_path` is passed and does not exist on disk return `{}`; otherwise when `manifest_path` is `None`, normalize `norm_dir = os.path.normpath(test_dir)` and check `[os.path.join(os.path.dirname(norm_dir), "split_manifest.json"), os.path.join(os.path.dirname(os.path.dirname(norm_dir)), "split_manifest.json")]`, returning `{}` if absent; read `"entries"` (or `"assignments"` directly when `"entries"` is absent) and emit stem-normalized `{f"{stage_key}/{cls}/{stem}": subset_id}` (filtered to `stage_key == stage` when `stage` is given, defaulting unmigrated/legacy entries to `"default"`). Store `self.manifest_path = manifest_path` in `ModelEvaluator.__init__(..., manifest_path: Optional[str] = None)` and call `load_subset_lookup(test_images_dir, manifest_path=self.manifest_path, stage=stage)` dynamically inside each `evaluate_submission(...)` call (and reuse `load_subset_lookup` in `GeminiBenchmarkRunner`).
  * Convert `ModelEvaluator.compute_binary_metrics(y_true, y_pred, class_names=None)` to `@staticmethod` (instance call compatible), and extract `compute_subset_grouped_metrics(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]` grouping `{true_idx, pred_idx, subset}` records by `subset` and delegating to `ModelEvaluator.compute_binary_metrics(...)` on `[0.0, 1.0]` (`round(..., 4)`) (`binary metrics only; no multi-class branch`).
  * In `evaluate_submission(...)`, compute `metrics` and `subset_metrics[subset_id]` in one inference pass, tag each error dict with `"subset"` (leaving single-stage errors without `"stage"`), retain stratified errors (up to 6 highest-confidence errors per subset plus top 10 overall, deduplicated by `(err.get("stage"), err["true_label"], err["filename"])` and sorted descending by `confidence`), and attach `"subset_metrics"` to the returned dict.

#### 7. `core/pipeline.py` (Modify)
* **Type / Scope:** Cascaded Pipeline Multi-Subset Evaluation & Stage Recombination
* **Proposed Changes:**
  * Extract and mark `_combine_stage_metrics(m1, m2)` as `@staticmethod`, preserving analytical precision/recall/F1/accuracy formulas (`round(..., 4)`) and top-level `"stage1_f1"`, `"stage2_f1"`, `"stage1_acc"`, `"stage2_acc"` for backward compatibility while updating confusion counts to sum `tp`, `fp`, `tn`, `fn` across stages with `"total_samples": m1["total_samples"] + m2["total_samples"]` (so `tp + fp + tn + fn == total_samples`) and setting `"incomplete_stage": False`. Omit nested `"stage1_metrics"` / `"stage2_metrics"` inside `subset_metrics[S]`.
  * Add `@staticmethod combine_stage_results(res1: Dict[str, Any], res2: Dict[str, Any]) -> Dict[str, Any]` computing combined overall `metrics`, per-subset `subset_metrics` (`incomplete_stage: False` via `_combine_stage_metrics` when present in both stages; copy single stage dict + `"incomplete_stage": True`, `"available_stage": "stage1" | "stage2"` when present in one stage only), merged `"stage"`-tagged stratified error slices (up to 6 per subset and top 10 overall per stage, deduplicated by `(stage, true_label, filename)` and sorted descending by `confidence`), `"stage1_result": res1`, `"stage2_result": res2`, `"stage1_metrics"`, `"stage2_metrics"`, `"stage1_subset_metrics"`, and `"stage2_subset_metrics"`.
  * Delegate `evaluate_pipeline(...)` directly to `combine_stage_results(res1, res2)`.

#### 8. `core/gemini_benchmark.py` (Modify)
* **Type / Scope:** Shared Metrics Reuse, Versioned Archival & Per-Image Cache
* **Proposed Changes:**
  * In `evaluate_stage_benchmark(...)`, resolve `load_subset_lookup(test_images_dir, stage=stage)` using the `test_images_dir` method parameter, defer `self.api_key` check and `genai.Client(...)` creation until at least one uncached image requires a live API call, compute overall metrics with `ModelEvaluator.compute_binary_metrics(...)` (removing duplicate metric math), compute `subset_metrics` with `compute_subset_grouped_metrics(...)`, tag Gemini `errors` with `"subset"`, set `split_version = int(self.dataset_config.split_version) if self.dataset_config is not None else 1`, and persist `"split_version": split_version`, `"status": "candidate"`, and `"subset_metrics": subset_metrics` in `benchmark_result`.
  * Compute `prompt_hash = hashlib.sha256((prompt_used or "").encode("utf-8")).hexdigest()[:12]` and persist per-image predictions in `data/gemini_cache/<dataset_id>/<stage>.json` under `stage_data["predictions_by_image"][f"{preset}__{prompt_hash}"][f"{cls}/{Path(fname).stem}.jpg"] = {"predicted_label": str, "confidence": float, "reasoning": str}` so `v{N+1}` runs query the Gemini API only for newly added test images.
  * Store versioned benchmark entries under `stage_data["presets"][preset][f"v{split_version}"]` (`"split_version": int`, `"status": "candidate" | "archival"`). When normalizing legacy top-level `{preset: entry}` or `"metrics" in stage_data` records (including legacy `data/gemini_cache.json` fallbacks on update, using fallback preset key `str(stage_data.get("preset") or "flash_lite")`), preserve `int(entry.get("split_version", 1))` and default `"status"` to `"candidate"`.
  * Update `get_stage_benchmarks(self, stage: str, split_version: Optional[int] = None) -> List[Dict[str, Any]]`: preserve returning a flat `List[Dict[str, Any]]` (collecting all cached version dicts across presets when `split_version is None`, or filtering to `int(entry.get("split_version", 1)) == split_version` when `split_version` is an integer), explicitly excluding reserved keys `"presets"` and `"predictions_by_image"` from legacy top-level preset key scans.
  * Add idempotent `archive_split_version(self, stage: str, max_split_version: int) -> None` marking all `"candidate"` entries with `int(entry.get("split_version", 1)) <= max_split_version` as `"archival"`, pushing to R2 only when entries actually changed (returning without writing local files or pushing to R2 when zero matching entries exist).

#### 9. `tests/test_multidataset_eval.py` (Modify)
* **Type / Scope:** Multi-Subset Evaluation, Pipeline Recombination & Versioned Gemini Cache Tests
* **Proposed Changes:**
  * Verify `load_subset_lookup` parent (`test_dataset/`), grandparent (`test_dataset/<stage>/`), trailing slash normalization, explicit missing `manifest_path` `{}` return, and legacy `"assignments"` support; binary-only `compute_subset_grouped_metrics` (`[0.0, 1.0]`, `tp..fn` counts) and shared Gemini overall/subset metric computation; `PipelineEvaluator.combine_stage_results()` uniform `subset_metrics` (no nested `stage1_metrics`/`stage2_metrics`, summed `tp..fn` + `total_samples`, `"stage1_acc"`/`"stage2_acc"` and `"stage1_result"`/`"stage2_result"` preserved, `incomplete_stage`); versioned Gemini `presets` preserving existing `"split_version": 2`, `predictions_by_image` incremental cache serving offline hits with zero `api_key`/API calls on `v1` images during `v2` evaluation, reserved-key exclusion from legacy scans, legacy `"metrics"` fallback preset, `"subset"` on Gemini errors, and `archive_split_version(stage, max_split_version)`.

* **Phase 3 Checkpoint:** `.venv/bin/python3 -m py_compile app.py core/*.py && .venv/bin/pytest tests/test_evaluator.py tests/test_pipeline.py tests/test_gemini_benchmark.py tests/test_multidataset_eval.py -v`

---

### Phase 4: Lifecycle Overlay Sync, Storage Ranking & Migration Orchestrator

#### 10. `core/r2_sync.py` — Part B: Lifecycle Overlays (Modify)
* **Type / Scope:** Pull-Merge-Push Overlays & ISO Timestamp Resolution
* **Proposed Changes:**
  * Add `_parse_iso_utc(ts: Optional[str]) -> datetime` parsing `str(ts or "").replace("Z", "+00:00")`, attaching `timezone.utc` when the parsed `datetime` is naive, and falling back to `datetime.min.replace(tzinfo=timezone.utc)` on empty or invalid strings.
  * Add `push_lifecycle_map(self, dataset_id: str, updates: Dict[str, Dict[str, str]]) -> bool` using schema `{"runs": {run_id: {"status": ..., "updated_at": ...}}, "updated_at": ...}`: return `False` when R2 is unconfigured, acquire `self._lock`, treat missing remote `datasets/{dataset_id}/run_lifecycle.json` (`KeyError` or `botocore.exceptions.ClientError` with code in `("NoSuchKey", "404", "NotFound")`) as `{"runs": {}}` without degrading `self.last_sync_status`, keep the entry with newer `_parse_iso_utc(updated_at)` per run ID, set top-level `"updated_at"` to the current UTC ISO string, and upload via `self._put_bytes(...)`.
  * Update `pull_metadata()` to fetch `datasets/*/run_lifecycle.json`, match overlays against merged runs by `run["id"]` (checking `run.get("dataset_id") == dataset_id` if present) **without importing `DatasetRegistry`** (avoiding circular imports), apply overlays **after** merging `runs/*.json` whenever `_parse_iso_utc(overlay["updated_at"]) >= _parse_iso_utc(run.get("status_updated_at") or run.get("timestamp") or "")` while updating both `run["status"]` and `run["status_updated_at"]`, and rewrite `leaderboard_history.json` whenever any run's `status` changes even if `runs_added == 0`.

#### 11. `core/storage.py` (Modify)
* **Type / Scope:** Run Persistence, `artifact_run_id` Resolution & Subset/Status Ranking
* **Proposed Changes:**
  * Persist and read-default run fields: `"id"`, `"split_version"` (`int`, defaulting to `1` in `save_run()` and on read), `"status"` (`"candidate" | "archival"`, defaulting to `"candidate"` in `save_run()` when absent/empty), `"status_updated_at"`, `"train_mix": Optional[str]`, `"stage1_train_mix": Optional[str]`, `"stage2_train_mix": Optional[str]`, `"notes": Optional[str]`, `"subset_metrics"`, `"stage1_metrics"`, `"stage2_metrics"`, `"stage1_subset_metrics"`, `"stage2_subset_metrics"`, `"parent_run_id"`, and `"artifact_run_id"`.
  * Update `get_model_artifact_bytes(run_id, subdir=None)` to look up the run's `"artifact_run_id"` (falling back to `run_id`) so re-evaluated child runs fetch original `.zip` blobs in R2 with zero duplication.
  * Add `set_run_status(self, dataset_id: str, run_id: str, status: str) -> Dict[str, Any]` (raising `ValueError` for `status not in ("candidate", "archival")` and `KeyError` when `run_id` is absent for `dataset_id`) and `archive_runs_for_split(self, dataset_id: str, max_split_version: int, exclude_run_ids: Optional[Collection[str]] = None) -> List[Dict[str, Any]]` (transitioning `"candidate"` runs for `dataset_id` with `int(r.get("split_version", 1)) <= max_split_version` and `r["id"] not in (exclude_run_ids or ())` to `"archival"`, setting `"status_updated_at"`, and returning only newly transitioned run records): update local `leaderboard_history.json` + local overlay file at `os.path.join(os.path.dirname(os.path.abspath(self.db_path)), "datasets", dataset_id, "run_lifecycle.json")` before batch-calling `r2_sync.push_lifecycle_map()` (working offline when R2 is unconfigured).
  * Update `get_leaderboard(..., sort_by_subset: Optional[str] = None, include_archival: bool = True)`:
    * Filter out `"archival"` runs when `include_archival=False`.
    * For legacy runs lacking `"subset_metrics"`, synthesize `{"default": legacy_m}` where `legacy_m = dict(run.get("metrics", {}))` with `legacy_m.setdefault("total_samples", sum(legacy_m.get(k, 0) for k in ("tp", "fp", "tn", "fn")) or (1 if legacy_m else 0))`.
    * Sort descending by `(status == "candidate", has_subset_score, not sub_incomplete, f1, accuracy)`: when `sort_by_subset is None`, set `has_subset_score = True`, `sub_incomplete = False`, `(f1, accuracy) = (metrics.get("f1", 0.0), metrics.get("accuracy", 0.0))`; when `sort_by_subset` is set, read `sub_entry = subset_metrics.get(sort_by_subset)`, compute `has_subset_score = bool(sub_entry and sub_entry.get("total_samples", sub_entry.get("tp", 0) + sub_entry.get("fp", 0) + sub_entry.get("tn", 0) + sub_entry.get("fn", 0)) > 0)`, `sub_incomplete = bool(sub_entry.get("incomplete_stage", False))` if `has_subset_score` else `False`, and `(f1, accuracy)` from `sub_entry` if `has_subset_score` else `(0.0, 0.0)`.

#### 12. `core/lifecycle.py` (Create)
* **Type / Scope:** Acyclic Split-Expansion Re-Evaluation & Lifecycle Orchestrator
* **Proposed Changes:**
  * Implement `reevaluate_candidates_for_new_split(dataset_id: str, dataset_config: DatasetConfig, storage: StorageManager, dataset_mgr: DatasetManager, gemini_runner: GeminiBenchmarkRunner, progress_callback: Optional[Callable[[int, int, str], None]] = None) -> Dict[str, Any]` (`progress_callback(completed, total, message)`).
  * Derive `target_split = int(dataset_config.split_version)` and `from_version = target_split - 1`. If `target_split <= 1`, return `{"target_split": target_split, "from_version": from_version, "reevaluated": 0, "skipped_existing": 0, "archived_parents": 0, "errors": []}` as a no-op.
  * Load all runs for `dataset_id`, collect active `"candidate"` student runs with `int(R.get("split_version", 1)) < target_split`, and separately build `migrated_parent_ids = {r["parent_run_id"] for r in all_dataset_runs if int(r.get("split_version", 1)) == target_split and r.get("parent_run_id")}`. Track `failed_parent_ids: set[str]` and `archived_parent_ids: set[str]`.
  * For each candidate run `R` (`idx` from `1..total_candidates`):
    * Set `parent_id = R["id"]` and `source_artifact_id = R.get("artifact_run_id") or parent_id`.
    * **Idempotency:** If `parent_id in migrated_parent_ids`, increment `skipped_existing`, call `storage.set_run_status(dataset_id, parent_id, "archival")`, add `parent_id` to `archived_parent_ids`, invoke `progress_callback`, and continue.
    * **Re-evaluate single-stage (`R["stage"] != "pipeline"`):** Unpack `art = storage.get_model_artifact_bytes(source_artifact_id)`. Inside `try/except Exception` (or if `art is None`), append error to `summary["errors"]`, add `parent_id` to `failed_parent_ids`, and skip archival of `R`; otherwise evaluate `art[1]` via `ModelEvaluator`, run TensorFlow session cleanup (`tf.keras.backend.clear_session(); gc.collect()`), save child copy omitting `"id"`, `"timestamp"`, and `"status_updated_at"` with `"dataset_id": dataset_id`, `"split_version": target_split`, `"status": "candidate"`, `"parent_run_id": parent_id`, `"artifact_run_id": source_artifact_id` (preserving `"stage"`, `"team_name"`, `"model_version"`, `"notes"`, `"train_mix"`), increment `reevaluated`, archive `R` via `storage.set_run_status(dataset_id, parent_id, "archival")`, and add `parent_id` to `archived_parent_ids`.
    * **Re-evaluate `"pipeline"`:** Unpack `s1_art = storage.get_model_artifact_bytes(source_artifact_id, subdir="stage1")` and `s2_art = storage.get_model_artifact_bytes(source_artifact_id, subdir="stage2")`. Inside `try/except Exception` (or if either artifact is `None`), append error to `summary["errors"]`, add `parent_id` to `failed_parent_ids`, and skip archival of `R`; otherwise evaluate both stages via `PipelineEvaluator.evaluate_pipeline(s1_art[1], s2_art[1])`, run TensorFlow session cleanup, save child copy omitting `"id"`, `"timestamp"`, and `"status_updated_at"` with `"dataset_id": dataset_id`, `"split_version": target_split`, `"status": "candidate"`, `"parent_run_id": parent_id`, `"artifact_run_id": source_artifact_id` (preserving `"stage": "pipeline"`, `"team_name"`, `"model_version"`, `"notes"`, `"train_mix"`, `"stage1_train_mix"`, `"stage2_train_mix"`), increment `reevaluated`, archive `R`, and add `parent_id` to `archived_parent_ids`.
    * Call `progress_callback(idx, total_candidates, message)` when provided after processing each candidate run.
  * Archive prior Gemini baselines across every stage in `dataset_config.stages` via `gemini_runner.archive_split_version(stage_id, max_split_version=from_version)`. Run `swept = storage.archive_runs_for_split(dataset_id, max_split_version=from_version, exclude_run_ids=failed_parent_ids)`, add each `r["id"]` in `swept` to `archived_parent_ids`, set `summary["archived_parents"] = len(archived_parent_ids)`, and return `summary`.

#### 13. `tests/test_lifecycle_and_r2.py` (Create)
* **Type / Scope:** Ranking, Overlay Sync, Lifecycle Orchestration & Leaderboard Helper Tests
* **Proposed Changes:**
  * Test `"candidate"` -> scored subset -> complete subset -> F1 -> accuracy sorting (including legacy `"default"` runs lacking `"total_samples"` and combined pipeline runs), `"status": "candidate"` default on `save_run()`, `R2SyncManager.pull_file()` `NoSuchKey`/`404` miss vs. transport error, `run_lifecycle.json` local fallback + naive/`"Z"`/`"+00:00"` `_parse_iso_utc` precedence + `pull_metadata()` rewrite when `runs_added == 0` without importing `DatasetRegistry`, and `core/lifecycle.py` (`target_split <= 1` no-op, missing artifact + exception error handling with `exclude_run_ids` keeping failed parents `"candidate"`, multi-split `split_version < target_split` candidate recovery, acyclic imports, `R["id"]` child ID regeneration + stripped `"status_updated_at"`, `artifact_run_id` chaining, `parent_run_id` deduplication, full two-stage pipeline re-scoring, Gemini `archive_split_version(..., max_split_version)`, and deduplicated `archived_parents` counting), plus `app.build_leaderboard_rows(...)` grouping.

* **Phase 4 Checkpoint:** `.venv/bin/python3 -m py_compile app.py core/*.py && .venv/bin/pytest tests/test_storage.py tests/test_r2_sync.py tests/test_lifecycle_and_r2.py -v`

---

### Phase 5: Streamlit UI Integration & Full Verification

#### 14. `app.py` (Modify)
* **Type / Scope:** Dataset Manager, Submission Mix Provenance & Unified Leaderboard UI
* **Proposed Changes:**
  * **Startup, call-site wiring & admin banner:** Move top-level `st.set_page_config(...)` (`lines 20–24`) into `main()` so `from app import build_leaderboard_rows` runs without Streamlit top-level side effects. Pass `storage=storage` into `render_dataset_tab(..., storage: Optional[StorageManager] = None)` (line 1038; skip pending re-evaluation checks when `storage is None`) and `dataset_mgr=dataset_mgr` into `render_pipeline_board(..., dataset_mgr: Optional[DatasetManager] = None)` (line 1030; fall back to free-text Stage 1/2 mix inputs when `dataset_mgr is None`). Update `render_admin_gate` unlocked banner (line 56) from `"Force Re-Split"` to `"Expand Test Set & Near-Match Override"`.
  * **Dataset Manager (`render_dataset_tab`):**
    * Add cohort selector + `"➕ Add Cohort"` form using `DatasetRegistry.slugify_subset()` and `registry.add_subset()`, setting a `st.session_state` flash confirmation banner rendered after `st.rerun()`.
    * Show duplicate warnings/rejections from `save_uploaded_images()` alongside coach checkbox **"Allow soft near-matches (`dHash 3–4`) on upload"** rendered only when `is_admin_unlocked()` is `True` (`dedup_hamming_threshold=2` when checked, `4` otherwise).
    * Add target `Stage` (listing individual stage IDs only; no `"All Stages"`) and `Cohort` selectors (`"All Cohorts"` or single cohort) in the Split section; compute per-stage `has_test_set(target_stage)` dynamically to disable `"Add to Train Only"` until every class in `target_stage` has test images; keep initial `70/30` bootstrap open to students and gate `"Expand Test Set (70/30)"` behind `render_admin_gate(...)` once `has_test_set(target_stage)` is `True`.
    * Remove stale `registry.register_dataset(dataset_config)` calls (lines 761–762) and redundant `dataset_mgr.create_student_training_packs()` calls (lines 748, 763). Store split/re-eval summary banners in `st.session_state` before calling `st.rerun()` so tabs refresh immediately without erasing feedback.
    * Compute pending re-evaluations by setting `dataset_runs = [r for r in storage.load_history() if r.get("dataset_id", "invasive_plants") == dataset_config.id]` (when `storage is not None`) and `all_stage_gemini_entries = [e for s in dataset_config.stages for e in gemini_runner.get_stage_benchmarks(s)]`, and evaluating `dataset_config.split_version >= 2 and any(r.get("status", "candidate") == "candidate" and r.get("split_version", 1) < dataset_config.split_version for r in dataset_runs + all_stage_gemini_entries)`. Invoke `core.lifecycle.reevaluate_candidates_for_new_split(...)` with `st.progress` automatically after `"Expand Test Set (70/30)"` when `new_split_version > prev_split_version and new_split_version >= 2`, and from the `render_admin_gate(...)`-guarded **"Resume Pending Re-evaluations"** button (calling `ensure_dataset_synced(r2_sync, dataset_config.id, force=True)` first before running on warm containers).
    * Inside `📦 Download Student Training Packs` (`lines 768–779`), keep per-stage legacy download alongside a per-stage **Blended Training Pack Builder** (keeping sidebar `lines 1011–1016` unchanged): per-cohort enable checkboxes + `@v1..@vN` selectboxes (from `dataset_mgr.get_subset_train_versions(skey)`), Cohort Balance Preview dataframe via `get_blended_pack_preview()`, an explicit **"🔨 Build Blended Pack (.zip)"** button caching `(zip_bytes, label)` in `st.session_state[f"blended_pack_{dataset_config.id}_{skey}"]`, and `st.download_button(..., file_name=f"{dataset_config.id}_{skey}_blended.zip")` enabled once built.
  * **Submission Tabs (`render_submit_tab` & `render_pipeline_board`):**
    * Add optional `subset@vN` multiselect + custom text for `"train_mix"` on single-stage submissions, and Stage 1 / Stage 2 mixes + `"notes"` on Pipeline submissions (setting `"train_mix"` to `" | ".join(part for part in [f"S1: {s1_mix}" if s1_mix else "", f"S2: {s2_mix}" if s2_mix else ""] if part)` or `None`).
    * Persist `"status": "candidate"` and `"subset_metrics"` on both submission tabs, persist top-level `"stage1_metrics"`, `"stage2_metrics"`, `"stage1_subset_metrics"`, and `"stage2_subset_metrics"` on Pipeline runs, and read `pipeline_metrics.get("stage1_acc", pipeline_run.get("stage1_metrics", {}).get("accuracy", 0.0))` and `stage2_acc` equivalently on lines 593–594.
  * **Leaderboards (`render_board` + pure helper `build_leaderboard_rows`) & Benchmark Banner:**
    * Extract pure, unit-testable `build_leaderboard_rows(student_runs: List[Dict[str, Any]], gemini_entries: List[Dict[str, Any]], current_split: int, split_filter: Optional[int] = None, sort_by_subset: Optional[str] = None, include_archival: bool = True) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]` returning `(rows, inspectable_runs)`:
      * Filter student and Gemini entries by `include_archival` (`True` keeps `"candidate"` and `"archival"`) and `split_filter` (`None` keeps all versions, else `int(entry.get("split_version", 1)) == split_filter`; remove the old `current_split` fallback on legacy Gemini caches).
      * Order active `"candidate"` rows first (active Gemini reference rows ahead of `#1..#K` `"candidate"` student runs), followed by `"archival"` rows (`"archival"` Gemini baselines ahead of `"archival"` student runs with `"Rank": "🗄️ ARCHIVAL"`), synchronizing `inspectable_runs` identically to table row order.
      * Row keys: `"Rank"`, `"Status"` (`"Candidate"` / `"Archival"`), `"Team"`, `"Version"`, `"Train Mix"`, `"Split"`, optional single dynamic column `f"Cohort F1 ({sort_by_subset})"` when `sort_by_subset` is selected (`f"{sub_m['f1'] * 100:.1f}% (Incomplete (1 stage only))"` when `sub_m.get("incomplete_stage")` is `True`, `f"{sub_m['f1'] * 100:.1f}%"` when `total_samples > 0`, or `"—"` when absent/0 samples), `"F1-Score"`, `"Accuracy"`, `"Precision"`, `"Recall"`, `"TP"`, `"FP"`, `"TN"`, `"FN"`, `"Submitted"`, `"Notes"`.
    * Render `"Include Archival"` (`True` default), `Split` selectbox (`Current (vN)`, `vN..v1`, `All`), and `"Rank By"` (`Overall` + cohorts) widgets **before** any empty-board `return` so filter changes cannot lock users out; scope widget keys (`leaderboard_table_{dataset_config.id}_{stage}`, `selected_run_idx_{dataset_config.id}_{stage}`, `progress_chart_{dataset_config.id}_{stage}`, `select_run_sb_{dataset_config.id}_{stage}`, `board_cm_{dataset_config.id}_{stage}_{selected_idx}`) per dataset.
    * Compute top KPI summary cards (`Top Student F1`, `Top Accuracy`, `Top Team`, `Total Submissions`) from `leaderboard[0]` (reading `subset_metrics[sort_by_subset]` when `sort_by_subset` is set, else `metrics`), render all `[0.0, 1.0]` metrics (table metrics, KPI headers, submit banners, and `app.py` line 865 Gemini `st.success` banner) as `0.0%`, and apply `Styler.apply` using `color: #6b7280; background-color: #f3f4f6` for `"archival"` rows while keeping `on_select="rerun"`.
    * Inside **Run Deep Dive** (scoped to student runs for `"Coach Controls"`), show single-stage or side-by-side Stage 1 / Stage 2 cohort confusion scorecards and cohort mistake filtering.
  * **UI Ordering Test Coverage:** Add unit tests in `tests/test_lifecycle_and_r2.py` covering `from app import build_leaderboard_rows` grouping `"archival"` Gemini baselines below `"candidate"` student runs and `Incomplete (1 stage only)` formatting.

* **Phase 5 Checkpoint:** `.venv/bin/python3 -m py_compile app.py core/*.py && .venv/bin/pytest tests/ -v`

### Verification Plan

* **Phase 5 & Final Compilation Check:** Run `.venv/bin/python3 -m py_compile app.py core/*.py` after all edits.
* **Targeted & Full Unit/Integration Suites:** Run `.venv/bin/pytest tests/test_dataset_config.py tests/test_subsets_and_leakage.py tests/test_multidataset_eval.py tests/test_lifecycle_and_r2.py tests/test_storage.py tests/test_storage_r2_and_datasets.py tests/test_dataset_manager.py tests/test_evaluator.py tests/test_pipeline.py tests/test_gemini_benchmark.py tests/test_r2_sync.py tests/test_gemini_gate.py -v` and confirm all tests pass, followed by `.venv/bin/pytest tests/ -v`.
* **Interactive App Smoke Test:** Launch `.venv/bin/streamlit run app.py --server.headless true`, verify cohort creation, duplicate-image skip warning, stage-level disabled `"Add to Train Only"` until every class in the stage has test images, blended pack build + download, per-cohort leaderboard ranking, and gray-out styling (`color` / `background-color`) on `Archival` runs.

--------------------------------------------------------------------------------

*Drafted with EGM*
