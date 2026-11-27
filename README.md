# CMI - Problematic Internet Use

[![Autonomous Synthesis](https://img.shields.io/badge/Synthesized%20By-sovLoop%20(Stealth)-0A66C2?style=for-the-badge)](#how-this-pipeline-was-built)
[![Foundation LLM](https://img.shields.io/badge/Model-qwen3.5%3A9b-111827?style=for-the-badge)](#how-this-pipeline-was-built)
[![Validation](https://img.shields.io/badge/5--Fold%20OOF-QWK%200.47475-059669?style=for-the-badge)](#verified-validation-benchmark)
[![Security](https://img.shields.io/badge/Zero--Pickle-CWE--502%20Compliant-374151?style=for-the-badge)](#governance--production-guarantees)
[![Kaggle Public Notebook](https://img.shields.io/badge/Kaggle%20Notebook-Public%20Kernel-20BEFF?style=for-the-badge)](https://www.kaggle.com/code/stefanoclss/child-mind-institute-problematic-internet-use)
[![Kaggle Challenge](https://img.shields.io/badge/Challenge-Benchmark-0284C7?style=for-the-badge)](https://www.kaggle.com/competitions/child-mind-institute-problematic-internet-use)

> **Autonomous End-to-End Machine Learning Engineering by sovLoop**
> From raw tabular schema forensics to interpretable `preprocessing(df)` & `feature_engineering(df)` pipelines, Optuna-tuned multi-family GBDT ensembles, and zero-pickle production packaging—evolved step-by-step using **`qwen3.5:9b`**.

---

## Executive Overview

Predict `sii` (regression) across `115` structured predictors on `child-mind-institute-problematic-internet-use` under strict leak-free 5-fold out-of-fold validation to maximize `QWK`.

Production data science teams need pipelines that are not only accurate, but **readable, explainable, and maintainable**. Every transformation in this repository is organized by pipeline topology stage (`preprocessing`, `feature_engineering`, `objective`, `models`, `postprocess`) and validated incrementally via **sovLoop** (operating in private stealth mode).

---

## How This Pipeline Was Built

1. **Simple Baseline -> Gradual Verified Evolution**: Starting from a clean baseline, **sovLoop** (guided by `qwen3.5:9b`) evolved one stage at a time—adding explicit column hygiene, domain features, leak-free target formulation, and Optuna hyperparameter optimization.
2. **Strict Out-of-Fold Scientific Gatekeeping**: Candidate modifications to preprocessing, feature engineering, estimator hyperparameters, and post-processing were evaluated across **100% of 5-fold out-of-fold validation rows**. Any change that failed to improve CV was rejected.
3. **Atomic Single-Module Git Lineage**: After initial scaffolding, **each commit in this repository modifies strictly one atomic stage file** (`pipeline/models.py`, `pipeline/features.py`, `pipeline/preprocess.py`, `pipeline/objective.py`, or `pipeline/postprocess.py`). Inspect `git log -p` to audit every single lift.
4. **Single-Notebook End-to-End Reproducibility (Zero-Pickle / No Git LFS)**: Place raw tables in `data/` and run **`pipeline.ipynb`** top-to-bottom to reproduce visual EDA (`eda_pipeline.py`), K-Fold LightGBM/Optuna training (`training_pipeline.py` -> `artifacts/model_artifact.json`), and pure artifact holdout inferencing (`inference_pipeline.py` -> `submission.csv`).

---

## Verified Validation Benchmark

| Benchmark Dimension | Verified Result |
| :--- | :--- |
| **Challenge / Dataset** | **CMI - Problematic Internet Use** (`child-mind-institute-problematic-internet-use`) |
| **Target Variable (`y`)** | `sii` (`regression`) |
| **Evaluation KPI** | `QWK` (Higher is better) |
| **Baseline 5-Fold OOF Score** | `0.36330` |
| **Champion 5-Fold OOF Score** | **`0.47475`** (`+0.11145` verified lift vs. baseline) |
| **Cross-Fold Stability (Std. Dev.)** | `±0.05690` across `5` strict folds |
| **Synthesis LLM** | `qwen3.5:9b` (via **sovLoop**) |

---

## Individual Model Benchmarks vs. Unrestricted Ensemble

Every individual model inside the unrestricted ensemble is benchmarked independently for standalone validation accuracy, training time, and inference latency—so production engineering teams can either deploy the **full unrestricted SOTA ensemble** or select the **fastest / best solo model** (`SELECTED_MODEL_KEY`) for strict SLA budgets:

| Model Family (`key`) | Standalone Val Score | Mean Fold Fit | Mean Fold Inference | Ensemble Weight | Deployment Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Optuna LightGBM** (`lgbm`) | `0.46612 ± 0.04792` | `252.0 ms` | `6.51 ms` | `24.1%` | `Best Solo Accuracy` |
| **Optuna XGBoost** (`xgb`) | `0.46406 ± 0.05265` | `619.6 ms` | `7.98 ms` | `52.7%` | `Active Ensemble Member` |
| **Multi-Seed Bagged GBDT** (`multiseed_bag`) | `0.46246 ± 0.04651` | `4977.2 ms` | `103.05 ms` | `0.0%` | `Standby Candidate` |
| **CatBoost Symmetric** (`catboost`) | `0.45744 ± 0.05238` | `2795.6 ms` | `25.28 ms` | `0.0%` | `Standby Candidate` |
| **CV-Tuned L2 Ridge Linear** (`ridge_l2`) | `0.44190 ± 0.05022` | `65.2 ms` | `5.57 ms` | `20.8%` | `Fastest Low-Latency` |
| **Yandex TabM-Mini PLE** (`tabm_nn`) | `0.31772 ± 0.07691` | `2231.2 ms` | `85.86 ms` | `2.4%` | `Active Ensemble Member` |

---

## Autonomous Build Ledger (Commit-by-Commit Scientific Progression)

Every row below corresponds to a verified out-of-fold promotion recorded as an **isolated single-module commit** in `git log`:

| Iteration | Module Evolved | Active Synthesis Operations | 5-Fold OOF `QWK` | Lift | Engineering Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gen 0** | `scaffold` | Baseline initialization | `0.36330` | `baseline` | Deterministic 5-fold leak-free baseline anchor |
| **Gen 1** | `pipeline/models.py` | `lgbm_optuna_tuned`, `catboost_tuned`, `xgb_optuna_tuned`, `multiseed_gbdt_bag`, `tabm_periodic_mlp`, `ridge_l2_linear` | `0.44393` | `+0.08063` | [Reference Blueprint `ref_20_cmi_piu_hybrid_actigraphy_qwk`] 1st-Place Hybrid Clinical Tabular + Sharded Actigraphy Parquet + Ordinal QWK Threshold... |
| **Gen 2** | `pipeline/preprocess.py` | `median_impute`, `missing_indicators`, `robust_zscore`, `oof_target_encoding` | `0.44528` | `+0.00135` | Applying fold-safe inner-OOF target encoding to seasonal categories will capture high-signal multiplicative effects while preserving validation... |
| **Gen 3** | `pipeline/features.py` | `row_summary_stats`, `pairwise_diff_crosses`, `top_pair_ratios`, `cat_groupby_stats`, `synth:groupby_z:SDS-SDS_Total_Raw:PAQ_A-Season`, `synth:groupby_z:SDS-SDS_Total_T:FGC-Season` | `0.46792` | `+0.02264` | Contextualizing SDS residuals within seasonal cohorts via Z-residual aggregation will capture non-stationary cohort biases and improve QWK calibration. |
| **Gen 4** | `pipeline/preprocess.py` | `median_impute`, `missing_indicators`, `robust_zscore`, `oof_target_encoding`, `rare_category_grouping` | `0.47218` | `+0.00426` | Pooling rare seasons will equalize QWK by neutralizing high-leverage outliers. [trace:ADAPT] |
| **Gen 5** | `pipeline/preprocess.py` | `median_impute`, `missing_indicators`, `robust_zscore`, `oof_target_encoding`, `rare_category_grouping`, `winsorize_iqr` | `0.47475` | `+0.00257` | Winsorizing tails on numeric features will reduce overfitting to extreme seasonal outliers in CatBoost. [trace:ADAPT] |

---

## Modular Architecture & Repository Layout

```mermaid
flowchart LR
    DATA["Raw Data (115 predictors)"] --> SPLIT["5-Fold CV Split"]
    SPLIT --> PRE["1. Preprocessing: median_impute, missing_indicators, robust_zscore, oof_target_encoding, +2 more"]
    PRE --> FEAT["2. Features: row_summary_stats, pairwise_diff_crosses, top_pair_ratios, cat_groupby_stats, +2 more"]
    FEAT --> OBJ["3. Objective: standard_task_loss"]
    OBJ --> M0["4. Ensemble: Optuna LightGBM (24%) + Optuna XGBoost (53%) + CV-Tuned L2 Ridge Linear (21%) + Yandex TabM-Mini PLE (2%)"]
    M0 --> POST["5. Post-Processing: ordinal_qwk_thresholds"]
    POST --> OUT["5-Fold OOF & Holdout (QWK = 0.47475)"]
```

| Deliverable | Role in Production Workflow |
| :--- | :--- |
| **`pipeline.ipynb`** | **Primary Topology Walkthrough Notebook**: explains every stage with visual charts and reproduces EDA, K-Fold training, and holdout scoring. |
| `eda.ipynb` / `eda_pipeline.py` | Schema diagnostics, missingness bar charts, and target distribution plots via `pipeline/eda.py`. |
| `train.ipynb` / `training_pipeline.py` | Leak-free K-Fold LightGBM + Optuna CV orchestrator exporting zero-pickle `artifacts/model_artifact.json` + `fold_*.lgb`. |
| `inference.ipynb` / `inference_pipeline.py` | Pure artifact-driven holdout scoring (`--artifact artifacts/model_artifact.json`) with zero re-training. |
| `pipeline/*.py` | Readable stage modules (`preprocessing(df)`, `feature_engineering(df)`, `models.py`) evolved one file per commit. |

---

## Governance & Production Guarantees

- **100% Validation Fold Integrity**: Imputation statistics, IQR bounds, Optuna inner splits, and target transforms fit strictly inside training folds.
- **Zero-Pickle Security (`CWE-502`)**: Models serialize to human-auditable LightGBM text/JSON (`fold_*.lgb`, `model_artifact.json`) — zero unsafe `.pkl` binaries.
- **Data-Scientist Readability**: Explicit column-by-column `pandas` transformations that any engineer can inspect, explain to stakeholders, and extend.

---

## Quickstart (1-Notebook Reproduction & CLI)

```bash
pip install -r requirements.txt

# Option A — Reproduce Training + Inferencing in ONE Notebook
jupyter execute pipeline.ipynb

# Option B — Modular CLI Orchestrators
python eda_pipeline.py --input data/train.csv
python training_pipeline.py --train data/train.csv --artifact-out artifacts/model_artifact.json --oof-out oof_predictions.csv
python inference_pipeline.py --artifact artifacts/model_artifact.json --test data/test.csv --output submission.csv
```

---

## About the Author

### Stefano Claes — AI Systems Architect

Working on **sovereign local-first AI, neuro-symbolic & agentic harnesses, and closed-loop recursive self-improvement**—pairing autonomous iteration with deterministic verification, zero-trust sandboxing, and human-readable engineering.

| Architectural Pillar | Standard |
| :--- | :--- |
| **Sovereign & Local-First AI** | Self-contained, air-gapped execution over open-weights models with zero external data exfiltration or cloud lock-in. |
| **Neuro-Symbolic Harnesses** | Deterministic analytical kernels, structured tool execution, and composable topologies constraining autonomous search. |
| **Recursive Verification** | Closed-loop iteration gated by strict out-of-sample evaluation and atomic single-module Git lineage. |
| **Zero-Trust & Artifact Security (`CWE-502`)** | Zero-pickle serialization, human-auditable Python modules, latency-vs-accuracy profiling, and reproducible standalone inference. |

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Stefano%20Claes-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/stefano-claes-266435140/) [![GitHub](https://img.shields.io/badge/GitHub-%40stefanoclss-111827?style=for-the-badge&logo=github&logoColor=white)](https://github.com/stefanoclss)

- **Author**: **Stefano Claes** (AI Systems Architect)
- **LinkedIn**: [https://www.linkedin.com/in/stefano-claes-266435140/](https://www.linkedin.com/in/stefano-claes-266435140/)
- **GitHub**: [https://github.com/stefanoclss](https://github.com/stefanoclss)
