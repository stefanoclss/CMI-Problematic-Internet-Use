"""Stage 2 · Interpretable Feature Engineering (`pipeline/features.py`).

Synthesized by sovLoop (Model: qwen3.5:9b)
Active Operations: row_summary_stats, pairwise_diff_crosses, top_pair_ratios, cat_groupby_stats, synth:groupby_z:SDS-SDS_Total_Raw:PAQ_A-Season, synth:groupby_z:SDS-SDS_Total_T:FGC-Season
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ACTIVE_FEATURE_OPS: tuple[str, ...] = ('row_summary_stats', 'pairwise_diff_crosses', 'top_pair_ratios', 'cat_groupby_stats', 'synth:groupby_z:SDS-SDS_Total_Raw:PAQ_A-Season', 'synth:groupby_z:SDS-SDS_Total_T:FGC-Season')
PRIORITY_SIGNAL_COLUMNS: list[str] = ['Basic_Demos-Age', 'PreInt_EduHx-computerinternet_hoursday', 'SDS-SDS_Total_Raw', 'Basic_Demos-Sex', 'Physical-Height', 'SDS-SDS_Total_T']


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit, human-readable engineered features one transformation per block."""
    out = df.copy()
    if not ACTIVE_FEATURE_OPS:
        return out

    fallback_cols = [c for c in PRIORITY_SIGNAL_COLUMNS if c in out.columns]
    if len(fallback_cols) < 2:
        for col in out.columns:
            if col not in fallback_cols and not str(col).endswith(("_isna", "_target_enc")):
                fallback_cols.append(str(col))
            if len(fallback_cols) >= 4:
                break

    # Safe domain ratios between top numeric predictors
    if 'Basic_Demos-Age' in out.columns and 'PreInt_EduHx-computerinternet_hoursday' in out.columns:
        _den = out['PreInt_EduHx-computerinternet_hoursday'].where(out['PreInt_EduHx-computerinternet_hoursday'].abs() >= 0.15, 0.15)
        out['Basic_Demos-Age_div_PreInt_EduHx-computerinternet_hoursday'] = (out['Basic_Demos-Age'] / _den).clip(-10.0, 10.0)
    if len(fallback_cols) >= 2:
        _a, _b = fallback_cols[0], fallback_cols[1]
        _rname = f'{_a}_div_{_b}'
        if _rname not in out.columns:
            _den = out[_b].where(out[_b].abs() >= 0.15, 0.15)
            out[_rname] = (out[_a] / _den).clip(-10.0, 10.0)
    # Pairwise differences & absolute discrepancies
    if len(fallback_cols) >= 2:
        _a, _b = fallback_cols[0], fallback_cols[1]
        out[f'{_a}_minus_{_b}'] = out[_a] - out[_b]
        out[f'{_a}_absdiff_{_b}'] = (out[_a] - out[_b]).abs()
    # Row-wise summary moments across predictors
    if fallback_cols:
        out['row_numeric_mean'] = out[fallback_cols].mean(axis=1)
        out['row_numeric_std'] = out[fallback_cols].std(axis=1).fillna(0.0)
    if len(fallback_cols) >= 2:
        _rk = out[fallback_cols[0]].rank(method='first')
        _q = pd.qcut(_rk, q=4, labels=False, duplicates='drop')
        _g = out.groupby(_q)[fallback_cols[1]].transform('mean')
        out['cohort_ctx_mean'] = _g
        out['cohort_ctx_resid'] = out[fallback_cols[1]] - _g
    if 'SDS-SDS_Total_Raw' in out.columns and 'PAQ_A-Season' in out.columns:
        _grp = out['PAQ_A-Season'].round(3)
        _gmu = out.groupby(_grp)['SDS-SDS_Total_Raw'].transform('mean')
        _gsd = out.groupby(_grp)['SDS-SDS_Total_Raw'].transform('std').fillna(1.0)
        out['SDS-SDS_Total_Raw_groupby_z_PAQ_A-Season'] = ((out['SDS-SDS_Total_Raw'] - _gmu) / _gsd.clip(lower=1e-2)).clip(-10, 10)
    if 'SDS-SDS_Total_T' in out.columns and 'FGC-Season' in out.columns:
        _grp = out['FGC-Season'].round(3)
        _gmu = out.groupby(_grp)['SDS-SDS_Total_T'].transform('mean')
        _gsd = out.groupby(_grp)['SDS-SDS_Total_T'].transform('std').fillna(1.0)
        out['SDS-SDS_Total_T_groupby_z_FGC-Season'] = ((out['SDS-SDS_Total_T'] - _gmu) / _gsd.clip(lower=1e-2)).clip(-10, 10)

    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def run_features_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Alias preserving modular orchestrator compatibility."""
    return feature_engineering(df)
