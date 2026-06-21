"""Rebuild corrected impedance line-shape dataset for the QCM manuscript.

This script fixes two issues found in the legacy MATLAB export:
1. Z_abs2_a2 was accidentally exported from Z_abs2_a1 in readIWIS2025data.m.
2. In the legacy export, the interpolated non-R features were evaluated on the
   R-grid after the first R-grid point, whereas the R features themselves were
   not shifted. We rebuild the dataset on the same target grid used by the
   interpolated features (source rows 1..679) so that all feature families refer
   to the same sweep grid.

The concentration column is preserved from the legacy AI-ready CSV because the
MATLAB `flow` table embedded in pp_withflow.mat is not reliably readable in
pure Python. If the flow table is exported separately as CSV, concentration can
also be regenerated here.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "input"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

LEGACY_AI = INPUT / "AI_ready_data_laurentzian_combined_legacy.csv"
FIT_TABLE = INPUT / "combined_gaussian_laurentzian_fit.csv"
PP_MAT = INPUT / "pp_withflow.mat"
AUDIT = INPUT / "consensus_soft_alpha0p6_audit_legacy.csv"

RAW_OUT = OUT / "ai_ready_line_shape_corrected_aligned_sorted.csv"
READY_OUT = OUT / "line_shape_ready_corrected_legacy_consensus.csv"

GOOD_START = 1167  # MATLAB 1168, converted to zero-based Python index
GOOD_STOP = 1848   # Python stop; corresponds to MATLAB 1848 inclusive
TIME_STRETCH = 4.0
TARGET_ROWS = np.arange(1, 680)  # fixes the one-sweep R-feature alignment issue

NON_R_TIME_KEYS = {
    "X1": "X1_peak_time",
    "X2": "X2_peak_time",
    "Z_abs": "Z_abs_trough_time",
    "Z_abs2": "Z_abs_peak_time",
    "angle_Z": "Phase_peak_time",
    "B1": "B_peak_time",
    "B2": "B_trough_time",
    "G": "G_peak_time",
}

NA_COLS = ["B1_a1", "B1_b1", "B1_c1", "B1_a2", "B1_b2", "B1_c2"]


def _sort_gaussian_components(df: pd.DataFrame) -> pd.DataFrame:
    """Sort two-term Gaussian components row-wise by descending amplitude."""
    df = df.copy()
    pat = re.compile(r"^(.*)_(a|b|c)([12])$")
    prefixes = sorted(
        {
            pat.match(c).group(1)
            for c in df.columns
            if pat.match(c) and not c.startswith("G_")
        }
    )
    for prefix in prefixes:
        cols = [
            f"{prefix}_a1", f"{prefix}_b1", f"{prefix}_c1",
            f"{prefix}_a2", f"{prefix}_b2", f"{prefix}_c2",
        ]
        if not all(c in df.columns for c in cols):
            continue
        a1, b1, c1, a2, b2, c2 = cols
        mask = df[a1] < df[a2]
        tmp = df.loc[mask, [a1, b1, c1]].copy()
        df.loc[mask, [a1, b1, c1]] = df.loc[mask, [a2, b2, c2]].to_numpy()
        df.loc[mask, [a2, b2, c2]] = tmp.to_numpy()
    return df


def rebuild() -> tuple[pd.DataFrame, pd.DataFrame]:
    legacy = pd.read_csv(LEGACY_AI)
    fit = pd.read_csv(FIT_TABLE)
    pp = sio.loadmat(PP_MAT, squeeze_me=True, struct_as_record=False)

    good = slice(GOOD_START, GOOD_STOP)
    r_time = pp["R_time"][good] * TIME_STRETCH
    target_time = r_time[TARGET_ROWS]

    rebuilt = pd.DataFrame(index=np.arange(len(TARGET_ROWS)))
    rebuilt["source_row"] = TARGET_ROWS

    for col in legacy.columns:
        if col == "Concentration":
            continue
        if col.startswith("R_"):
            rebuilt[col] = fit[col].iloc[TARGET_ROWS].to_numpy()
            continue

        prefix = None
        for candidate in NON_R_TIME_KEYS:
            if col.startswith(candidate + "_"):
                prefix = candidate
                break
        if prefix is None:
            raise KeyError(f"Could not determine source time vector for column {col}")
        source_time = pp[NON_R_TIME_KEYS[prefix]][good] * TIME_STRETCH
        rebuilt[col] = np.interp(target_time, source_time, fit[col].to_numpy())

    # Preserve the legacy concentration vector, which was generated from flow data.
    rebuilt["Concentration"] = legacy["Concentration"].to_numpy()

    # Sanity check: the corrected column must not duplicate Z_abs2_a1.
    if np.allclose(rebuilt["Z_abs2_a1"], rebuilt["Z_abs2_a2"], equal_nan=True):
        raise RuntimeError("Z_abs2_a2 is still identical to Z_abs2_a1; correction failed.")

    rebuilt = _sort_gaussian_components(rebuilt)
    rebuilt.to_csv(RAW_OUT, index=False)

    # Apply the same legacy consensus outlier decisions to preserve continuity
    # with the submitted manuscript while using corrected feature values.
    work = rebuilt.dropna(subset=NA_COLS).copy()
    audit = pd.read_csv(AUDIT)
    audit_index_col = audit.columns[0]
    legacy_flags = audit.set_index(audit_index_col)["consensus_flag"].astype(bool)
    work["legacy_consensus_outlier"] = (
        work.index.map(legacy_flags).fillna(False).astype(bool)
    )
    ready = work.loc[~work["legacy_consensus_outlier"]].drop(
        columns=["legacy_consensus_outlier"]
    )
    ready = ready.reset_index(drop=True)
    ready.to_csv(READY_OUT, index=False)

    print(f"Saved corrected aligned raw dataset: {RAW_OUT} ({rebuilt.shape[0]} rows)")
    print(f"Saved ready dataset: {READY_OUT} ({ready.shape[0]} rows)")
    print("Z_abs2 correlation after correction:", rebuilt["Z_abs2_a1"].corr(rebuilt["Z_abs2_a2"]))
    print("Rows after B1 NaN filtering:", len(work))
    print("Legacy consensus outliers removed:", int(np.asarray(work.index.map(legacy_flags).fillna(False), dtype=bool).sum()))

    return rebuilt, ready


if __name__ == "__main__":
    rebuild()
