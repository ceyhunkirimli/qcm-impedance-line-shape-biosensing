"""Feature-set ablation analysis for the corrected QCM line-shape dataset.

This script evaluates whether the predictive gain comes from preserving richer
impedance line-shape information rather than from a single descriptor family.
All learned feature sets use the same temporally blocked validation protocol as
Figure 6. The Kanazawa row-matched baseline is included as a non-learned
physics-model comparator.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "line_shape_ready_corrected_legacy_consensus.csv"
RANK = ROOT / "results" / "tables" / "mrmr_mid_scores_corrected.csv"
KANAZAWA = ROOT / "results" / "tables" / "blocked_oof_with_kanazawa_z_abs_trough.csv"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_BLOCKS = 7


def model_factory() -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        random_state=42,
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def run_blocked_oof(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    x = df[features]
    y = df["Concentration"].to_numpy()
    blocks = np.array_split(np.arange(len(df)), N_BLOCKS)
    y_pred = np.full(len(df), np.nan)
    block_id = np.full(len(df), -1)
    block_rows = []

    for b, test_idx in enumerate(blocks, start=1):
        train_idx = np.setdiff1d(np.arange(len(df)), test_idx)
        model = model_factory()
        model.fit(x.iloc[train_idx], y[train_idx])
        pred = model.predict(x.iloc[test_idx])
        y_pred[test_idx] = pred
        block_id[test_idx] = b
        block_rows.append({"block": b, "n_test": len(test_idx), **metrics(y[test_idx], pred)})

    oof = pd.DataFrame({
        "source_row": df["source_row"].to_numpy(),
        "order": np.arange(len(df)),
        "block": block_id,
        "y_true": y,
        "y_pred": y_pred,
        "residual": y_pred - y,
    })
    return oof, pd.DataFrame(block_rows), metrics(y, y_pred)


def feature_sets(df: pd.DataFrame, ranking: pd.DataFrame) -> dict[str, list[str]]:
    feature_cols = [c for c in df.columns if c not in {"source_row", "Concentration"}]
    ranked = [f for f in ranking["Feature"].tolist() if f in feature_cols]

    def starts(prefix: str) -> list[str]:
        return [c for c in feature_cols if c.startswith(prefix)]

    positions = [c for c in feature_cols if c.endswith("_b1") or c.endswith("_b2") or c == "G_b1"]
    widths = [c for c in feature_cols if c.endswith("_c1") or c.endswith("_c2") or c == "G_c1"]
    amplitudes = [c for c in feature_cols if c.endswith("_a1") or c.endswith("_a2") or c == "G_a1"]

    return {
        "Position descriptors only": positions,
        "Width descriptors only": widths,
        "Position + width descriptors": sorted(set(positions + widths), key=feature_cols.index),
        "|Z| trough only": starts("Z_abs_"),
        "|Z| peak only": starts("Z_abs2_"),
        "Conductance only": starts("G_"),
        "Phase only": starts("angle_Z_"),
        "mRMR top 10": ranked[:10],
        "mRMR top 30 (proposed)": ranked[:30],
        "All 52 descriptors": feature_cols,
    }


def kanazawa_metrics() -> dict[str, float]:
    kz = pd.read_csv(KANAZAWA)
    y_true = kz["y_true"].to_numpy()
    y_pred = kz["Kanazawa_concentration_percent_vv"].to_numpy()
    return metrics(y_true, y_pred)


def plot_ablation(summary: pd.DataFrame) -> None:
    # Order for display: highest RMSE at top, best at bottom.
    plot_df = summary.sort_values("RMSE", ascending=False).reset_index(drop=True)
    y = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    bars = ax.barh(y, plot_df["RMSE"])
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["Feature set"])
    ax.invert_yaxis()
    ax.set_xlabel("Blocked-validation RMSE (% v/v)")
    ax.set_title("Feature-set ablation under temporally blocked validation")
    ax.grid(axis="x", alpha=0.25)

    for i, row in plot_df.iterrows():
        ax.text(
            row["RMSE"] + 0.012,
            i,
            f"R²={row['R2']:.3f}; n={int(row['n_features'])}",
            va="center",
            fontsize=9,
        )

    # Leave enough room for annotations.
    ax.set_xlim(0, max(plot_df["RMSE"].max() * 1.35, 0.65))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure8_feature_set_ablation.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure8_feature_set_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(DATA)
    ranking = pd.read_csv(RANK)
    rows = []
    all_oof = []

    # Non-learned baseline.
    km = kanazawa_metrics()
    rows.append({"Feature set": "Kanazawa baseline", "n_features": 1, **km})

    for name, feats in feature_sets(df, ranking).items():
        if len(feats) == 0:
            continue
        oof, block_metrics, overall = run_blocked_oof(df, feats)
        rows.append({"Feature set": name, "n_features": len(feats), **overall})
        block_metrics.insert(0, "Feature set", name)
        block_metrics.to_csv(TABLE_DIR / f"ablation_block_metrics_{name.lower().replace(' ', '_').replace('|', 'abs').replace('+', 'plus').replace('(', '').replace(')', '')}.csv", index=False)
        oof.insert(0, "Feature set", name)
        all_oof.append(oof)

    summary = pd.DataFrame(rows)
    summary.to_csv(TABLE_DIR / "feature_set_ablation_summary.csv", index=False)
    if all_oof:
        pd.concat(all_oof, ignore_index=True).to_csv(TABLE_DIR / "feature_set_ablation_oof_predictions.csv", index=False)
    plot_ablation(summary)

    print(summary.sort_values("RMSE").to_string(index=False))
    print(f"Saved ablation figure to {FIG_DIR}")


if __name__ == "__main__":
    main()
