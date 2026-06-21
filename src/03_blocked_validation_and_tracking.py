"""Generate temporally blocked validation and real-time tracking figures.

The model is intentionally kept close to the paper's tree-ensemble family while
remaining lightweight and reproducible. The split is temporally blocked: each
contiguous block is held out once, so validation samples are not randomly mixed
with adjacent sweeps from the same sinusoidal trajectory.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "line_shape_ready_corrected_legacy_consensus.csv"
RANK = ROOT / "results" / "tables" / "mrmr_mid_scores_corrected.csv"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

K_FEATURES = 30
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


def run_blocked_validation(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    x = df[features]
    y = df["Concentration"].to_numpy()
    blocks = np.array_split(np.arange(len(df)), N_BLOCKS)
    y_pred = np.full(len(df), np.nan)
    block_id = np.full(len(df), -1)
    rows = []

    for b, test_idx in enumerate(blocks, start=1):
        train_idx = np.setdiff1d(np.arange(len(df)), test_idx)
        model = model_factory()
        model.fit(x.iloc[train_idx], y[train_idx])
        pred = model.predict(x.iloc[test_idx])
        y_pred[test_idx] = pred
        block_id[test_idx] = b
        rows.append({"block": b, "n_test": len(test_idx), **metrics(y[test_idx], pred)})

    oof = pd.DataFrame({
        "source_row": df["source_row"].to_numpy(),
        "order": np.arange(len(df)),
        "block": block_id,
        "y_true": y,
        "y_pred": y_pred,
        "residual": y_pred - y,
    })
    block_metrics = pd.DataFrame(rows)
    overall = metrics(y, y_pred)
    return oof, block_metrics, overall


def run_shuffled_reference(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    x = df[features]
    y = df["Concentration"].to_numpy()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = np.full(len(df), np.nan)
    fold_id = np.full(len(df), -1)
    for fold, (train_idx, test_idx) in enumerate(kf.split(x), start=1):
        model = model_factory()
        model.fit(x.iloc[train_idx], y[train_idx])
        y_pred[test_idx] = model.predict(x.iloc[test_idx])
        fold_id[test_idx] = fold
    oof = pd.DataFrame({
        "source_row": df["source_row"].to_numpy(),
        "order": np.arange(len(df)),
        "fold": fold_id,
        "y_true": y,
        "y_pred": y_pred,
        "residual": y_pred - y,
    })
    return oof, metrics(y, y_pred)


def plot_blocked_validation(oof: pd.DataFrame, block_metrics: pd.DataFrame, overall: dict[str, float]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(oof["order"], oof["y_true"], linewidth=1.8, label="Measured concentration")
    ax.plot(oof["order"], oof["y_pred"], linewidth=1.3, linestyle="--", label="Blocked OOF prediction")
    for b in sorted(oof["block"].unique()):
        block = oof[oof["block"] == b]
        ax.axvspan(block["order"].min(), block["order"].max(), alpha=0.08)
    ax.set_xlabel("Sweep order")
    ax.set_ylabel("Glycerol concentration (% v/v)")
    ax.set_title("Temporally blocked out-of-fold prediction")
    ax.legend(frameon=True)

    ax = axes[0, 1]
    ax.bar(block_metrics["block"].astype(str), block_metrics["RMSE"])
    ax.axhline(overall["RMSE"], linestyle="--", linewidth=1.2, label=f"Overall RMSE={overall['RMSE']:.3f}")
    ax.set_xlabel("Held-out temporal block")
    ax.set_ylabel("RMSE (% v/v)")
    ax.set_title("Error by held-out block")
    ax.legend(frameon=True)

    ax = axes[1, 0]
    ax.scatter(oof["y_true"], oof["y_pred"], s=18, alpha=0.75)
    lo = min(oof["y_true"].min(), oof["y_pred"].min())
    hi = max(oof["y_true"].max(), oof["y_pred"].max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Measured concentration (% v/v)")
    ax.set_ylabel("Predicted concentration (% v/v)")
    ax.set_title(f"Blocked validation parity: R²={overall['R2']:.3f}")

    ax = axes[1, 1]
    ax.plot(oof["order"], oof["residual"], linewidth=1.2)
    ax.axhline(0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Sweep order")
    ax.set_ylabel("Prediction residual (% v/v)")
    ax.set_title(f"Residuals: MAE={overall['MAE']:.3f} % v/v")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure6_temporally_blocked_validation.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure6_temporally_blocked_validation.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_realtime_tracking(oof: pd.DataFrame, overall: dict[str, float]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    ax.plot(oof["order"], oof["y_true"], linewidth=2.0, label="Measured concentration")
    ax.plot(oof["order"], oof["y_pred"], linewidth=1.4, linestyle="--", label="Model prediction (blocked OOF)")
    ax.set_ylabel("Glycerol concentration (% v/v)")
    ax.set_title("Real-time concentration tracking from impedance line-shape descriptors")
    ax.legend(frameon=True)

    ax = axes[1]
    ax.plot(oof["order"], oof["residual"], linewidth=1.2)
    ax.axhline(0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Sweep order")
    ax.set_ylabel("Residual (% v/v)")
    ax.set_title(f"Blocked OOF tracking error: R²={overall['R2']:.3f}, RMSE={overall['RMSE']:.3f}, MAE={overall['MAE']:.3f}")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure7_realtime_tracking.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure7_realtime_tracking.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(DATA)
    rank = pd.read_csv(RANK)
    ranked_features = [f for f in rank["Feature"].tolist() if f in df.columns]
    selected_features = ranked_features[:K_FEATURES]

    blocked_oof, block_metrics, blocked_overall = run_blocked_validation(df, selected_features)
    shuffled_oof, shuffled_overall = run_shuffled_reference(df, selected_features)

    blocked_oof.to_csv(TABLE_DIR / "blocked_oof_predictions_k30.csv", index=False)
    block_metrics.to_csv(TABLE_DIR / "blocked_metrics_k30.csv", index=False)
    shuffled_oof.to_csv(TABLE_DIR / "shuffled_oof_predictions_k30.csv", index=False)
    pd.DataFrame([
        {"validation": "temporally_blocked_7fold", **blocked_overall},
        {"validation": "shuffled_5fold_reference", **shuffled_overall},
    ]).to_csv(TABLE_DIR / "validation_summary_k30.csv", index=False)

    plot_blocked_validation(blocked_oof, block_metrics, blocked_overall)
    plot_realtime_tracking(blocked_oof, blocked_overall)

    print("Blocked validation:", blocked_overall)
    print("Shuffled reference:", shuffled_overall)
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
