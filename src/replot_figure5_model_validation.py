#!/usr/bin/env python3
"""
Replot Figure 5a after the corrected MATLAB/feature-export bug and generate a
matched blocked-validation model-comparison panel.

This file is configured for this folder on the user's Windows PC:
    C:\\Users\\ceyhu\\Downloads\\qcm_line_shape_RIE_package_v3

Run directly in Spyder. No command-line arguments are required.

Outputs
-------
results/figure5_replot/figures/Figure5_model_validation_comparison.png
results/figure5_replot/figures/Figure5_model_validation_comparison.svg
results/figure5_replot/tables/figure5_combined_model_curves.csv
results/figure5_replot/tables/figure5_best_models_summary.csv
results/figure5_replot/logs/run_notes.txt
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    XGBRegressor = None

try:
    from catboost import CatBoostRegressor  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    CatBoostRegressor = None


# -----------------------------------------------------------------------------
# Spyder-friendly defaults
# -----------------------------------------------------------------------------
# Change only this if your folder is moved later.
USER_ROOT = Path(r"C:\Users\ceyhu\Downloads\qcm_line_shape_RIE_package_v3")

# If run somewhere else, fall back to the package root inferred from this file.
PACKAGE_ROOT = USER_ROOT if USER_ROOT.exists() else Path(__file__).resolve().parents[1]

DATA_PATH = PACKAGE_ROOT / "data" / "processed" / "line_shape_ready_corrected_legacy_consensus.csv"
RANKING_PATH = PACKAGE_ROOT / "results" / "tables" / "mrmr_mid_scores_corrected.csv"
OUT_DIR = PACKAGE_ROOT / "results" / "figure5_replot"

TARGET_COLUMN = "Concentration"
N_INFERRED_BLOCKS = 7
MAX_K = 30
RANDOM_STATE = 42
N_JOBS = -1  # Set to 1 if Spyder/Windows multiprocessing causes problems.
DPI = 600

PROTOCOL_5FOLD = "Corrected shuffled 5-fold CV"
PROTOCOL_BLOCKED = "Blocked / cycle-hold-out validation"

OFFICIAL_MODEL_ORDER = [
    "Lasso",
    "Elastic Net",
    "SVR",
    "Random Forest",
    "Gradient Boosting",
    "XGBoost",
    "CatBoost",
]

NON_FEATURE_COLUMNS = {
    "source_row", "row", "row_id", "original_row",
    "Concentration", "concentration", "concentration_percent", "concentration_pct",
    "glycerol_percent", "glycerol_pct", "target", "y",
    "time", "timestamp", "datetime", "sample", "sample_id", "sweep", "sweep_id",
    "index", "idx", "cycle", "Cycle", "cycle_id", "block", "block_id",
    "run", "run_id", "period", "period_id",
}


@dataclass
class ModelSpec:
    name: str
    estimator: BaseEstimator
    param_grid: Optional[dict] = None


# -----------------------------------------------------------------------------
# Optional CLI arguments. In Spyder, you can ignore these; defaults above are used.
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replot corrected Fig. 5a and matched blocked-validation model curves."
    )
    parser.add_argument("--data", type=str, default=str(DATA_PATH))
    parser.add_argument("--ranking-file", type=str, default=str(RANKING_PATH))
    parser.add_argument("--target", type=str, default=TARGET_COLUMN)
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--max-k", type=int, default=MAX_K)
    parser.add_argument("--n-inferred-blocks", type=int, default=N_INFERRED_BLOCKS)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS)
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument("--recompute-mrmr", action="store_true", help="Ignore ranking CSV and recompute mRMR-MID.")
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Data and feature ranking
# -----------------------------------------------------------------------------
def ensure_output_dirs(out_dir: Path) -> None:
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path, target: str) -> tuple[pd.DataFrame, list[str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find the corrected feature table:\n{path}\n\n"
            "Check that the package is under C:\\Users\\ceyhu\\Downloads\\qcm_line_shape_RIE_package_v3."
        )
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Available columns are:\n{list(df.columns)}")

    features = []
    for col in df.columns:
        if col in NON_FEATURE_COLUMNS or col == target:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            features.append(col)

    if not features:
        raise ValueError("No numeric feature columns found after excluding metadata and target columns.")

    # Drop rows with incomplete data in the features/target used for modeling.
    before = len(df)
    df = df.dropna(subset=features + [target]).copy()
    after = len(df)
    if after < before:
        print(f"Dropped {before - after} rows with missing feature/target values.")

    return df, features


def load_or_compute_ranking(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    ranking_file: Path,
    max_k: int,
    recompute: bool = False,
) -> list[str]:
    if ranking_file.exists() and not recompute:
        rank_df = pd.read_csv(ranking_file)
        if "Feature" not in rank_df.columns:
            raise ValueError(f"Ranking file exists but has no 'Feature' column: {ranking_file}")
        ranked = [str(f) for f in rank_df["Feature"].tolist() if str(f) in features]
        if ranked:
            return ranked[: min(max_k, len(ranked))]
        warnings.warn("Ranking file contained no usable features; recomputing mRMR-MID.")

    return mrmr_mid_ranking(df[features], df[target].to_numpy(), max_k=max_k)


def mrmr_mid_ranking(X: pd.DataFrame, y: np.ndarray, max_k: int) -> list[str]:
    """Greedy continuous mRMR-MID ranking using mutual information estimates."""
    X_num = X.astype(float).replace([np.inf, -np.inf], np.nan)
    if X_num.isna().any().any():
        X_num = X_num.fillna(X_num.median(numeric_only=True))

    cols = list(X_num.columns)
    max_k = min(max_k, len(cols))
    relevance = mutual_info_regression(X_num.to_numpy(), y, random_state=RANDOM_STATE)
    relevance_map = dict(zip(cols, relevance))

    selected: list[str] = []
    remaining = cols.copy()
    redundancy_cache: dict[tuple[str, str], float] = {}

    def redundancy(a: str, b: str) -> float:
        key = tuple(sorted((a, b)))
        if key not in redundancy_cache:
            redundancy_cache[key] = float(
                mutual_info_regression(
                    X_num[[a]].to_numpy(),
                    X_num[b].to_numpy(),
                    random_state=RANDOM_STATE,
                )[0]
            )
        return redundancy_cache[key]

    while remaining and len(selected) < max_k:
        best_col = None
        best_score = -np.inf
        for col in remaining:
            if not selected:
                score = relevance_map[col]
            else:
                score = relevance_map[col] - float(np.mean([redundancy(col, s) for s in selected]))
            if score > best_score:
                best_col = col
                best_score = score
        assert best_col is not None
        selected.append(best_col)
        remaining.remove(best_col)

    return selected


def infer_contiguous_blocks(n_rows: int, n_blocks: int) -> np.ndarray:
    groups = np.full(n_rows, -1, dtype=int)
    for block_id, idx in enumerate(np.array_split(np.arange(n_rows), n_blocks), start=1):
        groups[idx] = block_id
    return groups


# -----------------------------------------------------------------------------
# Model definitions
# -----------------------------------------------------------------------------
def rmse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def make_scoring() -> dict:
    return {
        "r2": make_scorer(r2_score),
        "rmse": make_scorer(rmse_score, greater_is_better=False),
        "mae": make_scorer(mean_absolute_error, greater_is_better=False),
    }


def make_model_specs(n_jobs: int) -> list[ModelSpec]:
    specs: list[ModelSpec] = []

    specs.append(
        ModelSpec(
            name="Lasso",
            estimator=Pipeline([
                ("scaler", StandardScaler()),
                ("model", Lasso(max_iter=20000, tol=1e-4, selection="cyclic", random_state=RANDOM_STATE)),
            ]),
            param_grid={"model__alpha": np.logspace(-4, 1, 10)},
        )
    )

    specs.append(
        ModelSpec(
            name="Elastic Net",
            estimator=Pipeline([
                ("scaler", StandardScaler()),
                ("model", ElasticNet(max_iter=20000, tol=1e-4, selection="cyclic", random_state=RANDOM_STATE)),
            ]),
            param_grid={
                "model__alpha": np.logspace(-3, 1, 9),
                "model__l1_ratio": [0.1, 0.5, 0.9],
            },
        )
    )

    specs.append(
        ModelSpec(
            name="SVR",
            estimator=Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale", cache_size=500)),
            ]),
        )
    )

    specs.append(
        ModelSpec(
            name="Random Forest",
            estimator=RandomForestRegressor(
                n_estimators=120,
                max_depth=None,
                min_samples_leaf=1,
                max_features="sqrt",
                random_state=RANDOM_STATE,
                n_jobs=n_jobs,
            ),
        )
    )

    specs.append(
        ModelSpec(
            name="Gradient Boosting",
            estimator=GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.9,
                random_state=RANDOM_STATE,
            ),
        )
    )

    if XGBRegressor is not None:
        specs.append(
            ModelSpec(
                name="XGBoost",
                estimator=XGBRegressor(
                    n_estimators=80,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    tree_method="hist",
                    objective="reg:squarederror",
                    random_state=RANDOM_STATE,
                    n_jobs=n_jobs,
                    verbosity=0,
                ),
            )
        )
    else:
        print("WARNING: xgboost is not installed; XGBoost will be skipped.")

    if CatBoostRegressor is not None:
        specs.append(
            ModelSpec(
                name="CatBoost",
                estimator=CatBoostRegressor(
                    iterations=80,
                    learning_rate=0.05,
                    depth=6,
                    l2_leaf_reg=3,
                    subsample=0.9,
                    rsm=0.8,
                    random_state=RANDOM_STATE,
                    loss_function="RMSE",
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=n_jobs,
                ),
            )
        )
    else:
        print("WARNING: catboost is not installed; CatBoost will be skipped.")

    return specs


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
def make_cv_splits(protocol: str, n_rows: int, groups: Optional[np.ndarray] = None) -> list[tuple[np.ndarray, np.ndarray]]:
    dummy_x = np.zeros((n_rows, 1))
    dummy_y = np.zeros(n_rows)

    if protocol == PROTOCOL_5FOLD:
        return list(KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(dummy_x, dummy_y))

    if protocol == PROTOCOL_BLOCKED:
        if groups is None:
            raise ValueError("Blocked validation requires group labels.")
        return list(LeaveOneGroupOut().split(dummy_x, dummy_y, groups))

    raise ValueError(f"Unknown protocol: {protocol}")


def evaluate_one_model(
    X: pd.DataFrame,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    model_spec: ModelSpec,
    n_jobs: int,
) -> dict:
    scoring = make_scoring()

    if model_spec.param_grid is not None:
        grid = GridSearchCV(
            estimator=model_spec.estimator,
            param_grid=model_spec.param_grid,
            scoring=scoring,
            refit="rmse",  # maximizes negative RMSE, i.e. minimizes RMSE
            cv=cv_splits,
            return_train_score=False,
            n_jobs=n_jobs,
            error_score=np.nan,
        )
        grid.fit(X, y)
        best_idx = grid.best_index_
        cvres = grid.cv_results_
        return {
            "r2_mean": float(cvres["mean_test_r2"][best_idx]),
            "r2_std": float(cvres["std_test_r2"][best_idx]),
            "rmse_mean": float(-cvres["mean_test_rmse"][best_idx]),
            "rmse_std": float(cvres["std_test_rmse"][best_idx]),
            "mae_mean": float(-cvres["mean_test_mae"][best_idx]),
            "mae_std": float(cvres["std_test_mae"][best_idx]),
            "best_params": json.dumps(grid.best_params_),
        }

    # Manual CV is used for fixed-parameter models because some CatBoost/sklearn
    # version combinations fail inside sklearn.cross_validate due to tag handling.
    r2_values: list[float] = []
    rmse_values: list[float] = []
    mae_values: list[float] = []

    for train_idx, test_idx in cv_splits:
        estimator = copy.deepcopy(model_spec.estimator)
        estimator.fit(X.iloc[train_idx], y[train_idx])
        pred = estimator.predict(X.iloc[test_idx])
        r2_values.append(float(r2_score(y[test_idx], pred)))
        rmse_values.append(float(rmse_score(y[test_idx], pred)))
        mae_values.append(float(mean_absolute_error(y[test_idx], pred)))

    return {
        "r2_mean": float(np.nanmean(r2_values)),
        "r2_std": float(np.nanstd(r2_values, ddof=1)),
        "rmse_mean": float(np.nanmean(rmse_values)),
        "rmse_std": float(np.nanstd(rmse_values, ddof=1)),
        "mae_mean": float(np.nanmean(mae_values)),
        "mae_std": float(np.nanstd(mae_values, ddof=1)),
        "best_params": "fixed",
    }


def evaluate_protocol(
    df: pd.DataFrame,
    target: str,
    ranked_features: list[str],
    model_specs: list[ModelSpec],
    protocol: str,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    max_k: int,
    n_jobs: int,
) -> pd.DataFrame:
    y = df[target].to_numpy(dtype=float)
    max_k = min(max_k, len(ranked_features))
    rows: list[dict] = []

    for k in range(1, max_k + 1):
        selected = ranked_features[:k]
        X = df[selected].astype(float)
        print(f"{protocol}: k={k}/{max_k}")

        for model_spec in model_specs:
            print(f"  fitting {model_spec.name}...")
            try:
                metrics = evaluate_one_model(X, y, cv_splits, model_spec, n_jobs=n_jobs)
            except Exception as exc:
                warnings.warn(f"{protocol}, k={k}, model={model_spec.name} failed: {exc}")
                continue

            rows.append({
                "protocol": protocol,
                "model": model_spec.name,
                "k": k,
                "n_folds": len(cv_splits),
                "n_samples": len(df),
                "selected_features": ";".join(selected),
                **metrics,
            })

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Plotting and summaries
# -----------------------------------------------------------------------------
def model_order(models: Sequence[str]) -> list[str]:
    return [m for m in OFFICIAL_MODEL_ORDER if m in models] + [m for m in models if m not in OFFICIAL_MODEL_ORDER]


def plot_two_panel(results: pd.DataFrame, out_dir: Path, dpi: int) -> None:
    protocols = [PROTOCOL_5FOLD, PROTOCOL_BLOCKED]
    titles = ["a) Corrected shuffled 5-fold CV", "b) Blocked / cycle-hold-out validation"]
    models = model_order(results["model"].dropna().unique().tolist())

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), sharey=True, constrained_layout=True)

    for ax, protocol, title in zip(axes, protocols, titles):
        sub = results[results["protocol"] == protocol]
        for model in models:
            sm = sub[sub["model"] == model].sort_values("k")
            if sm.empty:
                continue
            ax.plot(sm["k"], sm["r2_mean"], marker="o", markersize=2.3, linewidth=1.2, label=model)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Number of top mRMR-MID features (k)", fontsize=8)
        ax.set_xlim(left=1)
        ax.grid(True, linewidth=0.4, alpha=0.4)
        ax.tick_params(axis="both", labelsize=7)

    finite_r2 = pd.to_numeric(results["r2_mean"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if not finite_r2.empty:
        ymin = min(-0.05, float(finite_r2.min()) - 0.05)
        ymax = max(1.02, float(finite_r2.max()) + 0.03)
        for ax in axes:
            ax.set_ylim(ymin, ymax)

    axes[0].set_ylabel("Validation $R^2$", fontsize=8)

    handles, labels = axes[1].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.10))

    stem = "Figure5_model_validation_comparison"
    fig.savefig(out_dir / "figures" / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_dir / "figures" / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(out_dir / "figures" / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def summarize_best(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (protocol, model), sub in results.groupby(["protocol", "model"], sort=False):
        clean = sub.dropna(subset=["r2_mean"])
        if clean.empty:
            continue
        best = clean.loc[clean["r2_mean"].idxmax()]
        rows.append({
            "protocol": protocol,
            "model": model,
            "best_k_by_r2": int(best["k"]),
            "best_r2_mean": float(best["r2_mean"]),
            "rmse_at_best_r2": float(best["rmse_mean"]),
            "mae_at_best_r2": float(best["mae_mean"]),
            "best_params": best.get("best_params", ""),
        })
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    ranking_path = Path(args.ranking_file)
    out_dir = Path(args.out_dir)
    ensure_output_dirs(out_dir)

    print("Loading corrected dataset:", data_path)
    df, features = load_dataset(data_path, args.target)
    print(f"Rows: {len(df)}")
    print(f"Feature columns used: {len(features)}")
    print("Important: source_row is excluded from the predictors.")

    ranked_features = load_or_compute_ranking(
        df=df,
        features=features,
        target=args.target,
        ranking_file=ranking_path,
        max_k=args.max_k,
        recompute=args.recompute_mrmr,
    )
    print(f"Ranked features used: {len(ranked_features)}")
    print("Top 10 features:", ranked_features[:10])

    groups = infer_contiguous_blocks(len(df), args.n_inferred_blocks)
    cv_5fold = make_cv_splits(PROTOCOL_5FOLD, len(df))
    cv_blocked = make_cv_splits(PROTOCOL_BLOCKED, len(df), groups=groups)
    model_specs = make_model_specs(args.n_jobs)
    print("Models:", ", ".join(spec.name for spec in model_specs))

    fivefold = evaluate_protocol(
        df=df,
        target=args.target,
        ranked_features=ranked_features,
        model_specs=model_specs,
        protocol=PROTOCOL_5FOLD,
        cv_splits=cv_5fold,
        max_k=args.max_k,
        n_jobs=args.n_jobs,
    )
    fivefold.to_csv(out_dir / "tables" / "figure5_corrected_5fold_curves.csv", index=False)

    blocked = evaluate_protocol(
        df=df,
        target=args.target,
        ranked_features=ranked_features,
        model_specs=model_specs,
        protocol=PROTOCOL_BLOCKED,
        cv_splits=cv_blocked,
        max_k=args.max_k,
        n_jobs=args.n_jobs,
    )
    blocked.to_csv(out_dir / "tables" / "figure5_blocked_curves.csv", index=False)

    results = pd.concat([fivefold, blocked], ignore_index=True)
    results.to_csv(out_dir / "tables" / "figure5_combined_model_curves.csv", index=False)

    best = summarize_best(results)
    best.to_csv(out_dir / "tables" / "figure5_best_models_summary.csv", index=False)

    plot_two_panel(results, out_dir=out_dir, dpi=args.dpi)

    notes = [
        f"Data: {data_path}",
        f"Target: {args.target}",
        f"Rows: {len(df)}",
        f"Feature count after excluding metadata: {len(features)}",
        "Excluded metadata: source_row",
        f"Ranking file: {ranking_path}",
        f"Max k: {args.max_k}",
        f"Inferred temporal blocks: {args.n_inferred_blocks}",
        f"Models: {', '.join(spec.name for spec in model_specs)}",
        "Protocol 1: corrected shuffled 5-fold CV using the corrected feature table.",
        "Protocol 2: blocked / cycle-hold-out validation using 7 contiguous row-order blocks.",
        "For grid-search models, the plotted point is the CV mean at the hyperparameter set minimizing RMSE.",
    ]
    (out_dir / "logs" / "run_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")

    print("\nDone.")
    print("Figure PNG:", out_dir / "figures" / "Figure5_model_validation_comparison.png")
    print("Figure SVG:", out_dir / "figures" / "Figure5_model_validation_comparison.svg")
    print("Combined table:", out_dir / "tables" / "figure5_combined_model_curves.csv")
    print("\nBest R² per model/protocol:")
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
