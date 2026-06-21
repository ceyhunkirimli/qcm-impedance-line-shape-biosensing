"""Compute mRMR-MID ranking for the corrected QCM line-shape dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "line_shape_ready_corrected_legacy_consensus.csv"
OUT_DIR = ROOT / "results" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "mrmr_mid_scores_corrected.csv"


def mrmr_mid(x_df: pd.DataFrame, y: np.ndarray, random_state: int = 42) -> pd.DataFrame:
    features = list(x_df.columns)
    x = x_df.to_numpy()
    relevance = mutual_info_regression(x, y, random_state=random_state)
    relevance_map = dict(zip(features, relevance))

    selected: list[str] = []
    scores: list[float] = []
    redundancy_cache: dict[tuple[str, str], float] = {}

    for _ in range(len(features)):
        best_feature = None
        best_score = -np.inf
        for f in features:
            if f in selected:
                continue
            if selected:
                redundancies = []
                for s in selected:
                    key = (f, s)
                    if key not in redundancy_cache:
                        redundancy_cache[key] = mutual_info_regression(
                            x_df[[f]].to_numpy(), x_df[s].to_numpy(), random_state=random_state
                        )[0]
                    redundancies.append(redundancy_cache[key])
                redundancy = float(np.mean(redundancies))
            else:
                redundancy = 0.0
            score = relevance_map[f] - redundancy
            if score > best_score:
                best_feature = f
                best_score = score
        selected.append(best_feature)  # type: ignore[arg-type]
        scores.append(float(best_score))

    return pd.DataFrame({
        "Feature": selected,
        "MID_Score": scores,
        "Rank": np.arange(1, len(selected) + 1),
    })


def main() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    features = [c for c in df.columns if c not in ["Concentration", "source_row"]]
    ranked = mrmr_mid(df[features], df["Concentration"].to_numpy())
    ranked.to_csv(OUT, index=False)
    print(f"Saved mRMR-MID ranking: {OUT}")
    print(ranked.head(12).to_string(index=False))
    return ranked


if __name__ == "__main__":
    main()
