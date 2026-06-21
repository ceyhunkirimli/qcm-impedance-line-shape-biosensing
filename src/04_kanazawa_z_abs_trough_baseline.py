"""Compute row-matched Kanazawa baseline from Z_abs_trough and refresh figures.

This script uses the series-resonance frequency position represented by
Z_abs_trough (fs). The water reference is the mean fs of the 10 rows with the
smallest absolute flow-derived concentration. A Kanazawa-Gordon lookup table is
built from 0 to 2 % v/v glycerol at 21 °C using the same density/viscosity model
as density_viscosity_glycerine_mix.m. Measured frequency shifts are inverted by
nearest/interpolated lookup and clipped to the nominal experimental range.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "line_shape_ready_corrected_legacy_consensus.csv"
PP_MAT = ROOT / "data" / "input" / "pp_withflow.mat"
TABLE_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

BLOCKED_OOF = TABLE_DIR / "blocked_oof_predictions_k30.csv"
BLOCK_METRICS = TABLE_DIR / "blocked_metrics_k30.csv"
VALIDATION_SUMMARY = TABLE_DIR / "validation_summary_k30.csv"

GOOD_START = 1167  # MATLAB 1168, converted to zero-based Python index
GOOD_STOP = 1848
TARGET_ROWS = np.arange(1, 680)
TIME_STRETCH = 4.0

TEMPERATURE_C = 21.0
MU_Q = 2.947e10
RHO_Q = 2650.0
# Legacy Z_abs_trough vacuum/unloaded reference used in previous code comments.
# The row-matched inversion uses relative shifts versus the measured water row,
# so this value only enters the Kanazawa scale factor.
F0_HZ = 10010899.31420776
N_WATER_ROWS = 10
PRIMARY_MAX_CONC_PERCENT = 2.0
DIAGNOSTIC_MAX_CONC_PERCENT = 10.0
GRID_STEP_PERCENT = 0.0001


def density_viscosity_glycerine_mix(fraction_glyc: np.ndarray, temperature_c: float = TEMPERATURE_C) -> tuple[np.ndarray, np.ndarray]:
    """Python translation of density_viscosity_glycerine_mix.m.

    Parameters
    ----------
    fraction_glyc:
        Glycerol volume fraction as a fraction, e.g. 0.02 for 2 % v/v.
    temperature_c:
        Temperature in degrees Celsius.
    """
    fraction_glyc = np.asarray(fraction_glyc, dtype=float)
    volume_glycerol = fraction_glyc
    volume_water = 1.0 - fraction_glyc

    density_glycerol = 1273.3 - 0.6121 * temperature_c
    density_water = 1000.0 * (1.0 - ((abs(temperature_c - 3.98)) / 615.0) ** 1.71)

    mass_glycerol = density_glycerol * volume_glycerol
    mass_water = density_water * volume_water
    mass_fraction = mass_glycerol / (mass_glycerol + mass_water)

    viscosity_glycerol = 0.001 * 12100.0 * np.exp((-1233.0 + temperature_c) * temperature_c / (9900.0 + 70.0 * temperature_c))
    viscosity_water = 0.001 * 1.790 * np.exp((-1230.0 - temperature_c) * temperature_c / (36100.0 + 360.0 * temperature_c))

    a = 0.705 - 0.0017 * temperature_c
    b = (4.9 + 0.036 * temperature_c) * a ** 2.5
    alpha = 1.0 - mass_fraction + (a * b * mass_fraction * (1.0 - mass_fraction)) / (a * mass_fraction + b * (1.0 - mass_fraction))
    A = np.log(viscosity_water / viscosity_glycerol)
    viscosity_mix = viscosity_glycerol * np.exp(A * alpha)

    c = 1.78e-6 * temperature_c ** 2 - 1.82e-4 * temperature_c + 1.41e-2
    contraction = 1.0 + (c * np.sin((mass_fraction) ** 1.31 * np.pi) ** 0.81)
    density_mix = (density_glycerol * fraction_glyc + density_water * (1.0 - fraction_glyc)) * contraction
    return density_mix, viscosity_mix


def kanazawa_absolute_shift_hz(fraction_glyc: np.ndarray) -> np.ndarray:
    rho, eta = density_viscosity_glycerine_mix(fraction_glyc, TEMPERATURE_C)
    return -F0_HZ ** 1.5 * np.sqrt(eta * rho / (np.pi * MU_Q * RHO_Q))


def build_lookup(max_conc_percent: float) -> pd.DataFrame:
    grid_percent = np.arange(0.0, max_conc_percent + GRID_STEP_PERCENT / 2.0, GRID_STEP_PERCENT)
    grid_fraction = grid_percent / 100.0
    rho, eta = density_viscosity_glycerine_mix(grid_fraction, TEMPERATURE_C)
    abs_shift = kanazawa_absolute_shift_hz(grid_fraction)
    rel_shift = abs_shift - abs_shift[0]
    return pd.DataFrame({
        "concentration_percent_vv": grid_percent,
        "fraction_glycerol_vv": grid_fraction,
        "density_kg_m3": rho,
        "viscosity_Pa_s": eta,
        "kanazawa_absolute_shift_hz": abs_shift,
        "kanazawa_relative_shift_vs_water_hz": rel_shift,
    })


def invert_shift(measured_relative_shift_hz: np.ndarray, lookup: pd.DataFrame) -> np.ndarray:
    # Lookup shift is monotone decreasing; sort ascending for np.interp.
    x = lookup["kanazawa_relative_shift_vs_water_hz"].to_numpy()
    y = lookup["concentration_percent_vv"].to_numpy()
    order = np.argsort(x)
    return np.interp(measured_relative_shift_hz, x[order], y[order], left=y[order][0], right=y[order][-1])


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def attach_z_abs_trough_frequency(df: pd.DataFrame) -> pd.DataFrame:
    pp = sio.loadmat(PP_MAT, squeeze_me=True, struct_as_record=False)
    r_time = pp["R_time"][GOOD_START:GOOD_STOP] * TIME_STRETCH
    target_time = r_time[TARGET_ROWS]
    z_time = pp["Z_abs_trough_time"][GOOD_START:GOOD_STOP] * TIME_STRETCH
    z_freq = pp["Z_abs_trough"][GOOD_START:GOOD_STOP]
    z_aligned = np.interp(target_time, z_time, z_freq)
    z_by_source_row = pd.Series(z_aligned, index=TARGET_ROWS)
    out = df.copy()
    out["Z_abs_trough_fs_Hz"] = out["source_row"].map(z_by_source_row)
    if out["Z_abs_trough_fs_Hz"].isna().any():
        raise RuntimeError("Some ready rows could not be matched to Z_abs_trough frequency.")
    return out


def compute_kanazawa() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(DATA)
    df = attach_z_abs_trough_frequency(df)

    water_idx = df["Concentration"].abs().nsmallest(N_WATER_ROWS).index
    f_water = float(df.loc[water_idx, "Z_abs_trough_fs_Hz"].mean())
    df["kanazawa_water_reference_flag"] = False
    df.loc[water_idx, "kanazawa_water_reference_flag"] = True
    df["Z_abs_trough_shift_vs_water_Hz"] = df["Z_abs_trough_fs_Hz"] - f_water

    primary_lookup = build_lookup(PRIMARY_MAX_CONC_PERCENT)
    diagnostic_lookup = build_lookup(DIAGNOSTIC_MAX_CONC_PERCENT)
    df["Kanazawa_concentration_percent_vv"] = invert_shift(df["Z_abs_trough_shift_vs_water_Hz"].to_numpy(), primary_lookup)
    df["Kanazawa_concentration_percent_vv_extended_0_10"] = invert_shift(df["Z_abs_trough_shift_vs_water_Hz"].to_numpy(), diagnostic_lookup)

    y = df["Concentration"].to_numpy()
    primary = metric_dict(y, df["Kanazawa_concentration_percent_vv"].to_numpy())
    extended = metric_dict(y, df["Kanazawa_concentration_percent_vv_extended_0_10"].to_numpy())
    summary = pd.DataFrame([
        {
            "baseline": "Kanazawa_Z_abs_trough_fs_constrained_0_2_percent",
            "temperature_C": TEMPERATURE_C,
            "f0_Hz": F0_HZ,
            "water_reference_Hz": f_water,
            "water_reference_rows": N_WATER_ROWS,
            "lookup_max_concentration_percent_vv": PRIMARY_MAX_CONC_PERCENT,
            **primary,
        },
        {
            "baseline": "Kanazawa_Z_abs_trough_fs_diagnostic_0_10_percent",
            "temperature_C": TEMPERATURE_C,
            "f0_Hz": F0_HZ,
            "water_reference_Hz": f_water,
            "water_reference_rows": N_WATER_ROWS,
            "lookup_max_concentration_percent_vv": DIAGNOSTIC_MAX_CONC_PERCENT,
            **extended,
        },
    ])

    keep_cols = [
        "source_row", "Concentration", "Z_abs_trough_fs_Hz",
        "kanazawa_water_reference_flag", "Z_abs_trough_shift_vs_water_Hz",
        "Kanazawa_concentration_percent_vv",
        "Kanazawa_concentration_percent_vv_extended_0_10",
    ]
    df[keep_cols].to_csv(TABLE_DIR / "kanazawa_z_abs_trough_row_matched_predictions.csv", index=False)
    primary_lookup.to_csv(TABLE_DIR / "kanazawa_lookup_0_2_percent.csv", index=False)
    diagnostic_lookup.iloc[::100].to_csv(TABLE_DIR / "kanazawa_lookup_0_10_percent_decimated.csv", index=False)
    summary.to_csv(TABLE_DIR / "kanazawa_z_abs_trough_summary.csv", index=False)

    return df[keep_cols], summary, primary_lookup


def refresh_validation_summary(kan_summary: pd.DataFrame) -> None:
    if not VALIDATION_SUMMARY.exists():
        return
    val = pd.read_csv(VALIDATION_SUMMARY)
    primary = kan_summary.iloc[0]
    row = {
        "validation": "row_matched_kanazawa_z_abs_trough_constrained_0_2_percent",
        "R2": primary["R2"],
        "RMSE": primary["RMSE"],
        "MAE": primary["MAE"],
    }
    val = val[~val["validation"].eq(row["validation"])]
    val = pd.concat([val, pd.DataFrame([row])], ignore_index=True)
    val.to_csv(VALIDATION_SUMMARY, index=False)


def refresh_figures(kan: pd.DataFrame) -> None:
    if not BLOCKED_OOF.exists():
        return
    oof = pd.read_csv(BLOCKED_OOF)
    block_metrics = pd.read_csv(BLOCK_METRICS)
    merged = oof.merge(
        kan[["source_row", "Kanazawa_concentration_percent_vv"]],
        on="source_row", how="left"
    )
    merged["kanazawa_residual"] = merged["Kanazawa_concentration_percent_vv"] - merged["y_true"]

    model_metrics = metric_dict(merged["y_true"].to_numpy(), merged["y_pred"].to_numpy())
    kan_metrics = metric_dict(merged["y_true"].to_numpy(), merged["Kanazawa_concentration_percent_vv"].to_numpy())

    kan_block_rows = []
    for b in sorted(merged["block"].unique()):
        part = merged[merged["block"] == b]
        kan_block_rows.append({"block": b, "n_test": len(part), **metric_dict(part["y_true"].to_numpy(), part["Kanazawa_concentration_percent_vv"].to_numpy())})
    kan_block = pd.DataFrame(kan_block_rows)
    kan_block.to_csv(TABLE_DIR / "kanazawa_block_metrics.csv", index=False)

    # Figure 6: blocked validation with Kanazawa comparator.
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    ax = axes[0, 0]
    ax.plot(merged["order"], merged["y_true"], linewidth=1.8, label="Measured concentration")
    ax.plot(merged["order"], merged["y_pred"], linewidth=1.3, linestyle="--", label="Line-shape model (blocked OOF)")
    ax.plot(merged["order"], merged["Kanazawa_concentration_percent_vv"], linewidth=1.1, linestyle=":", label="Kanazawa fs baseline")
    for b in sorted(merged["block"].unique()):
        block = merged[merged["block"] == b]
        ax.axvspan(block["order"].min(), block["order"].max(), alpha=0.06)
    ax.set_xlabel("Sweep order")
    ax.set_ylabel("Glycerol concentration (% v/v)")
    ax.set_title("Temporally blocked out-of-fold prediction")
    ax.legend(frameon=True)

    ax = axes[0, 1]
    xpos = np.arange(len(block_metrics))
    width = 0.38
    ax.bar(xpos - width / 2, block_metrics["RMSE"], width=width, label="Line-shape model")
    ax.bar(xpos + width / 2, kan_block["RMSE"], width=width, label="Kanazawa fs baseline")
    ax.axhline(model_metrics["RMSE"], linestyle="--", linewidth=1.0)
    ax.axhline(kan_metrics["RMSE"], linestyle=":", linewidth=1.0)
    ax.set_xticks(xpos)
    ax.set_xticklabels(block_metrics["block"].astype(str))
    ax.set_xlabel("Held-out temporal block")
    ax.set_ylabel("RMSE (% v/v)")
    ax.set_title("Error by held-out block")
    ax.legend(frameon=True)

    ax = axes[1, 0]
    ax.scatter(merged["y_true"], merged["y_pred"], s=18, alpha=0.72, label=f"Line-shape R²={model_metrics['R2']:.3f}")
    ax.scatter(merged["y_true"], merged["Kanazawa_concentration_percent_vv"], s=18, alpha=0.45, marker="x", label=f"Kanazawa R²={kan_metrics['R2']:.3f}")
    lo = min(merged["y_true"].min(), merged["y_pred"].min(), merged["Kanazawa_concentration_percent_vv"].min())
    hi = max(merged["y_true"].max(), merged["y_pred"].max(), merged["Kanazawa_concentration_percent_vv"].max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0)
    ax.set_xlabel("Measured concentration (% v/v)")
    ax.set_ylabel("Predicted concentration (% v/v)")
    ax.set_title("Parity comparison")
    ax.legend(frameon=True)

    ax = axes[1, 1]
    ax.plot(merged["order"], merged["residual"], linewidth=1.1, label="Line-shape residual")
    ax.plot(merged["order"], merged["kanazawa_residual"], linewidth=1.0, linestyle=":", label="Kanazawa residual")
    ax.axhline(0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Sweep order")
    ax.set_ylabel("Residual (% v/v)")
    ax.set_title(f"Overall RMSE: line-shape={model_metrics['RMSE']:.3f}, Kanazawa={kan_metrics['RMSE']:.3f}")
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure6_temporally_blocked_validation.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure6_temporally_blocked_validation.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 7: real-time tracking with Kanazawa comparator.
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    ax.plot(merged["order"], merged["y_true"], linewidth=2.0, label="Measured concentration")
    ax.plot(merged["order"], merged["y_pred"], linewidth=1.4, linestyle="--", label="Line-shape model (blocked OOF)")
    ax.plot(merged["order"], merged["Kanazawa_concentration_percent_vv"], linewidth=1.1, linestyle=":", label="Kanazawa fs baseline")
    ax.set_ylabel("Glycerol concentration (% v/v)")
    ax.set_title("Real-time concentration tracking from impedance line-shape descriptors")
    ax.legend(frameon=True)

    ax = axes[1]
    ax.plot(merged["order"], merged["residual"], linewidth=1.1, label="Line-shape residual")
    ax.plot(merged["order"], merged["kanazawa_residual"], linewidth=1.0, linestyle=":", label="Kanazawa residual")
    ax.axhline(0, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Sweep order")
    ax.set_ylabel("Residual (% v/v)")
    ax.set_title(
        f"RMSE / MAE: line-shape={model_metrics['RMSE']:.3f}/{model_metrics['MAE']:.3f}; "
        f"Kanazawa={kan_metrics['RMSE']:.3f}/{kan_metrics['MAE']:.3f}"
    )
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "Figure7_realtime_tracking.png", dpi=600, bbox_inches="tight")
    fig.savefig(FIG_DIR / "Figure7_realtime_tracking.pdf", bbox_inches="tight")
    plt.close(fig)

    merged.to_csv(TABLE_DIR / "blocked_oof_with_kanazawa_z_abs_trough.csv", index=False)


def main() -> None:
    kan, summary, _lookup = compute_kanazawa()
    refresh_validation_summary(summary)
    refresh_figures(kan)
    print(summary.to_string(index=False))
    print(f"Saved row-matched Kanazawa files to {TABLE_DIR}")
    print(f"Refreshed figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
