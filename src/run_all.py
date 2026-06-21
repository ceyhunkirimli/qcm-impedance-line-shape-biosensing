"""Run the corrected QCM line-shape analysis package."""
from __future__ import annotations

import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in [
    "01_rebuild_corrected_dataset.py",
    "02_mrmr_ranking.py",
    "03_blocked_validation_and_tracking.py",
    "04_kanazawa_z_abs_trough_baseline.py",
    "05_feature_ablation.py",
]:
    print("\n=== Running", script, "===")
    runpy.run_path(str(HERE / script), run_name="__main__")
