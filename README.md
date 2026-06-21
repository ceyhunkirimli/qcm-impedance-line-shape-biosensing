# Corrected Figure 5a + blocked-validation replot patch

This patch is for rebuilding the model-comparison part of Figure 5 after correcting the MATLAB feature-export bug.

## What to run

From the project root, after placing the corrected 52-feature table at `data/processed/qcm_features_corrected.csv`:

```bash
python src/replot_figure5_model_validation.py \
  --data data/processed/qcm_features_corrected.csv \
  --target concentration_percent \
  --block-column cycle \
  --out-dir results/figure5_replot
```

If your target column is named `concentration` rather than `concentration_percent`, use:

```bash
python src/replot_figure5_model_validation.py \
  --data data/processed/qcm_features_corrected.csv \
  --target concentration \
  --block-column cycle \
  --out-dir results/figure5_replot
```

If you already have result CSVs from another script, plot them directly:

```bash
python src/replot_figure5_model_validation.py \
  --fivefold-results results/tables/figure5_corrected_5fold_curves.csv \
  --blocked-results results/tables/figure5_blocked_curves.csv \
  --out-dir results/figure5_replot
```

## Outputs

The script writes:

```text
results/figure5_replot/figures/Figure5_model_validation_comparison.png
results/figure5_replot/figures/Figure5_model_validation_comparison.svg
results/figure5_replot/tables/figure5_combined_model_curves.csv
results/figure5_replot/tables/figure5_best_models_summary.csv
results/figure5_replot/tables/figure5_fivefold_curves.csv
results/figure5_replot/tables/figure5_blocked_curves.csv
results/figure5_replot/tables/figure5_fivefold_mrmr_rankings.csv
results/figure5_replot/tables/figure5_blocked_mrmr_rankings.csv
```

## Model set

The official seven-model comparison is preserved:

- Lasso
- Elastic Net
- SVR
- Random Forest
- Gradient Boosting
- XGBoost
- CatBoost

The script also has `--include-linear-ridge`, but I would not use it for the main Fig. 5 unless the Methods section is revised to include those two in the official benchmark.

## Validation logic

Default behavior is deliberately stricter than the old fixed-ranking plot:

```text
--ranking-scope per_fold
```

This recomputes mRMR-MID using only the training part of each outer fold. That avoids information leakage from the held-out fold.

If the goal is to reproduce the old visual style exactly, use:

```bash
--ranking-scope global
```

but this is weaker methodologically and should be described carefully.

## MATLAB bug protection

The script does not fix the MATLAB curve-fitting/export code itself. It assumes that the corrected feature CSV has already been regenerated. It does, however, stop execution if it detects duplicate feature names or suspicious duplicated numerical columns, including the previously discussed `Z_abs2_a2`-type duplication/mis-export issue.

If the script fails with a duplicate-feature warning, the correct action is to regenerate the feature table from MATLAB, not to suppress the warning. The flag `--allow-suspicious-duplicates` exists only for debugging.

## Recommended figure restructuring

I recommend replacing the current Fig. 5 layout with:

- **Fig. 5a:** corrected shuffled 5-fold CV R² vs top-k mRMR features.
- **Fig. 5b:** blocked/cycle-hold-out R² vs top-k mRMR features.
- **Fig. 5c:** actual vs predicted concentration for the final selected model, preferably under blocked validation, compared with Kanazawa.

Move the cumulative RMSE / RMSE-ratio panel to Supplementary. It is useful, but less central than the corrected cross-validation comparison.

## Draft caption fragment

**Figure 5.** Model performance under shuffled and blocked validation. (a) Corrected shuffled five-fold cross-validation performance, plotted as validation R² versus the number of top-ranked mRMR-MID descriptors. (b) Matched blocked/cycle-hold-out validation using the same model family and feature-ranking procedure. The gap between panels quantifies the loss in apparent performance when temporally adjacent sweeps are no longer shared between training and validation folds, while preserving the relative comparison among linear, kernel, and ensemble regressors.
