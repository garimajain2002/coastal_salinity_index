# Bangladesh-specific CoSal diagnostic experiment

This folder is deliberately separate from the primary India-developed CoSal-SA
analysis. Nothing in this folder changes the frozen India model, its selected
predictors, its probability threshold, or the manuscript results.

## Purpose

The experiment asks whether a model developed locally from the 245 eligible
Bangladesh observations performs better within Bangladesh, and whether that
model transfers back to the 108 India observations.

The primary Bangladesh class definition is fixed at EC1:5 >= 1.05 dS/m. A
prespecified 0.75-1.25 dS/m sweep is used only to diagnose sensitivity of the
reported performance to the EC-method conversion.

## Analysis safeguards

- Bangladesh points are assigned to 2 km x 2 km cells in UTM zone 45N.
- Five outer grouped folds provide the Bangladesh performance estimate.
- Within every outer training fold, LASSO selection, model tuning, stacking,
  and probability-threshold selection are repeated using grouped inner folds.
- Each outer fold remains untouched until prediction.
- Campaign-transfer tests train on 2024 and test on 2025, and vice versa.
- A final Bangladesh model is fitted only for the reciprocal-transfer
  diagnostic on India. Its threshold comes from Bangladesh grouped
  out-of-fold predictions, not India labels.

## Files

- `code/01_run_bangladesh_specific_experiment.R`: complete reproducible run.
- `outputs/`: created by the script; contains predictions, metrics, selected
  predictors, audit tables, figures, fitted objects and software versions.

## Run

Run the script from the project root. The script reads the finalized v5 model
inputs but writes only inside this experiment folder.

