# Results: Bangladesh-specific diagnostic model

## Primary grouped nested validation

At the prespecified EC1:5 cutoff of 1.05 dS/m, the Bangladesh-specific model
was evaluated using five outer 2 km grouped folds. LASSO selection, model
tuning, stacking and probability-threshold selection were repeated within
each outer training partition.

- n = 245: 117 positive and 128 negative observations
- ROC AUC = 0.802 (95% CI 0.745-0.859)
- Accuracy = 0.759
- Sensitivity = 0.769
- Specificity = 0.750
- Precision = 0.738
- Balanced accuracy = 0.760
- F1 = 0.753
- Confusion counts: TP = 90, TN = 96, FP = 32, FN = 27

The majority-class accuracy baseline is 0.522. The all-positive positive-class
F1 baseline is 0.646. The nested result therefore improves materially on both
simple baselines.

Performance was reasonably stable across the prespecified 0.75-1.25 dS/m
EC1:5 sweep: ROC AUC ranged from 0.785 to 0.819 and accuracy from 0.739 to
0.767. This supports robustness to plausible uncertainty in the EC-method
threshold bridge.

## Campaign transfer

- Train 2024, test 2025: ROC AUC = 0.780; balanced accuracy = 0.693;
  sensitivity = 0.472; specificity = 0.915; F1 = 0.602.
- Train 2025, test 2024: ROC AUC = 0.817; balanced accuracy = 0.752;
  sensitivity = 0.750; specificity = 0.754; F1 = 0.744.

The ranking signal transfers in both temporal directions, but the asymmetric
threshold-dependent results show that probability calibration and/or the
predictor distributions differ between campaigns.

## Reciprocal transfer to India

The final Bangladesh model used 12 LASSO-selected predictors: Green, Red, NIR,
SWIR2, NDVI, NDSI1, NDSI2, SI5, NBR, NBSWIR2, NRSWIR1 and NNIRSWIR1. Its
Bangladesh-only out-of-fold probability threshold was 0.535.

Applied without recalibration to all 108 India observations:

- ROC AUC = 0.740 (95% CI 0.638-0.841)
- Accuracy = 0.602
- Sensitivity = 0.781
- Specificity = 0.526
- Precision = 0.410
- Balanced accuracy = 0.654
- F1 = 0.538

The reciprocal model retains useful rank discrimination in India but its fixed
Bangladesh probability cutoff produces many false positives. This supports the
interpretation that the general spectral signal transfers, while local class
prevalence, environmental conditions and probability calibration matter.

## Recommended role in the paper

This result should remain a secondary robustness analysis. It does not justify
replacing the India-developed primary model: the intended application domain is
India, the India data use the primary EC1:2 laboratory method, and Bangladesh
requires an EC1:5 threshold bridge. However, the stronger local Bangladesh
nested result and the two reciprocal-transfer AUCs provide useful evidence
that locally trained/recalibrated implementations may improve performance when
CoSal is transferred to a new coastal domain.
