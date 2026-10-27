# Regenerate aggregate tables from saved predictions without refitting models.
# This companion script exists only to correct/refresh reporting outputs.

library(dplyr)
library(pROC)

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")
OUT <- "bangladesh_model_experiment/outputs"
BANGLADESH_EC15_CUTOFF <- 1.05
BANGLADESH_EC15_SWEEP <- seq(0.75, 1.25, by = 0.05)

classification_metrics <- function(observed, probability, threshold, dataset) {
  observed <- factor(observed, levels = c("X0", "X1"))
  predicted <- factor(ifelse(probability >= threshold, "X1", "X0"), levels = c("X0", "X1"))
  tab <- table(observed, predicted)
  tn <- unname(tab["X0", "X0"]); fp <- unname(tab["X0", "X1"])
  fn <- unname(tab["X1", "X0"]); tp <- unname(tab["X1", "X1"])
  ratio <- function(a, b) if (b == 0) NA_real_ else a / b
  sensitivity <- ratio(tp, tp + fn); specificity <- ratio(tn, tn + fp)
  precision <- ratio(tp, tp + fp)
  data.frame(
    dataset, n = length(observed), threshold = if (length(threshold) == 1L) threshold else NA_real_,
    TP = tp, TN = tn, FP = fp, FN = fn,
    accuracy = ratio(tp + tn, sum(tab)), sensitivity, specificity, precision,
    balanced_accuracy = mean(c(sensitivity, specificity), na.rm = TRUE),
    F1 = ratio(2 * precision * sensitivity, precision + sensitivity)
  )
}

auc_summary <- function(observed, probability, dataset) {
  object <- roc(as.integer(observed == "X1"), probability,
                levels = c(0, 1), direction = "<", quiet = TRUE)
  interval <- ci.auc(object, method = "delong")
  data.frame(
    dataset, n = length(observed), positives = sum(observed == "X1"),
    negatives = sum(observed == "X0"), ROC_AUC = as.numeric(auc(object)),
    CI95_lower = as.numeric(interval[1]), CI95_upper = as.numeric(interval[3])
  )
}

predictions <- read.csv(file.path(OUT, "bangladesh_nested_oof_predictions.csv"))
predictions$observed <- factor(predictions$observed, levels = c("X0", "X1"))
metrics <- classification_metrics(
  predictions$observed, predictions$probability,
  predictions$training_only_probability_threshold,
  "Bangladesh grouped nested CV"
)
auc <- auc_summary(predictions$observed, predictions$probability,
                   "Bangladesh grouped nested CV")
write.csv(metrics, file.path(OUT, "bangladesh_nested_cv_metrics.csv"), row.names = FALSE)
write.csv(auc, file.path(OUT, "bangladesh_nested_cv_auc.csv"), row.names = FALSE)

sweep <- bind_rows(lapply(BANGLADESH_EC15_SWEEP, function(cutoff) {
  observed <- factor(ifelse(predictions$EC15 >= cutoff, "X1", "X0"),
                     levels = c("X0", "X1"))
  cbind(
    data.frame(EC1_5_cutoff_dS_m = cutoff, preferred = cutoff == BANGLADESH_EC15_CUTOFF,
               positives = sum(observed == "X1"), negatives = sum(observed == "X0"),
               majority_baseline_accuracy = max(sum(observed == "X1"), sum(observed == "X0")) / length(observed),
               all_positive_baseline_F1 = 2 * sum(observed == "X1") /
                 (2 * sum(observed == "X1") + sum(observed == "X0"))),
    auc_summary(observed, predictions$probability, "Bangladesh grouped nested CV") %>%
      select(ROC_AUC, CI95_lower, CI95_upper),
    classification_metrics(
      observed, predictions$probability,
      predictions$training_only_probability_threshold,
      "Bangladesh grouped nested CV"
    ) %>% select(TP:F1)
  )
}))
write.csv(sweep, file.path(OUT, "bangladesh_nested_cv_ec15_sensitivity.csv"), row.names = FALSE)

png(file.path(OUT, "bangladesh_nested_cv_ec15_sensitivity.png"),
    width = 1800, height = 1200, res = 180)
matplot(
  sweep$EC1_5_cutoff_dS_m,
  sweep[, c("ROC_AUC", "sensitivity", "specificity", "F1", "balanced_accuracy")],
  type = "b", pch = 16, lty = 1, ylim = c(0, 1),
  xlab = expression(paste("Bangladesh ", EC[1:5], " cutoff (dS/m)")),
  ylab = "Performance", main = "Bangladesh-specific grouped nested validation"
)
abline(v = BANGLADESH_EC15_CUTOFF, lty = 2)
legend("bottomleft", legend = c("ROC AUC", "Sensitivity", "Specificity", "F1", "Balanced accuracy"),
       col = 1:5, pch = 16, lty = 1, bty = "n")
dev.off()

india_auc <- read.csv(file.path(OUT, "reciprocal_bangladesh_to_india_auc.csv"))
groups <- read.csv(file.path(OUT, "bangladesh_2km_group_audit.csv"))
writeLines(c(
  "Bangladesh-specific CoSal diagnostic experiment",
  paste("Summary refreshed:", Sys.time()),
  paste("Bangladesh observations:", nrow(predictions)),
  paste("Bangladesh 2 km groups:", length(unique(groups$grid_2km))),
  paste("Primary EC1:5 cutoff (dS/m):", BANGLADESH_EC15_CUTOFF),
  paste("Nested CV ROC AUC:", round(auc$ROC_AUC, 4)),
  paste("Nested CV balanced accuracy:", round(metrics$balanced_accuracy, 4)),
  paste("Reciprocal India ROC AUC:", round(india_auc$ROC_AUC, 4))
), file.path(OUT, "RUN_SUMMARY.txt"))

print(auc)
print(metrics)
