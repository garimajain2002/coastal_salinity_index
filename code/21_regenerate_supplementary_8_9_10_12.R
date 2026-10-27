# Regenerate Supplementaries 8, 9, 10 and 12 using the corrected extraction.
# REVIEWER 2, comments 2-4: evaluation cells are never used for LASSO,
# hyperparameter tuning, stacking, or probability-cutoff selection.

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")
.libPaths(c("C:/Users/garim/AppData/Local/R/win-library/4.6", .libPaths()))
source("code/16_CoSal_v5_Grouped_Frozen_Bangladesh_Sweep.R")

OUT <- "outputs/revision2_supplement"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
for (x in c("Supp_08", "Supp_09", "Supp_10", "Supp_12"))
  dir.create(file.path(OUT, x), showWarnings = FALSE)

metric_row <- function(observed, probability, cutoff, label) {
  pred <- factor(ifelse(probability >= cutoff, "X1", "X0"), levels = c("X0", "X1"))
  cm <- confusionMatrix(pred, observed, positive = "X1")
  data.frame(
    model = label, n = length(observed), cutoff = cutoff,
    accuracy = unname(cm$overall["Accuracy"]),
    kappa = unname(cm$overall["Kappa"]),
    sensitivity = unname(cm$byClass["Sensitivity"]),
    specificity = unname(cm$byClass["Specificity"]),
    precision = unname(cm$byClass["Pos Pred Value"]),
    balanced_accuracy = unname(cm$byClass["Balanced Accuracy"]),
    F1 = unname(cm$byClass["F1"])
  )
}

threshold_curve <- function(observed, probability) {
  do.call(rbind, lapply(seq(0.01, 0.99, 0.01), function(z) {
    ans <- metric_row(observed, probability, z, "training OOF")
    ans$youden_J <- ans$sensitivity + ans$specificity - 1
    ans
  }))
}

save_lasso <- function(object, tag) {
  cv <- object$model
  co <- as.matrix(coef(cv, s = "lambda.min"))
  tab <- data.frame(predictor = rownames(co), coefficient = as.numeric(co[, 1]))
  write.csv(tab, file.path(OUT, "Supp_10", paste0("lasso_coefficients_", tag, ".csv")),
            row.names = FALSE)
  png(file.path(OUT, "Supp_10", paste0("lasso_cv_error_", tag, ".png")),
      width = 1800, height = 1450, res = 220)
  # REVISION—Reviewer 2, comments 2-3: reserve a separate outer margin for the
  # title because cv.glmnet uses the upper margin for its coefficient-count axis.
  par(mar = c(5, 5, 4, 2) + 0.1, oma = c(0, 0, 3, 0))
  plot(cv)
  mtext(bquote("Training-only grouped LASSO: " * .(as.numeric(tag)) *
                 ~mu*S~cm^-1), side = 3, outer = TRUE, line = 1,
        font = 2, cex = 1.25)
  dev.off()
  data.frame(threshold = tag, lambda_min = cv$lambda.min,
             lambda_1se = cv$lambda.1se,
             selected = paste(tab$predictor[tab$predictor != "(Intercept)" &
                                              tab$coefficient != 0], collapse = "; "))
}

save_model_objects <- function(models, stack, tag) {
  rs <- resamples(models)
  write.csv(rs$values,
            file.path(OUT, "Supp_09", paste0("base_model_fold_metrics_", tag, ".csv")),
            row.names = FALSE)
  tune <- dplyr::bind_rows(lapply(names(models), function(nm) {
    cbind(model = nm, models[[nm]]$bestTune, row.names = NULL)
  }))
  write.csv(tune,
            file.path(OUT, "Supp_09", paste0("base_model_selected_hyperparameters_", tag, ".csv")),
            row.names = FALSE)
  importance <- dplyr::bind_rows(lapply(names(models), function(nm) {
    vi <- try(varImp(models[[nm]], scale = TRUE)$importance, silent = TRUE)
    if (inherits(vi, "try-error")) return(NULL)
    vi$predictor <- rownames(vi); vi$model <- nm; rownames(vi) <- NULL; vi
  }))
  write.csv(importance,
            file.path(OUT, "Supp_09", paste0("base_model_variable_importance_", tag, ".csv")),
            row.names = FALSE)
  png(file.path(OUT, "Supp_12", paste0("base_model_resampled_ROC_", tag, ".png")),
      width = 1900, height = 1250, res = 220)
  # REVISION—Reviewer 2, model-validation reporting: lattice plots must be
  # printed explicitly when written to a PNG device; otherwise the saved
  # Supplementary 12 figure is blank.
  print(bwplot(rs, metric = "ROC", main = paste("Grouped-fold ROC:", tag)))
  dev.off()
  saveRDS(stack, file.path(OUT, "Supp_12", paste0("stack_", tag, ".rds")))
}

# Primary 1,900 analysis objects were created by the locked source script.
curve_1900 <- threshold_curve(training_oof$observed, training_oof$probability)
write.csv(curve_1900, file.path(OUT, "Supp_10", "training_oof_threshold_curve_1900.csv"),
          row.names = FALSE)
lasso_summary_1900 <- save_lasso(lasso_selection, "1900")
save_model_objects(base_models, MultiStratEnsemble, "1900")

# REVIEWER 2: 2,000 is a sensitivity analysis. Use the identical outer cells,
# but redo every training-only selection and tuning operation for the new labels.
india_data_2000 <- india_data
india_data_2000$EC_class <- factor(ifelse(india_data_2000$EC12 >= 2000, "X1", "X0"),
                                    levels = c("X0", "X1"))
india_train_2000 <- india_data_2000[india_data_2000$Name %in% india_train$Name, ]
india_eval_2000 <- india_data_2000[india_data_2000$Name %in% india_evaluation$Name, ]
india_train_2000 <- india_train_2000[match(india_train$Name, india_train_2000$Name), ]
india_eval_2000 <- india_eval_2000[match(india_evaluation$Name, india_eval_2000$Name), ]

folds_2000 <- make_grouped_folds(india_train_2000$Grid_Cell_ID,
                                 india_train_2000$EC_class, N_INNER_FOLDS,
                                 ANALYSIS_SEED)
lasso_2000 <- select_lasso_predictors(
  india_train_2000, candidate_predictors, "EC_class", folds_2000$row_fold,
  ANALYSIS_SEED
)
selected_2000 <- lasso_2000$predictors
train_2000 <- india_train_2000[, c("EC_class", selected_2000)]
eval_2000 <- india_eval_2000[, c("EC_class", selected_2000)]
control_2000 <- trainControl(
  method = "cv", number = length(folds_2000$index), index = folds_2000$index,
  indexOut = folds_2000$indexOut, savePredictions = "final", classProbs = TRUE,
  summaryFunction = twoClassSummary, allowParallel = TRUE
)
set.seed(ANALYSIS_SEED)
models_2000 <- caretList(EC_class ~ ., data = train_2000,
                         trControl = control_2000, methodList = model_methods,
                         metric = "ROC", preProcess = c("center", "scale"))
set.seed(ANALYSIS_SEED)
stack_2000 <- caretStack(models_2000, method = "rf", metric = "ROC",
                         trControl = control_2000)
oof_2000 <- extract_stack_oof(stack_2000)
cutoff_2000 <- choose_youden_threshold(oof_2000$observed, oof_2000$probability)
curve_2000 <- threshold_curve(oof_2000$observed, oof_2000$probability)
write.csv(curve_2000, file.path(OUT, "Supp_10", "training_oof_threshold_curve_2000.csv"),
          row.names = FALSE)
lasso_summary_2000 <- save_lasso(lasso_2000, "2000")
save_model_objects(models_2000, stack_2000, "2000")

eval_prob_2000 <- extract_x1_probability(predict(stack_2000, newdata = eval_2000))
eval_metrics_2000 <- metric_row(india_eval_2000$EC_class, eval_prob_2000,
                                cutoff_2000, "India spatial evaluation: 2000")
write.csv(eval_metrics_2000,
          file.path(OUT, "Supp_12", "india_evaluation_metrics_2000.csv"), row.names = FALSE)
write.csv(rbind(lasso_summary_1900, lasso_summary_2000),
          file.path(OUT, "Supp_10", "lasso_threshold_comparison.csv"), row.names = FALSE)
write.csv(data.frame(EC12_cutoff = c(1900, 2000),
                     probability_cutoff = c(fixed_threshold, cutoff_2000),
                     source = "training-only grouped out-of-fold predictions"),
          file.path(OUT, "Supp_10", "selected_probability_cutoffs.csv"), row.names = FALSE)

png(file.path(OUT, "Supp_10", "training_oof_threshold_curves.png"),
    width = 2200, height = 1200, res = 220)
par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
for (item in list(list(curve_1900, fixed_threshold, 1900),
                  list(curve_2000, cutoff_2000, 2000))) {
  z <- item[[1]]; plot(z$cutoff, z$youden_J, type = "l", lwd = 2,
       ylim = c(0, 1), xlab = "Probability cutoff", ylab = "Metric value",
       main = bquote(EC[1:2] == .(item[[3]])~mu*S~cm^-1))
  lines(z$cutoff, z$balanced_accuracy, col = "#2C7FB8", lwd = 2)
  abline(v = item[[2]], lty = 2); grid(col = "grey90")
  legend("bottomleft", c("Youden J", "Balanced accuracy", "Selected cutoff"),
         col = c("black", "#2C7FB8", "black"), lty = c(1, 1, 2), bty = "n")
}
dev.off()

# Supplementary 9: 100 group-preserving outer splits. Hyperparameters are fixed
# at the values chosen within the original grouped development partition. This
# evaluates split sensitivity without allowing any repeated test set to tune.
run_repeated_grouped <- function(data, outcome, selected, fitted_models,
                                 ec_cutoff, repeats = 100L) {
  ans <- list(); used <- character()
  for (i in seq_len(repeats)) {
    split <- make_grouped_holdout(data, "Grid_Cell_ID", outcome,
                                  train_fraction = 0.80,
                                  seed = ANALYSIS_SEED + 1000L + i,
                                  n_candidates = 1000L)
    tr <- data[split$is_train, c(outcome, selected)]
    te <- data[!split$is_train, c(outcome, selected)]
    names(tr)[1] <- names(te)[1] <- "EC_class"
    for (nm in names(fitted_models)) {
      set.seed(ANALYSIS_SEED + 10000L + i)
      fit <- try(train(EC_class ~ ., data = tr, method = nm,
                       trControl = trainControl(method = "none", classProbs = TRUE),
                       tuneGrid = fitted_models[[nm]]$bestTune,
                       preProcess = c("center", "scale")), silent = TRUE)
      if (inherits(fit, "try-error")) next
      p_tr <- predict(fit, tr, type = "prob")$X1
      p_te <- predict(fit, te, type = "prob")$X1
      cut <- choose_youden_threshold(tr$EC_class, p_tr)
      a <- metric_row(tr$EC_class, p_tr, cut, nm); a$partition <- "training"
      b <- metric_row(te$EC_class, p_te, cut, nm); b$partition <- "testing"
      z <- rbind(a, b); z$iteration <- i; z$EC12_cutoff <- ec_cutoff
      ans[[length(ans) + 1L]] <- z
    }
  }
  do.call(rbind, ans)
}

repeat_1900 <- run_repeated_grouped(india_data, "EC_class", selected_predictors,
                                    base_models, 1900)
repeat_2000 <- run_repeated_grouped(india_data_2000, "EC_class", selected_2000,
                                    models_2000, 2000)
repeat_results <- rbind(repeat_1900, repeat_2000)
dir.create(file.path(OUT, "Supp_09"), recursive = TRUE, showWarnings = FALSE)
write.csv(repeat_results,
          file.path(OUT, "Supp_09", "one_hundred_grouped_split_results.csv"),
          row.names = FALSE)
summary_100 <- aggregate(cbind(accuracy, kappa, sensitivity, specificity,
                               precision, balanced_accuracy, F1) ~
                           EC12_cutoff + model + partition,
                         repeat_results,
                         function(x) c(mean = mean(x, na.rm = TRUE),
                                       sd = sd(x, na.rm = TRUE),
                                       q025 = quantile(x, .025, na.rm = TRUE),
                                       q975 = quantile(x, .975, na.rm = TRUE)))
write.csv(summary_100,
          file.path(OUT, "Supp_09", "one_hundred_grouped_split_summary.csv"),
          row.names = FALSE)

# REVISION—Reviewer 2, comments 2-3: use plotmath for the micro-unit so that it
# renders consistently across Windows graphics devices and use reader-facing
# model names in the final supplementary figure.
png(file.path(OUT, "Supp_09", "Figure_S9_1_grouped_split_accuracy.png"),
    width = 2300, height = 1400, res = 220)
par(mfrow = c(1, 2), mar = c(8, 4, 3, 1))
model_order <- c("gbm", "glmnet", "knn", "naive_bayes", "nnet", "rf",
                 "rpart", "svmRadial")
model_labels <- c("GBM", "Elastic net", "k-NN", "Naive Bayes",
                  "Neural net", "Random forest", "CART", "Radial SVM")
for (cut in c(1900, 2000)) {
  z <- repeat_results[repeat_results$EC12_cutoff == cut &
                        repeat_results$partition == "testing", ]
  z$model <- factor(z$model, levels = model_order, labels = model_labels)
  boxplot(accuracy ~ model, data = z, las = 2, ylim = c(0.4, 1.01),
          ylab = "Held-out accuracy", xlab = "",
          main = bquote("100 grouped splits: " * .(cut) * ~mu*S~cm^-1),
          col = "#BDD7E7")
  grid(nx = NA, ny = NULL, col = "grey90")
}
dev.off()

writeLines(capture.output(sessionInfo()), file.path(OUT, "sessionInfo.txt"))
print(rbind(lasso_summary_1900, lasso_summary_2000))
print(data.frame(EC12_cutoff = c(1900, 2000),
                 probability_cutoff = c(fixed_threshold, cutoff_2000)))
print(eval_metrics_2000)
