# ==============================================================================
# Bangladesh-specific CoSal diagnostic experiment
# ==============================================================================
# REVIEWER 2 DIAGNOSTIC: This is a deliberately separate secondary analysis.
# It does not modify or replace the frozen India-developed CoSal-SA model.
# Every output is written under bangladesh_model_experiment/outputs.
# ==============================================================================

library(caret)
library(caretEnsemble)
library(data.table)
library(dplyr)
library(glmnet)
library(pROC)
library(randomForest)
library(naivebayes)
library(rpart)
library(nnet)
library(kernlab)
library(gbm)
library(class)
library(sf)

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")

ANALYSIS_SEED <- 2718L
N_OUTER_FOLDS <- 5L
N_INNER_FOLDS <- 5L
BANGLADESH_EC15_CUTOFF <- 1.05
BANGLADESH_EC15_SWEEP <- seq(0.75, 1.25, by = 0.05)
INDIA_EC12_CUTOFF <- 1900
OUT <- "bangladesh_model_experiment/outputs"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

candidate_predictors <- c(
  "Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2",
  "NDVI", "NDWI", "NDSI1", "NDSI2", "SI1", "SI2", "SI3", "SI4", "SI5",
  "SAVI", "VSSI", "NBR", "NBG", "NBNIR", "NBSWIR1", "NBSWIR2",
  "NRSWIR1", "NRSWIR2", "NGSWIR1", "NGSWIR2", "NNIRSWIR1", "NNIRSWIR2"
)
model_methods <- c(
  "rf", "rpart", "nnet", "svmRadial", "gbm",
  "naive_bayes", "knn", "glmnet"
)

standardize_predictor_names <- function(data) {
  aliases <- c(
    BLUE = "Blue", GREEN = "Green", RED = "Red",
    Blue_R = "Blue", Green_R = "Green", Red_R = "Red",
    NIR_R = "NIR", SWIR1_R = "SWIR1", SWIR2_R = "SWIR2"
  )
  for (old_name in names(aliases)) {
    new_name <- aliases[[old_name]]
    if (old_name %in% names(data) && !new_name %in% names(data)) {
      names(data)[names(data) == old_name] <- new_name
    }
  }
  data
}

extract_coordinates <- function(geo_text) {
  # GEE stores geometry as a compact JSON string. Extract longitude/latitude
  # without changing or rewriting the source tables.
  values <- regmatches(
    geo_text,
    # fread preserves doubled quotation marks in this GEE geometry column, so
    # match from the stable word "coordinates" rather than quote punctuation.
    regexec('coordinates[^[]*\\[\\s*([-0-9.]+)\\s*,\\s*([-0-9.]+)', geo_text)
  )
  data.frame(
    longitude = as.numeric(vapply(values, function(x) x[2], character(1))),
    latitude = as.numeric(vapply(values, function(x) x[3], character(1)))
  )
}

add_spatial_groups <- function(data) {
  coordinates <- extract_coordinates(data$.geo)
  points <- st_as_sf(
    cbind(data, coordinates),
    coords = c("longitude", "latitude"), crs = 4326, remove = FALSE
  )
  projected <- st_transform(points, 32645)
  xy <- st_coordinates(projected)
  data$longitude <- coordinates$longitude
  data$latitude <- coordinates$latitude
  data$grid_2km <- paste(floor(xy[, 1] / 2000), floor(xy[, 2] / 2000), sep = "_")
  data
}

make_grouped_folds <- function(groups, outcome, k = 5L, seed = 1L,
                               n_candidates = 10000L) {
  unique_groups <- unique(as.character(groups))
  k <- min(k, length(unique_groups))
  set.seed(seed)
  best <- NULL
  best_score <- Inf
  for (iteration in seq_len(n_candidates)) {
    shuffled <- sample(unique_groups)
    group_fold <- rep(seq_len(k), length.out = length(shuffled))
    names(group_fold) <- shuffled
    row_fold <- unname(group_fold[as.character(groups)])
    valid <- all(vapply(seq_len(k), function(fold) {
      test_y <- outcome[row_fold == fold]
      train_y <- outcome[row_fold != fold]
      length(unique(test_y)) == 2L && length(unique(train_y)) == 2L
    }, logical(1)))
    if (!valid) next
    sizes <- vapply(seq_len(k), function(f) sum(row_fold == f), numeric(1))
    rates <- vapply(seq_len(k), function(f) mean(outcome[row_fold == f] == "X1"), numeric(1))
    score <- sd(sizes) / length(groups) + sd(rates)
    if (score < best_score) {
      best <- row_fold
      best_score <- score
    }
  }
  if (is.null(best)) stop("Could not construct grouped folds containing both classes.")
  index_out <- lapply(seq_len(k), function(f) which(best == f))
  index <- lapply(index_out, function(rows) setdiff(seq_along(groups), rows))
  names(index) <- names(index_out) <- paste0("Fold", seq_len(k))
  list(index = index, indexOut = index_out, row_fold = best)
}

select_lasso <- function(data, folds, seed) {
  set.seed(seed)
  fit <- cv.glmnet(
    x = data.matrix(data[, candidate_predictors, drop = FALSE]),
    y = as.integer(data$EC_class == "X1"),
    family = "binomial", alpha = 1, foldid = folds$row_fold,
    standardize = TRUE, type.measure = "deviance"
  )
  coefficients <- coef(fit, s = "lambda.min")
  selected <- setdiff(
    rownames(coefficients)[as.vector(coefficients != 0)], "(Intercept)"
  )
  if (!length(selected)) stop("LASSO selected no predictors.")
  list(model = fit, predictors = selected)
}

extract_probability <- function(prediction) {
  if (is.atomic(prediction) && is.null(dim(prediction))) return(as.numeric(prediction))
  if (!is.null(colnames(prediction)) && "X1" %in% colnames(prediction)) {
    return(as.numeric(prediction[["X1"]]))
  }
  if (ncol(prediction) == 1L) return(as.numeric(prediction[[1]]))
  stop("Could not identify X1 probability.")
}

extract_stack_oof <- function(stack_model) {
  predictions <- stack_model$ens_model$pred
  best_tune <- stack_model$ens_model$bestTune
  if (!is.null(best_tune) && ncol(best_tune)) {
    for (parameter in names(best_tune)) {
      predictions <- predictions[predictions[[parameter]] == best_tune[[parameter]], , drop = FALSE]
    }
  }
  data.frame(
    observed = predictions$obs,
    probability = predictions$X1,
    rowIndex = predictions$rowIndex
  ) %>% arrange(rowIndex) %>% distinct(rowIndex, .keep_all = TRUE)
}

choose_youden <- function(observed, probability) {
  roc_object <- roc(
    response = as.integer(observed == "X1"), predictor = probability,
    levels = c(0, 1), direction = "<", quiet = TRUE
  )
  result <- coords(
    roc_object, x = "best", best.method = "youden",
    ret = c("threshold", "sensitivity", "specificity"), transpose = FALSE
  )
  as.numeric(result[1, "threshold"])
}

classification_metrics <- function(observed, probability, threshold, dataset) {
  observed <- factor(observed, levels = c("X0", "X1"))
  predicted <- factor(ifelse(probability >= threshold, "X1", "X0"), levels = c("X0", "X1"))
  tab <- table(observed, predicted)
  tn <- unname(tab["X0", "X0"]); fp <- unname(tab["X0", "X1"])
  fn <- unname(tab["X1", "X0"]); tp <- unname(tab["X1", "X1"])
  ratio <- function(a, b) if (b == 0) NA_real_ else a / b
  sensitivity <- ratio(tp, tp + fn)
  specificity <- ratio(tn, tn + fp)
  precision <- ratio(tp, tp + fp)
  data.frame(
    dataset = dataset, n = length(observed),
    # Nested outer predictions legitimately carry one training-only threshold
    # per fold. Store NA in the one-row aggregate; exact fold thresholds are
    # retained in the prediction and threshold audit tables.
    threshold = if (length(threshold) == 1L) threshold else NA_real_,
    TP = tp, TN = tn, FP = fp, FN = fn,
    accuracy = ratio(tp + tn, sum(tab)), sensitivity = sensitivity,
    specificity = specificity, precision = precision,
    balanced_accuracy = mean(c(sensitivity, specificity), na.rm = TRUE),
    F1 = ratio(2 * precision * sensitivity, precision + sensitivity)
  )
}

auc_summary <- function(observed, probability, dataset) {
  roc_object <- roc(
    response = as.integer(observed == "X1"), predictor = probability,
    levels = c(0, 1), direction = "<", quiet = TRUE
  )
  interval <- ci.auc(roc_object, method = "delong")
  data.frame(
    dataset = dataset, n = length(observed),
    positives = sum(observed == "X1"), negatives = sum(observed == "X0"),
    ROC_AUC = as.numeric(auc(roc_object)),
    CI95_lower = as.numeric(interval[1]), CI95_upper = as.numeric(interval[3])
  )
}

fit_grouped_stack <- function(training_data, seed, tag) {
  inner <- make_grouped_folds(
    training_data$grid_2km, training_data$EC_class,
    k = N_INNER_FOLDS, seed = seed
  )
  lasso <- select_lasso(training_data, inner, seed)
  selected <- lasso$predictors
  model_data <- training_data %>% select(EC_class, all_of(selected))
  control <- trainControl(
    method = "cv", number = length(inner$index), index = inner$index,
    indexOut = inner$indexOut, savePredictions = "final", classProbs = TRUE,
    summaryFunction = twoClassSummary, allowParallel = TRUE
  )
  set.seed(seed)
  base_models <- caretList(
    EC_class ~ ., data = model_data, trControl = control,
    methodList = model_methods, metric = "ROC", preProcess = c("center", "scale")
  )
  set.seed(seed)
  stack <- caretStack(
    base_models, method = "rf", metric = "ROC", trControl = control
  )
  oof <- extract_stack_oof(stack)
  if (nrow(oof) != nrow(training_data)) stop("Incomplete stack OOF predictions in ", tag)
  threshold <- choose_youden(oof$observed, oof$probability)
  list(
    stack = stack, lasso = lasso$model, predictors = selected,
    threshold = threshold, inner = inner, oof = oof
  )
}

predict_stack <- function(fit, new_data) {
  extract_probability(predict(
    fit$stack,
    newdata = new_data %>% select(all_of(fit$predictors))
  ))
}

# ------------------------------------------------------------------------------
# Inputs and independent 2 km Bangladesh spatial groups
# ------------------------------------------------------------------------------

bangladesh <- bind_rows(
  fread("data/clean_extraction/model_inputs_v5/bangladesh_2024_model_input.csv",
        data.table = FALSE) %>% mutate(campaign = "2024"),
  fread("data/clean_extraction/model_inputs_v5/bangladesh_2025_model_input.csv",
        data.table = FALSE) %>% mutate(campaign = "2025")
) %>% standardize_predictor_names() %>% add_spatial_groups() %>%
  mutate(
    validation_id = paste(campaign, sample_id, sep = "_"),
    EC15 = as.numeric(EC1_5_dS_m),
    EC_class = factor(ifelse(EC15 >= BANGLADESH_EC15_CUTOFF, "X1", "X0"),
                      levels = c("X0", "X1"))
  )

india <- fread(
  "data/clean_extraction/model_inputs_v5/india_2024_model_input.csv",
  data.table = FALSE
) %>% standardize_predictor_names() %>%
  mutate(
    EC12 = as.numeric(EC),
    EC_class = factor(ifelse(EC12 >= INDIA_EC12_CUTOFF, "X1", "X0"),
                      levels = c("X0", "X1"))
  )

if (nrow(bangladesh) != 245L) stop("Expected exactly 245 Bangladesh observations.")
if (nrow(india) != 108L) stop("Expected exactly 108 India observations.")
if (anyDuplicated(bangladesh$validation_id)) stop("Duplicate Bangladesh IDs found.")
if (any(!complete.cases(bangladesh[, candidate_predictors]))) stop("Missing Bangladesh predictors.")
if (any(!complete.cases(india[, candidate_predictors]))) stop("Missing India predictors.")

write.csv(
  bangladesh %>% select(validation_id, campaign, sample_id, EC15, EC_class,
                        longitude, latitude, grid_2km),
  file.path(OUT, "bangladesh_2km_group_audit.csv"), row.names = FALSE
)
write.csv(
  data.frame(model_order = seq_along(model_methods), caret_method = model_methods),
  file.path(OUT, "active_base_model_methods.csv"), row.names = FALSE
)

# ------------------------------------------------------------------------------
# Honest Bangladesh grouped nested cross-validation
# ------------------------------------------------------------------------------

outer <- make_grouped_folds(
  bangladesh$grid_2km, bangladesh$EC_class,
  k = N_OUTER_FOLDS, seed = ANALYSIS_SEED
)
bangladesh$outer_fold <- outer$row_fold
write.csv(
  bangladesh %>% select(validation_id, campaign, EC15, EC_class, grid_2km, outer_fold),
  file.path(OUT, "bangladesh_outer_fold_audit.csv"), row.names = FALSE
)

outer_predictions <- vector("list", N_OUTER_FOLDS)
outer_predictors <- vector("list", N_OUTER_FOLDS)
outer_thresholds <- vector("list", N_OUTER_FOLDS)

for (fold in seq_len(N_OUTER_FOLDS)) {
  message("Bangladesh outer fold ", fold, " of ", N_OUTER_FOLDS)
  training <- bangladesh[bangladesh$outer_fold != fold, , drop = FALSE]
  testing <- bangladesh[bangladesh$outer_fold == fold, , drop = FALSE]
  fit <- fit_grouped_stack(training, ANALYSIS_SEED + fold, paste0("outer fold ", fold))
  probability <- predict_stack(fit, testing)
  outer_predictions[[fold]] <- testing %>% transmute(
    validation_id, campaign, sample_id, grid_2km, outer_fold,
    EC15, observed = EC_class, probability,
    training_only_probability_threshold = fit$threshold,
    predicted = factor(ifelse(probability >= fit$threshold, "X1", "X0"),
                       levels = c("X0", "X1"))
  )
  outer_predictors[[fold]] <- data.frame(
    outer_fold = fold, predictor = fit$predictors
  )
  outer_thresholds[[fold]] <- data.frame(
    outer_fold = fold, n_training = nrow(training), n_testing = nrow(testing),
    probability_threshold = fit$threshold
  )
  saveRDS(fit$stack, file.path(OUT, paste0("outer_fold_", fold, "_stack.rds")))
  saveRDS(fit$lasso, file.path(OUT, paste0("outer_fold_", fold, "_lasso.rds")))
}

outer_predictions <- bind_rows(outer_predictions) %>% arrange(validation_id)
outer_predictors <- bind_rows(outer_predictors)
outer_thresholds <- bind_rows(outer_thresholds)
write.csv(outer_predictions, file.path(OUT, "bangladesh_nested_oof_predictions.csv"), row.names = FALSE)
write.csv(outer_predictors, file.path(OUT, "bangladesh_outer_fold_selected_predictors.csv"), row.names = FALSE)
write.csv(outer_thresholds, file.path(OUT, "bangladesh_outer_fold_thresholds.csv"), row.names = FALSE)

nested_metrics <- classification_metrics(
  outer_predictions$observed,
  outer_predictions$probability,
  outer_predictions$training_only_probability_threshold,
  "Bangladesh grouped nested CV"
)
nested_auc <- auc_summary(
  outer_predictions$observed, outer_predictions$probability,
  "Bangladesh grouped nested CV"
)
write.csv(nested_metrics, file.path(OUT, "bangladesh_nested_cv_metrics.csv"), row.names = FALSE)
write.csv(nested_auc, file.path(OUT, "bangladesh_nested_cv_auc.csv"), row.names = FALSE)

# Fixed probabilities are relabelled across the prespecified EC1:5 range. This
# diagnoses conversion sensitivity; it never refits or selects the model.
sweep <- bind_rows(lapply(BANGLADESH_EC15_SWEEP, function(cutoff) {
  observed <- factor(ifelse(outer_predictions$EC15 >= cutoff, "X1", "X0"),
                     levels = c("X0", "X1"))
  bind_cols(
    data.frame(EC1_5_cutoff_dS_m = cutoff, preferred = cutoff == BANGLADESH_EC15_CUTOFF),
    auc_summary(observed, outer_predictions$probability, "Bangladesh grouped nested CV") %>%
      select(-dataset, -n, -positives, -negatives),
    classification_metrics(
      observed, outer_predictions$probability,
      outer_predictions$training_only_probability_threshold, "Bangladesh grouped nested CV"
    ) %>% select(-dataset, -n, -threshold)
  ) %>% mutate(
    positives = sum(observed == "X1"), negatives = sum(observed == "X0"),
    majority_baseline_accuracy = max(positives, negatives) / (positives + negatives),
    all_positive_baseline_F1 = 2 * positives / (2 * positives + negatives)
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

# ------------------------------------------------------------------------------
# Campaign transfer: all fitting decisions use the source campaign only
# ------------------------------------------------------------------------------

campaign_predictions <- list()
campaign_metrics <- list()
campaign_auc <- list()
directions <- list(c("2024", "2025"), c("2025", "2024"))
for (i in seq_along(directions)) {
  source <- directions[[i]][1]
  target <- directions[[i]][2]
  message("Campaign transfer ", source, " -> ", target)
  training <- bangladesh[bangladesh$campaign == source, , drop = FALSE]
  testing <- bangladesh[bangladesh$campaign == target, , drop = FALSE]
  fit <- fit_grouped_stack(training, ANALYSIS_SEED + 100L + i, paste0(source, " to ", target))
  probability <- predict_stack(fit, testing)
  label <- paste0("Bangladesh ", source, " to ", target)
  campaign_predictions[[i]] <- testing %>% transmute(
    validation_id, source_campaign = source, target_campaign = target,
    EC15, observed = EC_class, probability,
    training_only_probability_threshold = fit$threshold,
    predicted = factor(ifelse(probability >= fit$threshold, "X1", "X0"),
                       levels = c("X0", "X1"))
  )
  campaign_metrics[[i]] <- classification_metrics(
    testing$EC_class, probability, fit$threshold, label
  )
  campaign_auc[[i]] <- auc_summary(testing$EC_class, probability, label)
  write.csv(data.frame(predictor = fit$predictors),
            file.path(OUT, paste0("campaign_", source, "_selected_predictors.csv")),
            row.names = FALSE)
  saveRDS(fit$stack, file.path(OUT, paste0("campaign_", source, "_stack.rds")))
}
write.csv(bind_rows(campaign_predictions), file.path(OUT, "campaign_transfer_predictions.csv"), row.names = FALSE)
write.csv(bind_rows(campaign_metrics), file.path(OUT, "campaign_transfer_metrics.csv"), row.names = FALSE)
write.csv(bind_rows(campaign_auc), file.path(OUT, "campaign_transfer_auc.csv"), row.names = FALSE)

# ------------------------------------------------------------------------------
# Final Bangladesh fit and reciprocal frozen transfer to all 108 India points
# ------------------------------------------------------------------------------

message("Final Bangladesh model and reciprocal transfer to India")
final_fit <- fit_grouped_stack(bangladesh, ANALYSIS_SEED + 999L, "final Bangladesh fit")
saveRDS(final_fit$stack, file.path(OUT, "bangladesh_final_grouped_stack.rds"))
saveRDS(final_fit$lasso, file.path(OUT, "bangladesh_final_lasso.rds"))
write.csv(data.frame(predictor = final_fit$predictors),
          file.path(OUT, "bangladesh_final_selected_predictors.csv"), row.names = FALSE)
write.csv(data.frame(
  probability_threshold = final_fit$threshold,
  source = "Bangladesh grouped out-of-fold predictions only",
  india_labels_used = 0L
), file.path(OUT, "bangladesh_final_probability_threshold.csv"), row.names = FALSE)

india_probability <- predict_stack(final_fit, india)
india_predictions <- india %>% transmute(
  Name, Grid_Cell_ID, EC12, observed = EC_class,
  probability = india_probability,
  bangladesh_probability_threshold = final_fit$threshold,
  predicted = factor(ifelse(india_probability >= final_fit$threshold, "X1", "X0"),
                     levels = c("X0", "X1"))
)
india_metrics <- classification_metrics(
  india$EC_class, india_probability, final_fit$threshold,
  "Frozen Bangladesh model to India"
)
india_auc <- auc_summary(
  india$EC_class, india_probability, "Frozen Bangladesh model to India"
)
write.csv(india_predictions, file.path(OUT, "reciprocal_bangladesh_to_india_predictions.csv"), row.names = FALSE)
write.csv(india_metrics, file.path(OUT, "reciprocal_bangladesh_to_india_metrics.csv"), row.names = FALSE)
write.csv(india_auc, file.path(OUT, "reciprocal_bangladesh_to_india_auc.csv"), row.names = FALSE)

capture.output(sessionInfo(), file = file.path(OUT, "sessionInfo.txt"))
writeLines(
  c(
    "Bangladesh-specific CoSal diagnostic experiment",
    paste("Completed:", Sys.time()),
    paste("Bangladesh observations:", nrow(bangladesh)),
    paste("Bangladesh 2 km groups:", n_distinct(bangladesh$grid_2km)),
    paste("Primary EC1:5 cutoff (dS/m):", BANGLADESH_EC15_CUTOFF),
    paste("Nested CV ROC AUC:", round(nested_auc$ROC_AUC, 4)),
    paste("Nested CV balanced accuracy:", round(nested_metrics$balanced_accuracy, 4)),
    paste("Reciprocal India ROC AUC:", round(india_auc$ROC_AUC, 4))
  ),
  file.path(OUT, "RUN_SUMMARY.txt")
)

print(nested_auc)
print(nested_metrics)
print(bind_rows(campaign_auc))
print(bind_rows(campaign_metrics))
print(india_auc)
print(india_metrics)
