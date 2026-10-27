# ==============================================================================
# CoSal-SA v5 grouped development and frozen Bangladesh sweep
# ==============================================================================
# REVISION (Reviewer 2, comments 1-4; v5 extraction):
#   1. The India evaluation split is made by Grid_Cell_ID, not by point.
#   2. LASSO feature selection is performed after the grouped split and uses
#      India training observations only.
#   3. Model tuning and stacking use grouped folds made from training cells.
#   4. The probability threshold is selected from training-only out-of-fold
#      predictions. India evaluation and Bangladesh labels never select or
#      modify the threshold.
#   5. The fitted object used for prediction is MultiStratEnsemble (the RF
#      stack actually created below), not the previously commented-out
#      MultiStratEnsemble_glm object.
#   6. Sample attrition and fixed-threshold confusion counts are written to
#      auditable CSV files.
#   7. The primary ensemble uses eight base learners. xgbTree was removed
#      because caret cannot handle the model object returned by the older version 
#      xgboost 3.x (XGBAltrepPointerClass failure), making every resampled ROC value NA.
#
#   8. The projection-corrected v5 inputs contain 108 India observations and
#      245 Bangladesh observations from the 2024 and 2025 campaigns.
#
# Earlier scripts and outputs are retained. This script writes only to the
# separate outputs/v5_grouped_frozen folder.
# ==============================================================================


# install.packages("caret")
# install.packages("caretEnsemble")
# install.packages("data.table")
# install.packages("dplyr")
# install.packages("glmnet")
# install.packages("pROC")
# install.packages("randomForest")
# install.packages("kernlab")
# install.packages("gbm")
# install.packages("naivebayes")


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

# Set the working directory to the main project folder.
setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")


ANALYSIS_SEED <- 123L
INDIA_TRAIN_FRACTION <- 0.80
N_INNER_FOLDS <- 5L
EC12_OPERATIONAL_CUTOFF <- 1900
# REVIEWER 2, comment 1: v5 stores Bangladesh EC1:5 directly in dS/m. These
# outcome cut-offs were specified from conversion evidence before evaluation.
BANGLADESH_EC15_PREFERRED_CUTOFF <- 1.05
BANGLADESH_EC15_SWEEP_CUTOFFS <- seq(0.75, 1.25, by = 0.05)

set.seed(ANALYSIS_SEED)

dir.create("outputs/v5_grouped_frozen", recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------------------

standardize_predictor_names <- function(data) {
  # Public files contain both historical naming conventions (e.g., Blue and
  # Blue_R). Standardize once so India and Bangladesh use identical features.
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

make_grouped_holdout <- function(data, group_col, outcome_col,
                                 train_fraction = 0.80,
                                 seed = 123L,
                                 n_candidates = 5000L) {
  # Search deterministic candidate group partitions and choose the one closest
  # to the desired row count and class balance. No point from a held-out cell
  # can enter training.
  groups <- unique(data[[group_col]])
  n_train_groups <- max(2L, min(length(groups) - 1L,
                               round(length(groups) * train_fraction)))
  overall_rate <- mean(data[[outcome_col]] == "X1")
  target_rows <- nrow(data) * train_fraction

  set.seed(seed)
  best <- NULL
  best_score <- Inf

  for (iteration in seq_len(n_candidates)) {
    train_groups <- sample(groups, n_train_groups, replace = FALSE)
    is_train <- data[[group_col]] %in% train_groups
    train_outcome <- data[[outcome_col]][is_train]
    test_outcome <- data[[outcome_col]][!is_train]

    # Both classes are required in both partitions for threshold evaluation.
    if (length(unique(train_outcome)) < 2L || length(unique(test_outcome)) < 2L) {
      next
    }

    score <- abs(sum(is_train) - target_rows) / nrow(data) +
      abs(mean(train_outcome == "X1") - overall_rate) +
      abs(mean(test_outcome == "X1") - overall_rate)

    if (score < best_score) {
      best <- list(train_groups = train_groups, is_train = is_train)
      best_score <- score
    }
  }

  if (is.null(best)) {
    stop("Unable to create a grouped holdout containing both classes. Review the group/class distribution.")
  }
  best
}

make_grouped_folds <- function(groups, outcome, k = 5L, seed = 123L,
                               n_candidates = 5000L) {
  # caret expects training-row indices. All rows from a grid cell receive the
  # same fold assignment. Candidate assignments are screened so every held-out
  # fold contains both EC classes; otherwise ROC-based tuning is undefined.
  unique_groups <- unique(groups)
  k <- min(k, length(unique_groups))
  set.seed(seed)

  best_row_fold <- NULL
  best_score <- Inf

  for (iteration in seq_len(n_candidates)) {
    shuffled <- sample(unique_groups)
    group_fold <- rep(seq_len(k), length.out = length(shuffled))
    names(group_fold) <- shuffled
    row_fold <- unname(group_fold[as.character(groups)])

    valid <- all(vapply(seq_len(k), function(fold) {
      length(unique(outcome[row_fold == fold])) == 2L
    }, logical(1)))
    if (!valid) next

    fold_sizes <- vapply(seq_len(k), function(fold) sum(row_fold == fold), numeric(1))
    fold_rates <- vapply(seq_len(k), function(fold) {
      mean(outcome[row_fold == fold] == "X1")
    }, numeric(1))
    score <- stats::sd(fold_sizes) / length(groups) + stats::sd(fold_rates)

    if (score < best_score) {
      best_row_fold <- row_fold
      best_score <- score
    }
  }

  if (is.null(best_row_fold)) {
    stop("Unable to create grouped inner folds containing both EC classes.")
  }

  row_fold <- best_row_fold

  index_out <- lapply(seq_len(k), function(fold) which(row_fold == fold))
  index <- lapply(index_out, function(out_rows) setdiff(seq_along(groups), out_rows))
  names(index) <- names(index_out) <- paste0("Fold", seq_len(k))
  list(index = index, indexOut = index_out, row_fold = row_fold)
}

select_lasso_predictors <- function(training_data, predictor_names,
                                    outcome_col, grouped_fold_id,
                                    seed = 123L) {
  # REVISION: LASSO sees only India training labels. foldid keeps observations
  # from the same Grid_Cell_ID together while lambda is selected.
  x <- data.matrix(training_data[, predictor_names, drop = FALSE])
  y <- as.integer(training_data[[outcome_col]] == "X1")

  set.seed(seed)
  cv_fit <- cv.glmnet(
    x = x,
    y = y,
    family = "binomial",
    alpha = 1,
    foldid = grouped_fold_id,
    standardize = TRUE,
    type.measure = "deviance"
  )

  coefficient_matrix <- coef(cv_fit, s = "lambda.min")
  selected <- rownames(coefficient_matrix)[as.vector(coefficient_matrix != 0)]
  selected <- setdiff(selected, "(Intercept)")

  if (length(selected) == 0L) {
    stop("LASSO selected no predictors at lambda.min.")
  }

  list(model = cv_fit, predictors = selected)
}

extract_stack_oof <- function(stack_model) {
  # caret stores meta-model out-of-fold predictions in ens_model$pred. Filter
  # to the final tuning parameters so each training row contributes once.
  predictions <- stack_model$ens_model$pred
  if (is.null(predictions) || nrow(predictions) == 0L) {
    stop("Stack meta-model did not retain out-of-fold predictions.")
  }

  best_tune <- stack_model$ens_model$bestTune
  if (!is.null(best_tune) && ncol(best_tune) > 0L) {
    for (parameter in names(best_tune)) {
      predictions <- predictions[predictions[[parameter]] == best_tune[[parameter]], , drop = FALSE]
    }
  }

  probability_column <- if ("X1" %in% names(predictions)) "X1" else {
    stop("Expected X1 probability column was not found in stack OOF predictions.")
  }

  data.frame(
    observed = predictions$obs,
    probability = predictions[[probability_column]],
    rowIndex = predictions$rowIndex
  ) %>%
    arrange(rowIndex) %>%
    distinct(rowIndex, .keep_all = TRUE)
}

extract_x1_probability <- function(prediction) {
  # caretEnsemble versions differ in whether predict(..., type = "prob")
  # returns a vector, matrix, or data frame. Standardise that output here so
  # both validation datasets are scored with the same fitted stack.
  if (is.atomic(prediction) && is.null(dim(prediction))) {
    return(as.numeric(prediction))
  }
  if ("X1" %in% colnames(prediction)) {
    return(as.numeric(prediction[["X1"]]))
  }
  if (ncol(prediction) == 1L) {
    # caretEnsemble 4.x returns a one-column data.table. Using [[1]] extracts
    # its numeric vector; [, 1] would retain a one-column list/data.table.
    return(as.numeric(prediction[[1]]))
  }
  stop("Could not identify the X1 probability in the stack prediction output.")
}

choose_youden_threshold <- function(observed, probability) {
  # REVISION: threshold selection is training-only. Evaluation labels are not
  # supplied to this function anywhere in the primary workflow.
  roc_object <- pROC::roc(
    response = as.integer(observed == "X1"),
    predictor = probability,
    levels = c(0, 1),
    direction = "<",
    quiet = TRUE
  )
  result <- pROC::coords(
    roc_object,
    x = "best",
    best.method = "youden",
    ret = c("threshold", "sensitivity", "specificity"),
    transpose = FALSE
  )
  as.numeric(result[1, "threshold"])
}

fixed_threshold_metrics <- function(observed, probability, threshold, dataset_name) {
  predicted <- factor(
    ifelse(probability >= threshold, "X1", "X0"),
    levels = c("X0", "X1")
  )
  observed <- factor(observed, levels = c("X0", "X1"))
  tab <- table(observed = observed, predicted = predicted)

  tn <- unname(tab["X0", "X0"])
  fp <- unname(tab["X0", "X1"])
  fn <- unname(tab["X1", "X0"])
  tp <- unname(tab["X1", "X1"])

  safe_ratio <- function(numerator, denominator) {
    if (is.na(denominator) || denominator == 0) NA_real_ else numerator / denominator
  }

  sensitivity <- safe_ratio(tp, tp + fn)
  specificity <- safe_ratio(tn, tn + fp)
  precision <- safe_ratio(tp, tp + fp)
  accuracy <- safe_ratio(tp + tn, sum(tab))

  data.frame(
    dataset = dataset_name,
    n = length(observed),
    threshold = threshold,
    TP = tp, TN = tn, FP = fp, FN = fn,
    accuracy = accuracy,
    sensitivity = sensitivity,
    specificity = specificity,
    precision = precision,
    balanced_accuracy = mean(c(sensitivity, specificity), na.rm = TRUE),
    F1 = safe_ratio(2 * precision * sensitivity, precision + sensitivity)
  )
}

# ------------------------------------------------------------------------------
# 1. Reconcile India sample lineage and retain Grid_Cell_ID
# ------------------------------------------------------------------------------

india_raw <- fread("data/soil_data_raw.csv", encoding = "Latin-1", data.table = FALSE)
# REVIEWER 2, comment 4: use only the projection- and grid-corrected v5 audit
# and predictor table. The audit and extracted membership were reconciled by ID.
india_audit <- fread(
  "gee/CoSal_clean_extraction_v5/india_2024_mask_audit.csv",
  encoding = "Latin-1", data.table = FALSE
)
india_indices <- fread(
  "data/clean_extraction/model_inputs_v5/india_2024_model_input.csv",
  encoding = "Latin-1", data.table = FALSE
) %>% standardize_predictor_names()

required_raw_columns <- c("Name", "EC", "Grid_Cell_ID", "Land_cover")
if (!all(required_raw_columns %in% names(india_raw))) {
  stop("India raw data are missing one or more lineage columns: ",
       paste(setdiff(required_raw_columns, names(india_raw)), collapse = ", "))
}

india_lineage <- india_audit %>%
  transmute(
    Name,
    EC_lab = as.numeric(EC),
    Grid_Cell_ID,
    Land_cover,
    has_extracted_predictors = Name %in% india_indices$Name,
    exclusion_reason = case_when(
      landcover_class == 2 ~ "Excluded: active/mixed aquaculture class",
      permanent_water == 1 ~ "Excluded: permanent water",
      valid_sr == 0 ~ "Excluded: no valid Landsat SR",
      TRUE ~ "Included in modelling dataset"
    ),
    above_operational_cutoff = EC_lab >= EC12_OPERATIONAL_CUTOFF
  )

write.csv(
  india_lineage,
  "outputs/v5_grouped_frozen/india_sample_lineage.csv",
  row.names = FALSE
)

india_attrition <- india_lineage %>%
  group_by(exclusion_reason) %>%
  summarise(
    n = n(),
    above_cutoff = sum(above_operational_cutoff),
    below_cutoff = sum(!above_operational_cutoff),
    .groups = "drop"
  )

write.csv(
  india_attrition,
  "outputs/v5_grouped_frozen/india_sample_attrition_summary.csv",
  row.names = FALSE
)

india_data <- india_indices %>%
  mutate(
    EC12 = as.numeric(EC),
    EC_class = factor(
      ifelse(EC12 >= EC12_OPERATIONAL_CUTOFF, "X1", "X0"),
      levels = c("X0", "X1")
    )
  )

# REVIEWER 2, comment 4: record one consistent sample-count sequence from field
# collection to the predictor-complete dataset used by the revised analysis.
india_analysis_stage_counts <- data.frame(
  analysis_stage = c("Field samples collected", "Samples with extracted predictors"),
  n = c(nrow(india_raw), nrow(india_data)),
  above_operational_cutoff = c(
    sum(as.numeric(india_raw$EC) >= EC12_OPERATIONAL_CUTOFF),
    sum(india_data$EC_class == "X1")
  ),
  below_operational_cutoff = c(
    sum(as.numeric(india_raw$EC) < EC12_OPERATIONAL_CUTOFF),
    sum(india_data$EC_class == "X0")
  )
)
write.csv(
  india_analysis_stage_counts,
  "outputs/v5_grouped_frozen/india_analysis_stage_counts.csv",
  row.names = FALSE
)

if (nrow(india_data) != 108L || !setequal(india_data$Name,
                                           india_lineage$Name[india_lineage$has_extracted_predictors])) {
  stop("The v5 India input must contain exactly the 108 audit-approved observations.")
}

if (anyNA(india_data$Grid_Cell_ID)) {
  stop("One or more modelling observations could not be matched to Grid_Cell_ID.")
}

candidate_predictors <- c(
  "Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2",
  "NDVI", "NDWI", "NDSI1", "NDSI2", "SI1", "SI2", "SI3", "SI4", "SI5",
  "SAVI", "VSSI", "NBR", "NBG", "NBNIR", "NBSWIR1", "NBSWIR2",
  "NRSWIR1", "NRSWIR2", "NGSWIR1", "NGSWIR2", "NNIRSWIR1", "NNIRSWIR2"
)

missing_predictors <- setdiff(candidate_predictors, names(india_data))
if (length(missing_predictors) > 0L) {
  stop("India modelling data are missing predictors: ", paste(missing_predictors, collapse = ", "))
}

if (any(!complete.cases(india_data[, candidate_predictors]))) {
  stop("Predictor dataset contains missing values after the documented masking exclusions.")
}

# ------------------------------------------------------------------------------
# 2. Grouped India train/evaluation split
# ------------------------------------------------------------------------------

holdout <- make_grouped_holdout(
  data = india_data,
  group_col = "Grid_Cell_ID",
  outcome_col = "EC_class",
  train_fraction = INDIA_TRAIN_FRACTION,
  seed = ANALYSIS_SEED
)

india_train <- india_data[holdout$is_train, , drop = FALSE]
india_evaluation <- india_data[!holdout$is_train, , drop = FALSE]

if (length(intersect(india_train$Grid_Cell_ID, india_evaluation$Grid_Cell_ID)) > 0L) {
  stop("Grouped split failed: at least one Grid_Cell_ID occurs in both partitions.")
}

partition_audit <- bind_rows(
  india_train %>% transmute(Name, Grid_Cell_ID, EC_class, partition = "India training"),
  india_evaluation %>% transmute(Name, Grid_Cell_ID, EC_class, partition = "India spatial evaluation")
)
write.csv(
  partition_audit,
  "outputs/v5_grouped_frozen/india_grouped_partition.csv",
  row.names = FALSE
)

inner_folds <- make_grouped_folds(
  groups = india_train$Grid_Cell_ID,
  outcome = india_train$EC_class,
  k = N_INNER_FOLDS,
  seed = ANALYSIS_SEED
)

# REVIEWER 2, comments 2-3: verify and save the grouped inner-fold assignment.
# Every observation from one 2 x 2 km Grid_Cell_ID must remain in one fold.
inner_fold_audit <- india_train %>%
  transmute(
    Name,
    Grid_Cell_ID,
    EC_class,
    inner_fold = paste0("Fold", inner_folds$row_fold)
  )

if (any(inner_fold_audit %>% count(Grid_Cell_ID) %>% pull(n) < 1L) ||
    any(inner_fold_audit %>% distinct(Grid_Cell_ID, inner_fold) %>%
          count(Grid_Cell_ID) %>% pull(n) != 1L)) {
  stop("Grouped inner-fold audit failed: a Grid_Cell_ID occurs in more than one fold.")
}

# REVIEWER 2, comments 1-2: calculate AUC for each prespecified Bangladesh
# label definition without changing the frozen model or probability threshold.
rank_auc <- function(observed, probability) {
  positive <- observed == "X1"
  n_positive <- sum(positive)
  n_negative <- sum(!positive)
  if (n_positive == 0L || n_negative == 0L) return(NA_real_)
  ranks <- rank(probability, ties.method = "average")
  (sum(ranks[positive]) - n_positive * (n_positive + 1) / 2) /
    (n_positive * n_negative)
}

write.csv(
  inner_fold_audit,
  "outputs/v5_grouped_frozen/india_training_inner_folds.csv",
  row.names = FALSE
)

# ------------------------------------------------------------------------------
# 3. Training-only grouped LASSO selection
# ------------------------------------------------------------------------------

lasso_selection <- select_lasso_predictors(
  training_data = india_train,
  predictor_names = candidate_predictors,
  outcome_col = "EC_class",
  grouped_fold_id = inner_folds$row_fold,
  seed = ANALYSIS_SEED
)

selected_predictors <- lasso_selection$predictors
write.csv(
  data.frame(predictor = selected_predictors),
  "outputs/v5_grouped_frozen/lasso_selected_predictors.csv",
  row.names = FALSE
)
saveRDS(lasso_selection$model, "outputs/v5_grouped_frozen/lasso_training_only.rds")

train_model_data <- india_train %>%
  select(EC_class, all_of(selected_predictors))
evaluation_model_data <- india_evaluation %>%
  select(EC_class, all_of(selected_predictors))

# ------------------------------------------------------------------------------
# 4. Grouped tuning and RF stacking on India training cells only
# ------------------------------------------------------------------------------

base_control <- trainControl(
  method = "cv",
  number = length(inner_folds$index),
  index = inner_folds$index,
  indexOut = inner_folds$indexOut,
  savePredictions = "final",
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  allowParallel = TRUE
)

model_methods <- c(
  "rf", "rpart", "nnet", "svmRadial", "gbm",
  "naive_bayes", "knn", "glmnet"
)

# SOFTWARE-COMPATIBILITY REVISION: xgbTree is deliberately excluded. With
# xgboost 3.2.1.1, caret fails after fitting with an XGBAltrepPointerClass
# error, so all ROC/Sensitivity/Specificity values are missing. This is not a
# data or grouped-fold failure. The exact active model set is saved for audit.
write.csv(
  data.frame(
    model_order = seq_along(model_methods),
    caret_method = model_methods
  ),
  "outputs/v5_grouped_frozen/active_base_model_methods.csv",
  row.names = FALSE
)

set.seed(ANALYSIS_SEED)
base_models <- caretList(
  EC_class ~ .,
  data = train_model_data,
  trControl = base_control,
  methodList = model_methods,
  metric = "ROC",
  preProcess = c("center", "scale")
)

stack_control <- trainControl(
  method = "cv",
  number = length(inner_folds$index),
  index = inner_folds$index,
  indexOut = inner_folds$indexOut,
  savePredictions = "final",
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  allowParallel = TRUE
)

set.seed(ANALYSIS_SEED)
MultiStratEnsemble <- caretStack(
  base_models,
  method = "rf",
  metric = "ROC",
  trControl = stack_control
)

saveRDS(MultiStratEnsemble, "outputs/v5_grouped_frozen/cosal_sa_grouped_rf_stack.rds")

# ------------------------------------------------------------------------------
# 5. Select one fixed threshold from training-only out-of-fold predictions
# ------------------------------------------------------------------------------

training_oof <- extract_stack_oof(MultiStratEnsemble)

# REVIEWER 2, comment 2: threshold selection must use one out-of-fold
# probability for every India training observation and no evaluation labels.
if (nrow(training_oof) != nrow(india_train) ||
    !identical(sort(training_oof$rowIndex), seq_len(nrow(india_train)))) {
  stop("Training-only threshold audit failed: incomplete or duplicate OOF predictions.")
}

training_oof_audit <- training_oof %>%
  mutate(
    Name = india_train$Name[rowIndex],
    Grid_Cell_ID = india_train$Grid_Cell_ID[rowIndex],
    inner_fold = paste0("Fold", inner_folds$row_fold[rowIndex]),
    data_role = "India training: out-of-fold threshold selection only"
  ) %>%
  select(Name, Grid_Cell_ID, inner_fold, observed, probability, rowIndex, data_role)

write.csv(
  training_oof_audit,
  "outputs/v5_grouped_frozen/india_training_oof_threshold_predictions.csv",
  row.names = FALSE
)

fixed_threshold <- choose_youden_threshold(
  observed = training_oof$observed,
  probability = training_oof$probability
)

write.csv(
  data.frame(
    threshold = fixed_threshold,
    source = "India training-only grouped out-of-fold predictions",
    selection_method = "Youden index",
    n_training_oof = nrow(training_oof),
    n_india_evaluation_used = 0L,
    n_bangladesh_used = 0L,
    seed = ANALYSIS_SEED
  ),
  "outputs/v5_grouped_frozen/fixed_probability_threshold.csv",
  row.names = FALSE
)

# REVISION: use the RF stack object that was actually created above.
india_evaluation_probability <- extract_x1_probability(predict(
  MultiStratEnsemble,
  newdata = evaluation_model_data
))

india_metrics <- fixed_threshold_metrics(
  observed = evaluation_model_data$EC_class,
  probability = india_evaluation_probability,
  threshold = fixed_threshold,
  dataset_name = "India spatial evaluation"
)

india_predictions <- india_evaluation %>%
  transmute(
    Name,
    Grid_Cell_ID,
    observed = EC_class,
    probability = india_evaluation_probability,
    predicted = ifelse(probability >= fixed_threshold, "X1", "X0")
  )
write.csv(
  india_predictions,
  "outputs/v5_grouped_frozen/india_spatial_evaluation_predictions.csv",
  row.names = FALSE
)

# REVISION—Reviewer 2, main evaluation table: calculate discrimination from
# the continuous frozen-model probabilities for the untouched India test set.
# This diagnostic does not alter the fitted model or the fixed cutoff.
india_roc <- pROC::roc(
  response = ifelse(evaluation_model_data$EC_class == "X1", 1, 0),
  predictor = india_evaluation_probability,
  levels = c(0, 1), direction = "<", quiet = TRUE
)
india_auc_ci <- pROC::ci.auc(india_roc, method = "delong")
india_auc_diagnostic <- data.frame(
  dataset = "India spatial evaluation",
  n = nrow(evaluation_model_data),
  positives = sum(evaluation_model_data$EC_class == "X1"),
  negatives = sum(evaluation_model_data$EC_class == "X0"),
  ROC_AUC = as.numeric(pROC::auc(india_roc)),
  CI95_lower = as.numeric(india_auc_ci[1]),
  CI95_upper = as.numeric(india_auc_ci[3]),
  use = "Untouched India spatial evaluation; not used for fitting or threshold selection"
)
write.csv(
  india_auc_diagnostic,
  "outputs/v5_grouped_frozen/india_spatial_evaluation_auc.csv",
  row.names = FALSE
)

# ------------------------------------------------------------------------------
# 6. Apply the locked India model and threshold once to Bangladesh
# ------------------------------------------------------------------------------

bangladesh_audit <- bind_rows(
  fread("gee/CoSal_clean_extraction_v5/bangladesh_2024_mask_audit.csv",
        encoding = "Latin-1", data.table = FALSE) %>% mutate(campaign = "2024"),
  fread("gee/CoSal_clean_extraction_v5/bangladesh_2025_mask_audit.csv",
        encoding = "Latin-1", data.table = FALSE) %>% mutate(campaign = "2025")
)

# REVIEWER 2, comments 1 and 4: report all 349 new Bangladesh samples and the
# exact v5 mask reason before combining the 245 eligible external observations.
bangladesh_attrition <- bangladesh_audit %>%
  mutate(
    exclusion_reason = case_when(
      landcover_class == 2 ~ "Excluded: active/mixed aquaculture class",
      permanent_water == 1 ~ "Excluded: permanent water",
      valid_sr == 0 ~ "Excluded: no valid Landsat SR",
      TRUE ~ "Included in frozen-model evaluation"
    ),
    above_preferred_EC15_cutoff = as.numeric(EC1_5_dS_m) >=
      BANGLADESH_EC15_PREFERRED_CUTOFF
  ) %>%
  group_by(exclusion_reason) %>%
  summarise(
    n = n(),
    # REVIEWER 2, comments 1 and 4: calculate both counts directly from EC1:5.
    # This avoids overwriting the logical flag inside dplyr::summarise().
    above_preferred_EC15_cutoff = sum(
      as.numeric(EC1_5_dS_m) >= BANGLADESH_EC15_PREFERRED_CUTOFF
    ),
    below_preferred_EC15_cutoff = sum(
      as.numeric(EC1_5_dS_m) < BANGLADESH_EC15_PREFERRED_CUTOFF
    ),
    .groups = "drop"
  )

write.csv(
  bangladesh_attrition,
  "outputs/v5_grouped_frozen/bangladesh_sample_attrition_summary.csv",
  row.names = FALSE
)

write.csv(
  bangladesh_audit %>%
    transmute(
      campaign,
      sample_id,
      EC1_5_dS_m = as.numeric(EC1_5_dS_m),
      landcover_class,
      permanent_water,
      valid_sr,
      analysis_status = case_when(
        landcover_class == 2 ~ "Excluded: active/mixed aquaculture class",
        permanent_water == 1 ~ "Excluded: permanent water",
        valid_sr == 0 ~ "Excluded: no valid Landsat SR",
        TRUE ~ "Included in frozen-model evaluation"
      )
    ),
  "outputs/v5_grouped_frozen/bangladesh_sample_lineage.csv",
  row.names = FALSE
)

bangladesh_data <- bind_rows(
  fread("data/clean_extraction/model_inputs_v5/bangladesh_2024_model_input.csv",
        encoding = "Latin-1", data.table = FALSE) %>% mutate(campaign = "2024"),
  fread("data/clean_extraction/model_inputs_v5/bangladesh_2025_model_input.csv",
        encoding = "Latin-1", data.table = FALSE) %>% mutate(campaign = "2025")
) %>%
  standardize_predictor_names() %>%
  mutate(
    # REVIEWER 2, comment 1: EC1_5_dS_m is used only to define external labels.
    # It never enters fitting, LASSO or the India probability-threshold choice.
    EC15 = as.numeric(EC1_5_dS_m),
    validation_id = paste(campaign, sample_id, sep = "_"),
    EC_class = factor(
      ifelse(EC15 >= BANGLADESH_EC15_PREFERRED_CUTOFF, "X1", "X0"),
      levels = c("X0", "X1")
    )
  )

if (nrow(bangladesh_data) != 245L || anyDuplicated(bangladesh_data$validation_id)) {
  stop("The v5 Bangladesh input must contain 245 uniquely identified observations.")
}

missing_bangladesh_predictors <- setdiff(selected_predictors, names(bangladesh_data))
if (length(missing_bangladesh_predictors) > 0L) {
  stop("Bangladesh data are missing selected predictors: ",
       paste(missing_bangladesh_predictors, collapse = ", "))
}

bangladesh_model_data <- bangladesh_data %>%
  select(EC_class, all_of(selected_predictors))

# IMPORTANT: Bangladesh labels are used only below for evaluation. They do not
# tune the models, select variables, or replace the fixed India threshold.
bangladesh_probability <- extract_x1_probability(predict(
  MultiStratEnsemble,
  newdata = bangladesh_model_data
))

bangladesh_metrics <- fixed_threshold_metrics(
  observed = bangladesh_model_data$EC_class,
  probability = bangladesh_probability,
  threshold = fixed_threshold,
  dataset_name = "Bangladesh fixed-threshold evaluation"
)

bangladesh_predictions <- bangladesh_data %>%
  transmute(
    validation_id,
    campaign,
    sample_id,
    EC1_5_dS_m = EC15,
    observed_cutoff_EC1_5_dS_m = BANGLADESH_EC15_PREFERRED_CUTOFF,
    observed = EC_class,
    probability = bangladesh_probability,
    predicted = ifelse(probability >= fixed_threshold, "X1", "X0")
  )
write.csv(
  bangladesh_predictions,
  "outputs/v5_grouped_frozen/bangladesh_fixed_threshold_predictions.csv",
  row.names = FALSE
)

# REVIEWER 2, comments 1-2: perform the prespecified EC1:5 label sensitivity
# sweep using the same frozen probabilities and India-derived probability
# threshold. No Bangladesh result is used to select either threshold.
bangladesh_threshold_sensitivity <- bind_rows(lapply(
  BANGLADESH_EC15_SWEEP_CUTOFFS,
  function(ec15_cutoff) {
    observed <- factor(
      ifelse(bangladesh_data$EC15 >= ec15_cutoff, "X1", "X0"),
      levels = c("X0", "X1")
    )
    result <- fixed_threshold_metrics(
      observed = observed,
      probability = bangladesh_probability,
      threshold = fixed_threshold,
      dataset_name = "Bangladesh frozen India model"
    )
    prevalence <- mean(observed == "X1")
    all_positive_f1 <- if (prevalence == 0) NA_real_ else 2 * prevalence / (1 + prevalence)
    result %>%
      mutate(
        EC1_5_cutoff_dS_m = ec15_cutoff,
        preferred = ec15_cutoff == BANGLADESH_EC15_PREFERRED_CUTOFF,
        positives = sum(observed == "X1"),
        negatives = sum(observed == "X0"),
        prevalence = prevalence,
        ROC_AUC = rank_auc(observed, bangladesh_probability),
        all_positive_accuracy = prevalence,
        all_positive_F1 = all_positive_f1,
        majority_class_accuracy = max(prevalence, 1 - prevalence),
        probability_threshold_source =
          "India training-only grouped out-of-fold predictions"
      )
  }
))

write.csv(
  bangladesh_threshold_sensitivity,
  "outputs/v5_grouped_frozen/bangladesh_ec15_threshold_sensitivity.csv",
  row.names = FALSE
)

# REVIEWER 2, comment 1: save a compact sensitivity figure with the preferred
# literature-derived EC1:5 value marked; this is not an optimisation curve.
png(
  "outputs/v5_grouped_frozen/bangladesh_ec15_threshold_sensitivity.png",
  width = 1800,
  height = 1200,
  res = 200
)
matplot(
  bangladesh_threshold_sensitivity$EC1_5_cutoff_dS_m,
  bangladesh_threshold_sensitivity[, c("ROC_AUC", "sensitivity", "specificity", "F1", "balanced_accuracy")],
  type = "b",
  pch = 1:5,
  lty = 1,
  col = c("black", "#0072B2", "#D55E00", "#009E73", "#CC79A7"),
  ylim = c(0, 1),
  xlab = expression(paste("Bangladesh EC"[1:5], " classification cut-off (dS/m)")),
  ylab = "Performance",
  main = "Frozen India-model sensitivity to Bangladesh EC1:5 outcome cut-off"
)
abline(v = BANGLADESH_EC15_PREFERRED_CUTOFF, lty = 2)
legend(
  "bottomright",
  legend = c("ROC AUC", "Sensitivity", "Specificity", "F1", "Balanced accuracy", "Preferred 1.05 dS/m"),
  col = c("black", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "black"),
  pch = c(1:5, NA),
  lty = c(rep(1, 5), 2),
  bty = "n"
)
dev.off()

# Diagnostic only: measure how well the frozen India model ranks Bangladesh
# observations independently of the fixed probability threshold. Bangladesh
# labels do not alter the fitted model, selected predictors, or threshold.
bangladesh_roc <- pROC::roc(
  response = as.integer(bangladesh_model_data$EC_class == "X1"),
  predictor = bangladesh_probability,
  levels = c(0, 1),
  direction = "<",
  quiet = TRUE
)
bangladesh_auc_ci <- pROC::ci.auc(bangladesh_roc, method = "delong")

bangladesh_auc_diagnostic <- data.frame(
  dataset = "Bangladesh frozen India model",
  n = nrow(bangladesh_model_data),
  positives = sum(bangladesh_model_data$EC_class == "X1"),
  negatives = sum(bangladesh_model_data$EC_class == "X0"),
  ROC_AUC = as.numeric(pROC::auc(bangladesh_roc)),
  CI95_lower = as.numeric(bangladesh_auc_ci[1]),
  CI95_upper = as.numeric(bangladesh_auc_ci[3]),
  use = "Diagnostic only; not used to fit the model or select the threshold"
)
write.csv(
  bangladesh_auc_diagnostic,
  "outputs/v5_grouped_frozen/bangladesh_frozen_model_auc.csv",
  row.names = FALSE
)

evaluation_metrics <- bind_rows(india_metrics, bangladesh_metrics)
write.csv(
  evaluation_metrics,
  "outputs/v5_grouped_frozen/fixed_threshold_evaluation_metrics.csv",
  row.names = FALSE
)

writeLines(
  capture.output(sessionInfo()),
  "outputs/v5_grouped_frozen/sessionInfo.txt"
)

print(selected_predictors)
print(fixed_threshold)
print(evaluation_metrics)
print(bangladesh_auc_diagnostic)


