# Exact model-agnostic SHAP values for the frozen revised CoSal ensemble.
# REVIEWER 2, model interpretability: explain the final stacked probability
# model without refitting it, changing its predictors, or using outcome labels.

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")
.libPaths(c("C:/Users/garim/AppData/Local/R/win-library/4.4", .libPaths()))

library(data.table)
library(caret)
library(caretEnsemble)
library(ggplot2)

OUTPUT <- "outputs/revision2_shap"
dir.create(OUTPUT, recursive = TRUE, showWarnings = FALSE)

model <- readRDS("outputs/v5_grouped_frozen/cosal_sa_grouped_rf_stack.rds")
selected <- fread(
  "outputs/v5_grouped_frozen/lasso_selected_predictors.csv",
  data.table = FALSE
)$predictor
partition <- fread(
  "outputs/v5_grouped_frozen/india_grouped_partition.csv",
  data.table = FALSE
)
india <- fread(
  "data/clean_extraction/model_inputs_v5/india_2024_model_input.csv",
  data.table = FALSE
)

aliases <- c(BLUE = "Blue", GREEN = "Green", RED = "Red",
             Blue_R = "Blue", Green_R = "Green", Red_R = "Red",
             NIR_R = "NIR", SWIR1_R = "SWIR1", SWIR2_R = "SWIR2")
for (old_name in names(aliases)) {
  new_name <- aliases[[old_name]]
  if (old_name %in% names(india) && !new_name %in% names(india))
    names(india)[names(india) == old_name] <- new_name
}

india <- merge(india, partition, by = "Name", all.x = FALSE, all.y = TRUE,
               sort = FALSE)
if (nrow(india) != 108L || anyNA(india[, selected]))
  stop("SHAP audit failed: expected all 108 partitioned India observations.")

predict_x1 <- function(newdata) {
  prediction <- predict(model, newdata = as.data.frame(newdata))
  if (!is.null(colnames(prediction)) && "X1" %in% colnames(prediction))
    return(as.numeric(prediction[["X1"]]))
  if (is.list(prediction) && "X1" %in% names(prediction))
    return(as.numeric(prediction[["X1"]]))
  stop("Could not identify the frozen ensemble X1 probability.")
}

background <- india[india$partition == "India training", selected, drop = FALSE]
explain <- india[, c("Name", "EC_class", "partition", selected), drop = FALSE]
p <- length(selected)
if (p != 5L) stop("Expected the five frozen LASSO-selected predictors.")

# Exact interventional Shapley values: enumerate all 2^5 feature coalitions and
# integrate missing features over the empirical India-training distribution.
shap_one <- function(row) {
  coalition_value <- numeric(2^p)
  for (mask in 0:(2^p - 1L)) {
    hybrid <- background
    present <- which(as.logical(intToBits(mask)[seq_len(p)]))
    if (length(present)) {
      for (j in present) hybrid[[selected[j]]] <- row[[selected[j]]]
    }
    coalition_value[mask + 1L] <- mean(predict_x1(hybrid))
  }

  phi <- numeric(p)
  for (j in seq_len(p)) {
    other_masks <- 0:(2^p - 1L)
    other_masks <- other_masks[bitwAnd(other_masks, bitwShiftL(1L, j - 1L)) == 0L]
    for (mask in other_masks) {
      size <- sum(as.logical(intToBits(mask)[seq_len(p)]))
      weight <- factorial(size) * factorial(p - size - 1L) / factorial(p)
      with_j <- bitwOr(mask, bitwShiftL(1L, j - 1L))
      phi[j] <- phi[j] + weight *
        (coalition_value[with_j + 1L] - coalition_value[mask + 1L])
    }
  }
  probability <- predict_x1(row[, selected, drop = FALSE])
  data.frame(
    feature = selected,
    feature_value = as.numeric(unlist(row[1, selected], use.names = FALSE)),
    shap_value = phi,
    baseline_probability = coalition_value[1],
    predicted_probability = probability,
    reconstruction_error = probability - coalition_value[1] - sum(phi)
  )
}

shap_rows <- vector("list", nrow(explain))
for (i in seq_len(nrow(explain))) {
  values <- shap_one(explain[i, , drop = FALSE])
  values$Name <- explain$Name[i]
  values$observed <- explain$EC_class[i]
  values$partition <- explain$partition[i]
  shap_rows[[i]] <- values
  if (i %% 10L == 0L || i == nrow(explain))
    message("Completed exact SHAP values for ", i, " of ", nrow(explain), " observations")
}
shap_values <- do.call(rbind, shap_rows)
if (max(abs(shap_values$reconstruction_error)) > 1e-8)
  stop("SHAP efficiency check failed.")

write.csv(shap_values, file.path(OUTPUT, "frozen_ensemble_exact_shap_values.csv"),
          row.names = FALSE)

summarise_shap <- function(data, scope) {
  out <- aggregate(cbind(abs_shap = abs(data$shap_value),
                         mean_shap = data$shap_value),
                   list(feature = data$feature), mean)
  names(out)[names(out) == "abs_shap"] <- "mean_absolute_shap"
  out$scope <- scope
  out$n_observations <- length(unique(data$Name))
  out[order(-out$mean_absolute_shap), ]
}
importance <- rbind(
  summarise_shap(shap_values, "All 108 India observations"),
  summarise_shap(shap_values[shap_values$partition == "India spatial evaluation", ],
                 "Held-out India spatial evaluation"),
  summarise_shap(shap_values[shap_values$partition == "India training", ],
                 "India training")
)
write.csv(importance, file.path(OUTPUT, "frozen_ensemble_shap_importance.csv"),
          row.names = FALSE)

direction <- do.call(rbind, lapply(split(shap_values, shap_values$feature), function(d) {
  data.frame(
    feature = d$feature[1],
    spearman_feature_shap = cor(d$feature_value, d$shap_value,
                                method = "spearman", use = "complete.obs"),
    interpretation = "Descriptive direction of model response; not a causal effect"
  )
}))
write.csv(direction, file.path(OUTPUT, "frozen_ensemble_shap_direction.csv"),
          row.names = FALSE)

all_importance <- importance[importance$scope == "All 108 India observations", ]
all_importance$feature <- factor(
  all_importance$feature,
  levels = rev(all_importance$feature[order(all_importance$mean_absolute_shap)])
)
p_importance <- ggplot(all_importance,
                       aes(x = mean_absolute_shap, y = feature)) +
  geom_col(fill = "#2C7FB8") +
  labs(x = "Mean absolute SHAP value (probability scale)", y = NULL) +
  theme_minimal(base_size = 12)
ggsave(file.path(OUTPUT, "Figure_SHAP_global_importance.png"), p_importance,
       width = 7.2, height = 4.6, dpi = 300)

plot_data <- shap_values
plot_data$value_standardised <- ave(
  plot_data$feature_value, plot_data$feature,
  FUN = function(x) as.numeric(scale(x)))
rank_order <- all_importance$feature[order(-all_importance$mean_absolute_shap)]
plot_data$feature <- factor(plot_data$feature, levels = rev(as.character(rank_order)))
set.seed(123)
p_summary <- ggplot(plot_data,
                    aes(x = shap_value, y = feature, colour = value_standardised)) +
  geom_vline(xintercept = 0, colour = "grey75") +
  geom_point(position = position_jitter(height = 0.16, width = 0),
             alpha = 0.75, size = 1.8) +
  scale_colour_gradient2(low = "#2166AC", mid = "grey85", high = "#B2182B",
                         midpoint = 0, name = "Standardised\nfeature value") +
  labs(x = "SHAP contribution to above-cutoff probability", y = NULL) +
  theme_minimal(base_size = 12)
ggsave(file.path(OUTPUT, "Figure_SHAP_summary.png"), p_summary,
       width = 8.2, height = 5.2, dpi = 300)

p_dependence <- ggplot(plot_data,
                       aes(x = feature_value, y = shap_value,
                           colour = partition)) +
  geom_hline(yintercept = 0, colour = "grey75") +
  geom_point(alpha = 0.75, size = 1.7) +
  geom_smooth(method = "loess", se = FALSE, colour = "black", linewidth = 0.6) +
  facet_wrap(~feature, scales = "free_x", ncol = 3) +
  labs(x = "Predictor value", y = "SHAP contribution",
       colour = "Analysis partition") +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave(file.path(OUTPUT, "Figure_SHAP_dependence.png"), p_dependence,
       width = 10, height = 7.2, dpi = 300)

writeLines(c(
  "Exact interventional SHAP values for the frozen CoSal stacked ensemble.",
  "The empirical 87-observation India training distribution is the background.",
  "All 32 coalitions of the five retained predictors were enumerated.",
  "SHAP values explain model probabilities and do not establish causal effects."
), file.path(OUTPUT, "SHAP_method_note.txt"))
writeLines(capture.output(sessionInfo()), file.path(OUTPUT, "sessionInfo.txt"))

print(importance)
print(direction)
