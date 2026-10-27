# ==============================================================================
# Reviewer 2, comment 1: EC1:2, EC1:5 and ECe conversion evidence
# ==============================================================================
# This analysis supports method harmonisation for the Bangladesh sensitivity
# analysis. It does not redefine the India operational EC1:2 cut-off and does
# not use Bangladesh model performance to choose a conversion.

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")

# REVIEWER 2, comment 1: keep the conversion analysis reproducible and separate
# from model fitting. Base R is sufficient, so no additional packages are needed.
ANALYSIS_SEED <- 123L
N_BOOTSTRAP <- 2000L
INDIA_EC12_CUTOFF_D_S_M <- 1.90
MANDAL_ECE_TO_EC12_RATIO_OF_MEANS <- 4.26 / 1.52
BANGLADESH_EC15_PREFERRED_D_S_M <- 1.05
BANGLADESH_EC15_SWEEP_D_S_M <- seq(0.75, 1.25, by = 0.05)

set.seed(ANALYSIS_SEED)
dir.create("outputs/revised_grouped", recursive = TRUE, showWarnings = FALSE)

# REVIEWER 2, comment 1: Passing-Bablok is calculated from pairwise slopes.
# All datasets here have positive slopes, so the standard exclusion of -1
# slopes does not affect the estimate.
passing_bablok <- function(x, y) {
  pairs <- utils::combn(seq_along(x), 2L)
  dx <- x[pairs[2L, ]] - x[pairs[1L, ]]
  dy <- y[pairs[2L, ]] - y[pairs[1L, ]]
  slopes <- dy[dx != 0] / dx[dx != 0]
  slopes <- slopes[is.finite(slopes) & slopes != -1]
  if (length(slopes) == 0L) return(c(intercept = NA_real_, slope = NA_real_))
  slope <- stats::median(slopes)
  c(intercept = stats::median(y - slope * x), slope = slope)
}

# REVIEWER 2, comment 1: Deming regression with lambda = 1 is a secondary
# errors-in-variables estimate; OLS is retained only as a reference analysis.
deming_lambda_one <- function(x, y) {
  s_xx <- stats::var(x)
  s_yy <- stats::var(y)
  s_xy <- stats::cov(x, y)
  slope <- (s_yy - s_xx + sqrt((s_yy - s_xx)^2 + 4 * s_xy^2)) / (2 * s_xy)
  c(intercept = mean(y) - slope * mean(x), slope = slope)
}

fit_conversion_methods <- function(data, x_name, y_name, analysis_name) {
  x <- data[[x_name]]
  y <- data[[y_name]]
  ols <- stats::coef(stats::lm(y ~ x))
  estimates <- rbind(
    Passing_Bablok = passing_bablok(x, y),
    Deming_lambda_1 = deming_lambda_one(x, y),
    OLS_reference = c(intercept = unname(ols[1L]), slope = unname(ols[2L]))
  )
  data.frame(
    analysis = analysis_name,
    method = rownames(estimates),
    n = nrow(data),
    x_measure = x_name,
    y_measure = y_name,
    intercept = estimates[, "intercept"],
    slope = estimates[, "slope"],
    row.names = NULL
  )
}

# REVIEWER 2, comment 1: preserve the source values as published. The flagged
# Sanerberi value is excluded from the primary Raba fit but retained unchanged
# in the dataset and included in a named sensitivity analysis.
conversion_data <- read.csv(
  "data/EC_conversion/literature_paired_ec.csv",
  stringsAsFactors = FALSE,
  check.names = FALSE
)

haldar <- subset(conversion_data, source == "Haldar_et_al_2021")
raba_primary <- subset(
  conversion_data,
  source == "Raba_et_al_2017" & source_table == "Table_4" & primary_analysis == "yes"
)
raba_with_flagged <- subset(
  conversion_data,
  source == "Raba_et_al_2017" & source_table == "Table_4"
)
raba_temporal <- subset(
  conversion_data,
  source == "Raba_et_al_2017" & source_table == "Table_2"
)

conversion_models <- rbind(
  fit_conversion_methods(haldar, "EC1_5_dS_m", "ECe_dS_m", "Haldar paired values"),
  fit_conversion_methods(raba_primary, "EC1_5_dS_m", "EC1_2_dS_m", "Raba crop fields; flagged row excluded"),
  fit_conversion_methods(raba_with_flagged, "EC1_5_dS_m", "EC1_2_dS_m", "Raba crop fields; flagged row included"),
  fit_conversion_methods(raba_temporal, "EC1_5_dS_m", "EC1_2_dS_m", "Raba temporal means; supportive only")
)

write.csv(
  conversion_models,
  "outputs/revised_grouped/ec_conversion_model_estimates.csv",
  row.names = FALSE
)

# REVIEWER 2, comment 1: the Mandal statistic is explicitly a ratio of reported
# means, not a paired regression slope. Chaining it through the two published
# Haldar equations provides transparent literature-derived threshold routes.
target_ece <- INDIA_EC12_CUTOFF_D_S_M * MANDAL_ECE_TO_EC12_RATIO_OF_MEANS
published_haldar_intercept_route <- (target_ece - 0.437) / 4.824
published_haldar_zero_intercept_route <- target_ece / 5.035

threshold_routes <- data.frame(
  route = c(
    "Naive dilution ratio only",
    "Mandal ratio of means plus Haldar equation with intercept",
    "Mandal ratio of means plus Haldar zero-intercept equation",
    "Prespecified preferred value used for sensitivity reporting"
  ),
  EC1_2_target_dS_m = INDIA_EC12_CUTOFF_D_S_M,
  ECe_intermediate_dS_m = c(NA, target_ece, target_ece, NA),
  EC1_5_equivalent_dS_m = c(
    INDIA_EC12_CUTOFF_D_S_M * 2 / 5,
    published_haldar_intercept_route,
    published_haldar_zero_intercept_route,
    BANGLADESH_EC15_PREFERRED_D_S_M
  ),
  use = c(
    "Lower-bound sensitivity only; assumes proportional dilution",
    "Literature-derived route",
    "Literature-derived route",
    "Marked point estimate; not tuned against model performance"
  )
)

write.csv(
  threshold_routes,
  "outputs/revised_grouped/ec_conversion_threshold_routes.csv",
  row.names = FALSE
)

# REVIEWER 2, comment 1: bootstrap Haldar sample locations to quantify sampling
# uncertainty in the chained threshold. Mandal sampling uncertainty cannot be
# propagated because sample-level paired values were not reported.
bootstrap_threshold <- function(method) {
  replicate(N_BOOTSTRAP, {
    sample_rows <- sample(seq_len(nrow(haldar)), replace = TRUE)
    sample_data <- haldar[sample_rows, , drop = FALSE]
    fit <- switch(
      method,
      Passing_Bablok = passing_bablok(sample_data$EC1_5_dS_m, sample_data$ECe_dS_m),
      Deming_lambda_1 = deming_lambda_one(sample_data$EC1_5_dS_m, sample_data$ECe_dS_m),
      OLS_reference = {
        value <- stats::coef(stats::lm(ECe_dS_m ~ EC1_5_dS_m, data = sample_data))
        c(intercept = unname(value[1L]), slope = unname(value[2L]))
      }
    )
    (target_ece - fit["intercept"]) / fit["slope"]
  })
}

bootstrap_methods <- c("Passing_Bablok", "Deming_lambda_1", "OLS_reference")
bootstrap_results <- do.call(rbind, lapply(bootstrap_methods, function(method) {
  values <- bootstrap_threshold(method)
  data.frame(
    method = method,
    bootstrap_resamples = N_BOOTSTRAP,
    EC1_5_equivalent_median_dS_m = stats::median(values, na.rm = TRUE),
    CI95_lower_dS_m = unname(stats::quantile(values, 0.025, na.rm = TRUE)),
    CI95_upper_dS_m = unname(stats::quantile(values, 0.975, na.rm = TRUE)),
    limitation = "Haldar sampling uncertainty only; Mandal summary-statistic uncertainty unavailable"
  )
}))

write.csv(
  bootstrap_results,
  "outputs/revised_grouped/ec_conversion_bootstrap_intervals.csv",
  row.names = FALSE
)

# REVIEWER 2, comment 1: save the sweep specification before examining model
# performance. These cut-offs change only Bangladesh observed labels.
write.csv(
  data.frame(
    EC1_5_cutoff_dS_m = BANGLADESH_EC15_SWEEP_D_S_M,
    preferred = BANGLADESH_EC15_SWEEP_D_S_M == BANGLADESH_EC15_PREFERRED_D_S_M,
    specification = "Prespecified before frozen-model sensitivity analysis"
  ),
  "outputs/revised_grouped/bangladesh_ec15_sweep_specification.csv",
  row.names = FALSE
)

# REVIEWER 2, comment 4: record the software version and analysis seed used for
# this conversion analysis.
writeLines(
  capture.output(sessionInfo()),
  "outputs/revised_grouped/ec_conversion_sessionInfo.txt"
)

print(conversion_models)
print(threshold_routes)
print(bootstrap_results)
