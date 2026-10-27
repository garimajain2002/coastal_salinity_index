# Regenerate Supplementaries 5 and 11 from the corrected 108-point extraction.
# REVIEWER 1, Supplementaries 5 and 11; REVIEWER 2, comments 2 and 4:
# no table or figure in this script reads the superseded soil_data_allindices.csv.

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")
OUT <- "supplementary/POSTREVIEW/revision2_supplement/Supp_05_11"
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

india <- read.csv("data/clean_extraction/model_inputs_v5/india_2024_model_input.csv",
                  check.names = FALSE)
raw <- read.csv("data/soil_data_raw.csv", check.names = FALSE)

names(india)[names(india) == "BLUE"] <- "Blue"
names(india)[names(india) == "GREEN"] <- "Green"
names(india)[names(india) == "RED"] <- "Red"

soil <- merge(
  india,
  raw[, c("Name", "pH", "Soil_Moisture_Lab")],
  by = "Name", all.x = TRUE, sort = FALSE
)
stopifnot(nrow(soil) == 108L, !anyDuplicated(soil$Name))

bands <- c("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2")
indices <- c("NDVI", "NDWI", "NDSI1", "NDSI2", "SI1", "SI2", "SI3",
             "SI4", "SI5", "SAVI", "VSSI")
combinations <- c("NBR", "NBG", "NBNIR", "NBSWIR1", "NBSWIR2",
                  "NRSWIR1", "NRSWIR2", "NGSWIR1", "NGSWIR2",
                  "NNIRSWIR1", "NNIRSWIR2")
predictors <- c(bands, indices, combinations)

# REVIEWER 1: replace the old correlation matrix with the exact revised sample.
cor_variables <- c("EC", "pH", "Soil_Moisture_Lab", predictors)
correlation <- cor(soil[, cor_variables], use = "pairwise.complete.obs")
write.csv(correlation,
          file.path(OUT, "revised_correlation_matrix.csv"))

fit_one <- function(predictor, form) {
  d <- soil[, c("EC", predictor)]
  names(d)[2] <- "x"
  d <- d[complete.cases(d), ]
  fit <- switch(
    form,
    linear = lm(EC ~ x, data = d),
    log = lm(EC ~ log(pmax(x - min(x) + 1e-06, 1e-06)), data = d),
    quadratic = lm(EC ~ x + I(x^2), data = d)
  )
  s <- summary(fit)
  coefficient_table <- coef(s)
  coefficient_value <- function(row, column) {
    if (row %in% rownames(coefficient_table)) coefficient_table[row, column] else NA_real_
  }
  slope_row <- if (form == "log") {
    grep("^log\\(", rownames(coefficient_table), value = TRUE)[1]
  } else {
    "x"
  }
  quadratic_row <- grep("I\\(x\\^2\\)", rownames(coefficient_table), value = TRUE)[1]
  if (length(slope_row) == 0L || is.na(slope_row)) slope_row <- ""
  if (length(quadratic_row) == 0L || is.na(quadratic_row)) quadratic_row <- ""
  data.frame(
    predictor = predictor, family = if (predictor %in% bands) "Band" else
      if (predictor %in% indices) "Published index" else "Normalized combination",
    form = form, n = nrow(d),
    beta_0 = coefficient_value("(Intercept)", "Estimate"),
    SE_beta_0 = coefficient_value("(Intercept)", "Std. Error"),
    p_beta_0 = coefficient_value("(Intercept)", "Pr(>|t|)"),
    beta_1 = coefficient_value(slope_row, "Estimate"),
    SE_beta_1 = coefficient_value(slope_row, "Std. Error"),
    p_beta_1 = coefficient_value(slope_row, "Pr(>|t|)"),
    beta_2 = coefficient_value(quadratic_row, "Estimate"),
    SE_beta_2 = coefficient_value(quadratic_row, "Std. Error"),
    p_beta_2 = coefficient_value(quadratic_row, "Pr(>|t|)"),
    R2 = s$r.squared, adjusted_R2 = s$adj.r.squared,
    AIC = AIC(fit), BIC = BIC(fit),
    RMSE = sqrt(mean(residuals(fit)^2)), stringsAsFactors = FALSE
  )
}

model_comparison <- do.call(rbind, lapply(predictors, function(x) {
  do.call(rbind, lapply(c("linear", "log", "quadratic"),
                        function(form) fit_one(x, form)))
}))
write.csv(model_comparison,
          file.path(OUT, "revised_univariate_model_comparison.csv"),
          row.names = FALSE)

# REVISION—Reviewer 1, Supplementary 6: provide a publication-ready table from
# the final 108-observation extraction, including coefficient uncertainty, BIC
# and significance. The full-precision file above remains the audit output.
significance_stars <- function(p) {
  ifelse(is.na(p), "", ifelse(p < 0.001, "***",
    ifelse(p < 0.01, "**", ifelse(p < 0.05, "*", ""))))
}

publication_table <- model_comparison[order(-model_comparison$R2), ]
publication_table$beta_0_significance <- significance_stars(publication_table$p_beta_0)
publication_table$beta_1_significance <- significance_stars(publication_table$p_beta_1)
publication_table$beta_2_significance <- significance_stars(publication_table$p_beta_2)
publication_table$model_definition <- ifelse(
  publication_table$form == "linear", "EC = beta_0 + beta_1(x)",
  ifelse(publication_table$form == "log",
    "EC = beta_0 + beta_1 log[x - min(x) + 0.000001]",
    "EC = beta_0 + beta_1(x) + beta_2(x^2)")
)

publication_table <- publication_table[, c(
  "predictor", "family", "form", "model_definition", "n",
  "beta_0", "SE_beta_0", "p_beta_0", "beta_0_significance",
  "beta_1", "SE_beta_1", "p_beta_1", "beta_1_significance",
  "beta_2", "SE_beta_2", "p_beta_2", "beta_2_significance",
  "R2", "adjusted_R2", "AIC", "BIC", "RMSE"
)]

write.csv(publication_table,
          file.path(OUT, "Table_S6_1_univariate_models_full_precision.csv"),
          row.names = FALSE, na = "")

publication_rounded <- publication_table
coefficient_columns <- c("beta_0", "SE_beta_0", "beta_1", "SE_beta_1",
                         "beta_2", "SE_beta_2")
p_columns <- c("p_beta_0", "p_beta_1", "p_beta_2")
fit_columns <- c("R2", "adjusted_R2")
publication_rounded[coefficient_columns] <- lapply(
  publication_rounded[coefficient_columns], round, digits = 3
)
publication_rounded[p_columns] <- lapply(
  publication_rounded[p_columns], function(x) ifelse(is.na(x), NA, round(x, 4))
)
publication_rounded[fit_columns] <- lapply(
  publication_rounded[fit_columns], round, digits = 3
)
publication_rounded[c("AIC", "BIC", "RMSE")] <- lapply(
  publication_rounded[c("AIC", "BIC", "RMSE")], round, digits = 1
)

write.csv(publication_rounded,
          file.path(OUT, "Table_S6_1_univariate_models_publication_ready.csv"),
          row.names = FALSE, na = "")

format_p_value <- function(p) {
  ifelse(is.na(p), "", ifelse(p < 0.0001, "<0.0001", sprintf("%.4f", p)))
}
publication_compact <- publication_rounded
publication_compact$p_beta_0 <- format_p_value(publication_table$p_beta_0)
publication_compact$p_beta_1 <- format_p_value(publication_table$p_beta_1)
publication_compact$p_beta_2 <- format_p_value(publication_table$p_beta_2)
publication_compact$beta_0 <- ifelse(
  is.na(publication_table$beta_0), "",
  paste0(sprintf("%.3f", publication_table$beta_0),
         publication_table$beta_0_significance)
)
publication_compact$beta_1 <- ifelse(
  is.na(publication_table$beta_1), "",
  paste0(sprintf("%.3f", publication_table$beta_1),
         publication_table$beta_1_significance)
)
publication_compact$beta_2 <- ifelse(
  is.na(publication_table$beta_2), "",
  paste0(sprintf("%.3f", publication_table$beta_2),
         publication_table$beta_2_significance)
)
publication_compact$SE_beta_0 <- ifelse(
  is.na(publication_table$SE_beta_0), "",
  paste0("(", sprintf("%.3f", publication_table$SE_beta_0), ")")
)
publication_compact$SE_beta_1 <- ifelse(
  is.na(publication_table$SE_beta_1), "",
  paste0("(", sprintf("%.3f", publication_table$SE_beta_1), ")")
)
publication_compact$SE_beta_2 <- ifelse(
  is.na(publication_table$SE_beta_2), "",
  paste0("(", sprintf("%.3f", publication_table$SE_beta_2), ")")
)
publication_compact <- publication_compact[, c(
  "predictor", "form", "n", "beta_0", "SE_beta_0", "p_beta_0",
  "beta_1", "SE_beta_1", "p_beta_1", "beta_2", "SE_beta_2", "p_beta_2",
  "R2", "adjusted_R2", "AIC", "BIC", "RMSE"
)]
names(publication_compact) <- c(
  "Predictor", "Fit", "n", "beta_0", "SE_beta_0", "p_beta_0",
  "beta_1", "SE_beta_1", "p_beta_1", "beta_2", "SE_beta_2", "p_beta_2",
  "R2", "Adjusted_R2", "AIC", "BIC", "RMSE_uS_cm"
)

write.csv(publication_compact,
          file.path(OUT, "Table_S6_1_univariate_models_compact_all.csv"),
          row.names = FALSE, na = "")
write.csv(head(publication_compact, 20),
          file.path(OUT, "Table_S6_1_univariate_models_top20.csv"),
          row.names = FALSE, na = "")

ec_cor <- data.frame(
  predictor = predictors,
  EC_correlation = vapply(predictors, function(x)
    cor(soil$EC, soil[[x]], use = "complete.obs"), numeric(1)),
  moisture_correlation = vapply(predictors, function(x)
    cor(soil$Soil_Moisture_Lab, soil[[x]], use = "complete.obs"), numeric(1))
)
write.csv(ec_cor,
          file.path(OUT, "revised_predictor_correlations.csv"),
          row.names = FALSE)

# REVIEWER 1: Figure replacement uses only predictors selected by the revised
# training-only LASSO. Curves are descriptive quadratic fits, not causal effects.
selected <- c("Green", "SWIR2", "NDWI", "NBNIR", "NNIRSWIR1")
# REVISION—Reviewer 1, Figure S11: pair EC and moisture results for the same
# predictor. Orange denotes EC and blue denotes laboratory soil moisture.
plot_relationship <- function(predictor, response, point_colour, line_colour,
                              ylab, panel_title) {
  ok <- complete.cases(soil[, c(response, predictor)])
  x_values <- soil[[predictor]][ok]
  y_values <- soil[[response]][ok]
  grid <- seq(min(x_values), max(x_values), length.out = 200)
  fit <- lm(y_values ~ x_values + I(x_values^2))
  fitted <- predict(
    fit,
    newdata = data.frame(x_values = grid),
    interval = "confidence",
    level = 0.95
  )

  plot(x_values, y_values, type = "n", xlab = predictor, ylab = ylab,
       main = panel_title)
  polygon(c(grid, rev(grid)), c(fitted[, "lwr"], rev(fitted[, "upr"])),
          col = adjustcolor(line_colour, alpha.f = 0.18), border = NA)
  points(x_values, y_values, pch = 16,
         col = adjustcolor(point_colour, alpha.f = 0.68), cex = 0.85)
  lines(grid, fitted[, "fit"], col = line_colour, lwd = 2.2)
}

png(file.path(OUT, "Figure_S11_revised_EC_moisture_relationships.png"),
    width = 2600, height = 4000, res = 240)
par(mfrow = c(length(selected), 2), mar = c(4.2, 4.3, 2.2, 1),
    oma = c(1.5, 0, 2.5, 0))
for (x in selected) {
  # 95% confidence intervals describe uncertainty in the fitted mean curve.
  plot_relationship(
    x, "EC", point_colour = "#E68613", line_colour = "#C45A00",
    ylab = expression(EC[1:2]~(mu*S/cm)), panel_title = paste(x, "| EC")
  )
  plot_relationship(
    x, "Soil_Moisture_Lab", point_colour = "#3182BD",
    line_colour = "#08519C", ylab = "Gravimetric soil moisture (%)",
    panel_title = paste(x, "| Moisture")
  )
}
mtext(
  paste0("Quadratic mean fits with 95% confidence bands; ",
         "EC n = 108, laboratory moisture n = ",
         sum(!is.na(soil$Soil_Moisture_Lab))),
  side = 3, outer = TRUE, line = 0.6, font = 2, cex = 1.05
)
dev.off()

writeLines(capture.output(sessionInfo()),
           file.path(OUT, "sessionInfo.txt"))
print(ec_cor[match(selected, ec_cor$predictor), ])
