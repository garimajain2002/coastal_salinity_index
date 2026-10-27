# Publication figures from the frozen v5 analysis
# REVIEWER 1, figures; REVIEWER 2, comments 2, 4 and 7: every plotted value is
# read from saved v5 out-of-fold or fixed-threshold predictions.

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")
.libPaths(c("C:/Users/garim/AppData/Local/R/win-library/4.6", .libPaths()))
FIGURE_OUT <- "supplementary/POSTREVIEW/revision_figures"
dir.create(FIGURE_OUT, recursive = TRUE, showWarnings = FALSE)

library(ggplot2)

draw_confusion <- function(matrix, title, labels) {
  image(seq_len(ncol(matrix)), seq_len(nrow(matrix)), t(matrix[nrow(matrix):1, ]),
        col = colorRampPalette(c("white", "#2F75B5"))(100), axes = FALSE,
        xlab = "Predicted class", ylab = "Observed class", main = title)
  axis(1, seq_along(labels), labels, cex.axis = 0.78)
  axis(2, seq_along(labels), rev(labels), las = 2, cex.axis = 0.78)
  maximum <- max(matrix)
  for (row in seq_len(nrow(matrix))) {
    for (column in seq_len(ncol(matrix))) {
      value <- matrix[row, column]
      text(column, nrow(matrix) - row + 1, value,
           col = ifelse(value > maximum / 2, "white", "black"), font = 2)
    }
  }
}

lulc <- read.csv("gee/CoSal_clean_extraction_v5/india_lulc_grouped_oof_validation.csv")
lulc_matrix <- table(
  factor(lulc$class, levels = 0:2),
  factor(lulc$classification, levels = 0:2)
)

lulc_labels <- c("Other land", "Dry aquaculture", "Active aquaculture")
lulc_plot <- as.data.frame(lulc_matrix)
names(lulc_plot) <- c("observed_code", "predicted_code", "count")
lulc_plot$observed <- factor(
  lulc_labels[as.integer(lulc_plot$observed_code)],
  levels = rev(lulc_labels)
)
lulc_plot$predicted <- factor(
  lulc_labels[as.integer(lulc_plot$predicted_code)],
  levels = lulc_labels
)
lulc_plot$text_colour <- ifelse(
  lulc_plot$count > max(lulc_plot$count) / 2, "white", "black"
)

# REVISION—Reviewer 2, Figure 3: rebuild the validation matrix with explicit
# margins so class labels and validation statistics remain outside the tiles.
p_lulc <- ggplot(lulc_plot, aes(x = predicted, y = observed, fill = count)) +
  geom_tile(colour = "white", linewidth = 1.1) +
  geom_text(aes(label = count, colour = text_colour),
            size = 8, fontface = "bold", show.legend = FALSE) +
  scale_colour_identity() +
  scale_fill_gradient(low = "#F7FBFF", high = "#2C73B4", guide = "none") +
  coord_equal(expand = FALSE) +
  labs(
    title = "Landsat 8 land-cover validation",
    subtitle = paste0(
      "Five-fold grouped out-of-fold predictions (n = 876)\n",
      "Overall accuracy = 0.951; kappa = 0.924"
    ),
    x = "Predicted class",
    y = "Observed class"
  ) +
  theme_minimal(base_size = 18) +
  theme(
    panel.grid = element_blank(),
    axis.text.x = element_text(size = 15, margin = margin(t = 10)),
    axis.text.y = element_text(size = 15, margin = margin(r = 10)),
    axis.title = element_text(size = 18, face = "bold"),
    axis.title.x = element_text(margin = margin(t = 16)),
    axis.title.y = element_text(margin = margin(r = 16)),
    plot.title = element_text(size = 24, face = "bold", hjust = 0.5),
    plot.subtitle = element_text(size = 16, hjust = 0.5, lineheight = 1.25),
    plot.margin = margin(25, 35, 30, 35)
  )

ggsave(file.path(FIGURE_OUT, "Figure_S_LULC_validation.png"), p_lulc,
       width = 9.2, height = 8.2, dpi = 300, bg = "white")

india <- read.csv("outputs/v5_grouped_frozen/india_spatial_evaluation_predictions.csv")
bangladesh <- read.csv("outputs/v5_grouped_frozen/bangladesh_fixed_threshold_predictions.csv")
sweep <- read.csv("outputs/v5_grouped_frozen/bangladesh_ec15_threshold_sensitivity.csv")

india_matrix <- table(factor(india$observed, levels = c("X0", "X1")),
                      factor(india$predicted, levels = c("X0", "X1")))
bangladesh_matrix <- table(factor(bangladesh$observed, levels = c("X0", "X1")),
                           factor(bangladesh$predicted, levels = c("X0", "X1")))

png(file.path(FIGURE_OUT, "Figure_S_Frozen_validation_and_sensitivity.png"),
    width = 4200, height = 1450, res = 300)
layout(matrix(1:3, nrow = 1), widths = c(1, 1, 1.35))
par(mar = c(5, 5, 4, 2))
draw_confusion(india_matrix, "India spatial evaluation (n = 21)",
               c("Below cutoff", "At/above cutoff"))
mtext("a", side = 3, adj = 0, line = 2, font = 2)
draw_confusion(bangladesh_matrix, "Bangladesh external evaluation (n = 245)",
               c("Below cutoff", "At/above cutoff"))
mtext("b", side = 3, adj = 0, line = 2, font = 2)

par(mar = c(5, 5, 4, 1))
plot(sweep$EC1_5_cutoff_dS_m, sweep$ROC_AUC, type = "b", pch = 16,
     col = "#1B4F72", ylim = c(0, 1),
     xlab = "Bangladesh EC1:5 outcome cutoff (dS/m)", ylab = "Performance",
     main = "Frozen-model threshold sensitivity")
lines(sweep$EC1_5_cutoff_dS_m, sweep$balanced_accuracy, type = "b", pch = 15, col = "#148F77")
lines(sweep$EC1_5_cutoff_dS_m, sweep$sensitivity, type = "b", pch = 17, col = "#D35400")
lines(sweep$EC1_5_cutoff_dS_m, sweep$specificity, type = "b", pch = 25, col = "#7D3C98")
lines(sweep$EC1_5_cutoff_dS_m, sweep$F1, type = "b", pch = 18, col = "#2C3E50")
lines(sweep$EC1_5_cutoff_dS_m, sweep$all_positive_F1, lty = 2, col = "#7F8C8D")
abline(v = 1.05, lty = 3)
grid(col = "grey90")
legend("bottomleft",
       c("ROC AUC", "Balanced accuracy", "Sensitivity", "Specificity", "F1",
         "All-positive F1 baseline", "Preferred 1.05 dS/m"),
       col = c("#1B4F72", "#148F77", "#D35400", "#7D3C98", "#2C3E50", "#7F8C8D", "black"),
       pch = c(16, 15, 17, 25, 18, NA, NA), lty = c(rep(1, 5), 2, 3),
       bty = "n", cex = 0.78)
mtext("c", side = 3, adj = 0, line = 2, font = 2)
dev.off()
