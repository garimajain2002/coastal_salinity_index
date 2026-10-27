# Export tightly cropped historical map panels for manual figure assembly.
# REVISION—Reviewer 2, historical reconstruction figure: each district and
# sampling-area map is supplied independently without titles, borders or legend.

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")
.libPaths(c("C:/Users/garim/AppData/Local/R/win-library/4.4", .libPaths()))
library(terra)

INPUT <- "gee/CoSal_revision2_historical_sensor_specific"
SOURCE <- "outputs/revision2_historical"
OUTPUT <- file.path(SOURCE, "individual_maps")
dir.create(OUTPUT, recursive = TRUE, showWarnings = FALSE)

years <- c(1995, 2001, 2005, 2010, 2014, 2017, 2021, 2024)
colours <- c("#D9D9D9", "#E69F00", "#0072B2")
breaks <- c(-0.5, 0.5, 1.5, 2.5)

classification_file <- function(year) {
  stem <- if (year <= 2010) {
    paste0("jagatsinghpur_", year, "_rf_harmonised")
  } else {
    paste0("jagatsinghpur_", year)
  }
  file.path(SOURCE, paste0(stem, "_revised_classification.tif"))
}

export_tight_png <- function(x, filename) {
  x <- trim(x)
  map_extent <- ext(x)
  aspect <- (ymax(map_extent) - ymin(map_extent)) /
    (xmax(map_extent) - xmin(map_extent))
  width <- 2400L
  height <- as.integer(max(1000, min(2600, round(width * aspect))))

  png(filename, width = width, height = height, res = 300,
      bg = "transparent")
  par(mar = c(0, 0, 0, 0), oma = c(0, 0, 0, 0),
      xaxs = "i", yaxs = "i")
  plot(x, col = colours, breaks = breaks, axes = FALSE, legend = FALSE,
       colNA = "transparent", mar = c(0, 0, 0, 0))
  dev.off()
}

for (year in years) {
  district <- rast(classification_file(year))
  predictor_file <- file.path(
    INPUT,
    paste0("jagatsinghpur_", year,
           "_revision2_sensor_specific_predictors.tif")
  )
  sampling_flag <- rast(predictor_file)[["sampling_area"]]
  sampling <- trim(mask(district, sampling_flag, maskvalues = 0))

  export_tight_png(
    district,
    file.path(OUTPUT, paste0("JSP_district_", year, ".png"))
  )
  export_tight_png(
    sampling,
    file.path(OUTPUT, paste0("sampling_area_", year, ".png"))
  )
}

message("Exported 16 individual historical map PNGs to: ", OUTPUT)

# REVISION—Reviewer 2, historical reconstruction: export a separate vertical
# legend for assembling the individual year panels without repeated legends.
legend_file <- file.path(OUTPUT, "historical_map_legend_vertical.png")
png(
  legend_file,
  width = 1650,
  height = 1050,
  res = 300,
  bg = "transparent"
)
par(mar = c(0, 0, 0, 0), xpd = NA)
plot.new()
legend(
  "center",
  legend = c(
    "Below operational EC cutoff",
    "At or above operational EC cutoff",
    "Active or mixed aquaculture"
  ),
  fill = c("#D9D9D9", "#E69F00", "#0072B2"),
  border = NA,
  bty = "n",
  cex = 1.75,
  y.intersp = 1.45,
  x.intersp = 0.8
)
dev.off()

message("Exported separate vertical legend to: ", legend_file)
