# Apply the frozen revised ensemble to clean historical predictor rasters.
# REVIEWER 1, historical figures; REVIEWER 2, comments 2, 4, 5 and 7:
# the fitted model and 0.401 probability cutoff are never recalibrated here.

setwd("C:/Users/garim/Documents/GitHub/coastal_salinity_index - edited")
# REVIEWER 1, reproducibility: use the installed geospatial/model library that
# contains terra and the packages needed to restore the frozen ensemble.
.libPaths(c("C:/Users/garim/AppData/Local/R/win-library/4.4", .libPaths()))
library(terra)
library(caret)
library(caretEnsemble)

INPUT <- "gee/CoSal_revision2_historical_sensor_specific"
HARMONISED_L5 <- "data/harmonised_landsat5"
OUTPUT <- "outputs/revision2_historical"
dir.create(OUTPUT, recursive = TRUE, showWarnings = FALSE)
years <- c(1995, 2001, 2005, 2010, 2014, 2017, 2021, 2024)
selected <- c("Green", "SWIR2", "NDWI", "NBNIR", "NNIRSWIR1")
probability_cutoff <- 0.401
model <- readRDS("outputs/v5_grouped_frozen/cosal_sa_grouped_rf_stack.rds")

extract_probability <- function(prediction) {
  if (is.atomic(prediction) && is.null(dim(prediction))) return(as.numeric(prediction))
  if (!is.null(colnames(prediction)) && "X1" %in% colnames(prediction))
    # REVIEWER 2, reproducible prediction: [[ ]] returns the numeric column for
    # both data.frame and data.table objects; [, "X1"] can return a nested list.
    return(as.numeric(prediction[["X1"]]))
  if (ncol(prediction) == 1L) return(as.numeric(prediction[[1]]))
  stop("Could not identify X1 probability from the frozen stack.")
}

predict_stack <- function(model, data) {
  data <- as.data.frame(data)
  extract_probability(predict(model, newdata = data))
}

area_for <- function(classification, sampling_flag, label, year) {
  regions <- list(
    District = classification,
    Sampling_area = mask(classification, sampling_flag, maskvalues = 0)
  )
  do.call(rbind, lapply(names(regions), function(region) {
    x <- regions[[region]]
    # cellSize(mask=TRUE) returns area only for the mapped cells in this region.
    # Multiplication by a class indicator avoids terra::ifel recycling a raster
    # argument, which would incorrectly inflate the class-specific totals.
    area <- cellSize(x, unit = "km", mask = TRUE)
    sum_area <- function(condition) {
      global(area * condition, "sum", na.rm = TRUE)[1, 1]
    }
    data.frame(
      year = year, region = region,
      # REVIEWER 1, historical area calculations: sum geodesic cell area only
      # where each mapped class is actually present; FALSE cells must be NA.
      mapped_area_km2 = global(area, "sum", na.rm = TRUE)[1, 1],
      below_cutoff_km2 = sum_area(x == 0),
      at_or_above_cutoff_km2 = sum_area(x == 1),
      active_aquaculture_km2 = sum_area(x == 2),
      source = label
    )
  }))
}

summaries <- list()
map_files <- character()
for (year in years) {
  input <- file.path(INPUT, paste0("jagatsinghpur_", year,
                                   "_revision2_sensor_specific_predictors.tif"))
  if (!file.exists(input)) stop("Missing Earth Engine export: ", input)
  x <- rast(input)
  required <- c(selected, "landcover_class", "permanent_water", "sampling_area")
  if (!all(required %in% names(x)))
    stop("Historical raster ", year, " is missing bands: ",
         paste(setdiff(required, names(x)), collapse = ", "))

  if (year <= 2010) {
    # REVIEWER 1, Landsat harmonisation: salinity predictors for Landsat 5
    # must come from the two-stage Perikamana et al. RF-harmonised imagery,
    # not from a generic bandwise linear transformation. The saved RF outputs
    # retain Collection 2 integer scaling and are aligned to the new mask grid.
    harmonised_file <- file.path(
      HARMONISED_L5,
      paste0("OD_4_geomedian_", year, "_predicted_predicted.tif"))
    if (!file.exists(harmonised_file))
      stop("Missing RF-harmonised Landsat 5 raster: ", harmonised_file)
    harmonised <- rast(harmonised_file)
    if (nlyr(harmonised) != 6L)
      stop("RF-harmonised raster must contain six bands: ", harmonised_file)
    names(harmonised) <- c("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2")
    harmonised <- harmonised * 0.0000275 - 0.2
    harmonised <- project(harmonised, x[[1]], method = "bilinear")
    salinity_predictors <- c(
      harmonised$Green,
      harmonised$SWIR2,
      (harmonised$Green - harmonised$NIR) /
        (harmonised$Green + harmonised$NIR),
      (harmonised$Blue - harmonised$NIR) /
        (harmonised$Blue + harmonised$NIR),
      (harmonised$NIR - harmonised$SWIR1) /
        (harmonised$NIR + harmonised$SWIR1)
    )
    names(salinity_predictors) <- selected
    output_stem <- paste0("jagatsinghpur_", year, "_rf_harmonised")
    source_label <- paste0(
      "Perikamana two-stage RF-harmonised Landsat 5; frozen India stack; ",
      "probability cutoff 0.401")
  } else {
    salinity_predictors <- x[[selected]]
    # Reuse the already verified Landsat 8 predictions from the earlier run.
    output_stem <- paste0("jagatsinghpur_", year)
    source_label <- paste0(
      "Landsat 8 Collection 2 SR; frozen India stack; probability cutoff 0.401")
  }

  # REVIEWER 2: retain probabilities as a separate audit raster. Classification
  # is performed only with the frozen training-OOF cutoff.
  probability_file <- file.path(
    OUTPUT, paste0(output_stem, "_frozen_probability.tif"))
  map_file <- file.path(
    OUTPUT, paste0(output_stem, "_revised_classification.tif"))
  if (file.exists(probability_file)) {
    # Reuse the expensive probability prediction, but always rebuild the
    # classification so revised masks are applied deterministically.
    probability <- rast(probability_file)
  } else {
    probability <- terra::predict(
      salinity_predictors, model, fun = predict_stack, na.rm = TRUE,
      filename = probability_file, overwrite = TRUE,
      wopt = list(datatype = "FLT4S", gdal = c("COMPRESS=DEFLATE"))
    )
  }
  # Use exact layer-name indexing. terra's $ accessor may partially match and
  # return the full multiband stack, which corrupts masking and area totals.
  landcover <- x[["landcover_class"]]
  permanent <- x[["permanent_water"]]
  eligible <- permanent == 0 & landcover != 2
  saline <- ifel(probability >= probability_cutoff, 1, 0)
  saline <- mask(saline, eligible, maskvalues = 0)
  combined <- ifel(landcover == 2, 2, saline)
  combined <- mask(combined, landcover)
  combined <- mask(combined, permanent == 0, maskvalues = 0)
  names(combined) <- "class"
  writeRaster(combined, map_file, overwrite = TRUE,
              wopt = list(datatype = "INT1U", gdal = c("COMPRESS=DEFLATE")))
  map_files <- c(map_files, map_file)
  summaries[[as.character(year)]] <- area_for(
    combined, x[["sampling_area"]],
    source_label, year)
  message("Completed historical prediction: ", year)
}

area_summary <- do.call(rbind, summaries)
area_summary$saline_percent_of_mapped <- 100 * area_summary$at_or_above_cutoff_km2 /
  area_summary$mapped_area_km2
area_summary$aquaculture_percent_of_mapped <- 100 * area_summary$active_aquaculture_km2 /
  area_summary$mapped_area_km2
write.csv(area_summary, file.path(OUTPUT, "historical_area_summary.csv"), row.names = FALSE)

# REVISION—Reviewer 2, historical reconstruction figure: standalone district
# and sampling-area PNG panels are exported by
# 26_export_historical_individual_maps.R. This analysis script therefore avoids
# recreating the superseded combined layouts and retains only the area-trend
# figure below.

district <- area_summary[area_summary$region == "District", ]
sampling <- area_summary[area_summary$region == "Sampling_area", ]
png(file.path(OUTPUT, "Figure_revised_historical_area_trends.png"),
    width = 2400, height = 1350, res = 240)
layout(matrix(c(1, 2, 3, 3), nrow = 2, byrow = TRUE),
       heights = c(4, 0.45))
par(mar = c(4.6, 4.8, 3.2, 1.2), oma = c(0, 0, 0, 0))
trend_panels <- list(
  list(district, "A  Jagatsinghpur district"),
  list(sampling, "B  Two soil-sampling grids")
)
for (z in trend_panels) {
  d <- z[[1]]
  matplot(d$year, d[, c("at_or_above_cutoff_km2", "active_aquaculture_km2")],
          type = "b", pch = c(16, 17), lty = 1, col = c("#E69F00", "#0072B2"),
          xlab = "Composite year", ylab = expression(Area~(km^2)),
          main = z[[2]], xaxt = "n", lwd = 1.8, cex = 1.05, cex.main = 1.15)
  axis(1, at = years, labels = years, las = 2, cex.axis = 0.82)
  grid(col = "grey90", lty = 1)
  box()
}
par(mar = c(0, 0, 0, 0))
plot.new()
legend("center", horiz = TRUE,
       legend = c("At/above operational cutoff", "Active/mixed aquaculture"),
       col = c("#E69F00", "#0072B2"), pch = c(16, 17),
       lty = 1, lwd = 1.8, bty = "n", cex = 1.05)
dev.off()

writeLines(capture.output(sessionInfo()), file.path(OUTPUT, "sessionInfo.txt"))
print(area_summary)
