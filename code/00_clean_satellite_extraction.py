# %% [markdown]
# Clean Landsat extraction for CoSal-SA
#
# REVIEWER 2, comments 1-4: this notebook-style Python script rebuilds the
# six-band Landsat extraction consistently for India and Bangladesh. It creates
# a parallel revised dataset and does not overwrite the historical inputs.
# In doing so, it also accounts for some minor errors in the previous script including cloud cover (4 and not 5)

# %%
# Run once in the Jupyter environment if the packages are unavailable:
# %pip install earthengine-api pandas

import ee
import numpy as np
import pandas as pd
from pathlib import Path


# %% [markdown]
# 1. Configuration

# %%
# REVIEWER 2, comment 4: keep all asset names, dates, scale and seed together so
# the extraction can be reproduced without editing functions below.
EE_PROJECT = "ee-garimajain2002"
# REVIEWER 2, comment 4: use a new output folder so the corrected full-extent
# Bangladesh exports cannot be confused with the incomplete old-boundary run.
# REVIEWER 2, comment 4: version 5 also forces the point-level audit and SR
# extraction onto the same Landsat grid. Keep it separate from earlier runs.
DRIVE_FOLDER = "CoSal_clean_extraction_v5"
ANALYSIS_SEED = 123
LANDSAT_SCALE_METRES = 30
LULC_CV_FOLDS = 5

INDIA_BOUNDARY_ASSET = (
    "projects/ee-garimajain2002/assets/Aquaculture_Soil_Salinity/SamplingArea"
)
BANGLADESH_BOUNDARY_ASSET = (
    "projects/ee-garimajain2002/assets/Aquaculture_Soil_Salinity/Bangladesh_Area"
)

# REVIEWER 2, comments 3-4: the 113 original Indian soil points retain Name,
# EC and Grid_Cell_ID so exclusions and spatial groups remain auditable.
INDIA_SOIL_POINTS_ASSET = (
    "projects/ee-garimajain2002/assets/Aquaculture_Soil_Salinity/"
    "india_2024_points_for_gee"
)

# REVIEWER 2, comments 1-2: upload the two cleaned CSV files in
# data/clean_extraction/points and insert their Earth Engine asset IDs here.
BANGLADESH_2024_POINTS_ASSET = (
    "projects/ee-garimajain2002/assets/Aquaculture_Soil_Salinity/"
    "bangladesh_2024_points_for_gee"
)
BANGLADESH_2025_POINTS_ASSET = (
    "projects/ee-garimajain2002/assets/Aquaculture_Soil_Salinity/"
    "bangladesh_2025_points_for_gee"
)

AQUACULTURE_TRAINING_ASSET = (
    "projects/ee-garimajain2002/assets/LandCoverTrainingPoints/aqua_Feb24"
)
DRY_AQUACULTURE_TRAINING_ASSET = (
    "projects/ee-garimajain2002/assets/LandCoverTrainingPoints/dryaqua_Feb24"
)
OTHER_LAND_TRAINING_ASSET = (
    "projects/ee-garimajain2002/assets/LandCoverTrainingPoints/other_Feb24"
)

# REVIEWER 2, comments 4-5: fixed windows follow the field campaigns and must
# not be changed after looking at model performance. Earth Engine end dates are
# exclusive. Image counts are printed below for the cloud-coverage audit.
DATE_WINDOWS = {
    # REVIEWER 2, comments 4-5: include the complete India field campaign
    # through 9 March while limiting later flooded-rice conditions.
    "india_2024": ("2024-02-01", "2024-03-10"),
    "bangladesh_2024": ("2024-02-01", "2024-04-01"),
    "bangladesh_2025": ("2025-03-01", "2025-05-01"),
}

SR_BANDS = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
LANDSAT_SR_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
LULC_BANDS = SR_BANDS + ["LC_NDVI", "LC_NDWI", "LC_NDSI"]


# %% [markdown]
# 2. Authenticate and load assets

# %%
# Run ee.Authenticate() only when Jupyter asks for authentication.
# ee.Authenticate()
ee.Initialize(project=EE_PROJECT)

india_boundary = ee.FeatureCollection(INDIA_BOUNDARY_ASSET)
bangladesh_boundary = ee.FeatureCollection(BANGLADESH_BOUNDARY_ASSET)

india_points = ee.FeatureCollection(INDIA_SOIL_POINTS_ASSET)
bangladesh_2024_points = ee.FeatureCollection(BANGLADESH_2024_POINTS_ASSET)
bangladesh_2025_points = ee.FeatureCollection(BANGLADESH_2025_POINTS_ASSET)

aqua_training = ee.FeatureCollection(AQUACULTURE_TRAINING_ASSET)
dry_aqua_training = ee.FeatureCollection(DRY_AQUACULTURE_TRAINING_ASSET)
other_training = ee.FeatureCollection(OTHER_LAND_TRAINING_ASSET)
landcover_training_points = ee.FeatureCollection(
    [aqua_training, dry_aqua_training, other_training]
).flatten()

# REVIEWER 2, comment 4: the historical BangArea contains only 5 of the 2024
# points and 7 of the 2025 points. Define the revised Bangladesh extraction
# extent from all new external-validation locations, with a 1 km edge buffer.
all_bangladesh_points = bangladesh_2024_points.merge(bangladesh_2025_points)
new_bangladesh_region = all_bangladesh_points.geometry().bounds().buffer(1000)

# REVIEWER 2, comment 4: confirm that the uploaded analysis version contains
# the expected 113, 162 and 187 samples before creating any composites/exports.
print("India uploaded points:", india_points.size().getInfo())
print("Bangladesh 2024 uploaded points:", bangladesh_2024_points.size().getInfo())
print("Bangladesh 2025 uploaded points:", bangladesh_2025_points.size().getInfo())


# %% [markdown]
# 3. Landsat preparation

# %%
# REVIEWER 2, comments 4-5: QA_PIXEL bit 4 is cloud shadow. The earlier script
# used bit 5, which is snow. QA_RADSAT removes radiometrically saturated pixels.
def mask_landsat(image):
    qa = image.select("QA_PIXEL")
    clear = (
        qa.bitwiseAnd(1 << 0).eq(0)
        .And(qa.bitwiseAnd(1 << 1).eq(0))
        .And(qa.bitwiseAnd(1 << 2).eq(0))
        .And(qa.bitwiseAnd(1 << 3).eq(0))
        .And(qa.bitwiseAnd(1 << 4).eq(0))
    )
    not_saturated = image.select("QA_RADSAT").eq(0)
    return image.updateMask(clear).updateMask(not_saturated)


# REVIEWER 2, comment 4: apply Collection 2 scaling to the six SR bands before
# compositing. Index bands are never multiplied by the SR scale or offset.
def scale_surface_reflectance(image):
    reflectance = image.select(LANDSAT_SR_BANDS, SR_BANDS)
    reflectance = reflectance.multiply(0.0000275).add(-0.2)
    return reflectance.copyProperties(image, image.propertyNames())


def make_geomedian(region, start_date, end_date, label):
    collection = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .select(["QA_PIXEL", "QA_RADSAT"] + LANDSAT_SR_BANDS)
        .map(mask_landsat)
        .map(scale_surface_reflectance)
    )

    # REVIEWER 2, comments 4-5: retain image counts for reporting cloud-limited
    # availability and the exact temporal support of each composite.
    print(label, "Landsat scenes:", collection.size().getInfo())

    # REVIEWER 2, comment 4: reducers otherwise give the composite a coarse
    # default geographic projection. Restore the first Landsat scene's native
    # 30 m projection before classification, validation and point extraction.
    landsat_projection = ee.Image(collection.first()).select("BLUE").projection()

    return (
        collection.reduce(ee.Reducer.geometricMedian(6))
        .rename(SR_BANDS)
        .setDefaultProjection(landsat_projection)
        .clip(region)
    )


# REVIEWER 2, comment 4: these three indices are used only by the transferable
# land-cover mask. The salinity predictors are calculated later from exported SR.
def add_landcover_indices(image):
    ndvi = image.normalizedDifference(["NIR", "RED"]).rename("LC_NDVI")
    ndwi = image.normalizedDifference(["NIR", "SWIR1"]).rename("LC_NDWI")
    ndsi = image.normalizedDifference(["SWIR1", "SWIR2"]).rename("LC_NDSI")
    return image.addBands([ndvi, ndwi, ndsi])


india_composite = make_geomedian(
    india_boundary.geometry(), *DATE_WINDOWS["india_2024"], "India 2024"
)
bangladesh_2024_composite = make_geomedian(
    new_bangladesh_region,
    *DATE_WINDOWS["bangladesh_2024"],
    "Bangladesh 2024",
)
bangladesh_2025_composite = make_geomedian(
    new_bangladesh_region,
    *DATE_WINDOWS["bangladesh_2025"],
    "Bangladesh 2025",
)


# %% [markdown]
# 4. Train the aquaculture mask once in India and transfer it to Bangladesh

# %%
# REVIEWER 2, comment 4: the land-cover classifier is used only as a mask. It is
# trained once from the existing three-class India reference points.
india_landcover_image = add_landcover_indices(india_composite)
# REVIEWER 2, comment 4: attach Landsat pixel coordinates before sampling so a
# reproducible pixel identifier can be used for grouped validation below.
india_projection = india_landcover_image.select("BLUE").projection()
pixel_coordinates = ee.Image.pixelCoordinates(india_projection).rename(
    ["pixel_x", "pixel_y"]
)
landcover_training_image = ee.Image.cat(
    [india_landcover_image.select(LULC_BANDS), pixel_coordinates]
)
landcover_training_data = landcover_training_image.sampleRegions(
    collection=landcover_training_points,
    properties=["class"],
    scale=LANDSAT_SCALE_METRES,
    geometries=True,
    tileScale=4,
)


def add_pixel_id(feature):
    pixel_id = (
        ee.Number(feature.get("pixel_x"))
        .format("%.0f")
        .cat("_")
        .cat(ee.Number(feature.get("pixel_y")).format("%.0f"))
    )
    return feature.set("pixel_id", pixel_id)


def add_cv_fold(feature):
    fold = (
        ee.Number(feature.get("pixel_random"))
        .multiply(LULC_CV_FOLDS)
        .floor()
        .toInt()
    )
    return feature.set("cv_fold", fold)


# REVIEWER 2, comment 4: create one seeded random value per pixel_id. Earth
# Engine's rowKeys argument gives duplicate observations from the same 30 m
# pixel the same value and therefore the same validation fold.
landcover_training_data = (
    landcover_training_data.map(add_pixel_id)
    .randomColumn(
        columnName="pixel_random",
        seed=ANALYSIS_SEED,
        distribution="uniform",
        rowKeys=["pixel_id"],
    )
    .map(add_cv_fold)
)

# REVIEWER 2, comment 4: report the reference-data audit before fitting. The
# difference between observations and unique pixels identifies duplicated 30 m
# sampling units; extra pixel-class pairs flag conflicting labels within a pixel.
lulc_unique_pixels = landcover_training_data.distinct(["pixel_id"])
lulc_pixel_class_pairs = landcover_training_data.distinct(["pixel_id", "class"])
print("LULC reference observations:", landcover_training_data.size().getInfo())
print("LULC reference class counts:", landcover_training_data.aggregate_histogram("class").getInfo())
print("LULC unique 30 m pixels:", lulc_unique_pixels.size().getInfo())
print(
    "LULC duplicate observations within pixels:",
    landcover_training_data.size().subtract(lulc_unique_pixels.size()).getInfo(),
)
print(
    "LULC extra pixel-class pairs (0 means no conflicting labels):",
    lulc_pixel_class_pairs.size().subtract(lulc_unique_pixels.size()).getInfo(),
)
lulc_fold_counts = landcover_training_data.aggregate_histogram("cv_fold").getInfo()
print("LULC fold counts:", lulc_fold_counts)
lulc_available_folds = sorted(int(value) for value in lulc_fold_counts)
if len(lulc_available_folds) < 2:
    raise ValueError("LULC validation requires at least two non-empty folds")

landcover_classifier = ee.Classifier.smileRandomForest(
    numberOfTrees=65,
    seed=ANALYSIS_SEED,
).train(
    features=landcover_training_data,
    classProperty="class",
    inputProperties=LULC_BANDS,
)

# REVIEWER 2, comment 4: replace the former unseeded 80:20 accuracy estimate
# with pooled out-of-fold predictions. Every reference observation is tested
# once, while identical Landsat pixels always remain in the same fold.
lulc_oof_predictions = ee.FeatureCollection([])
for fold_number in lulc_available_folds:
    lulc_fold_training = landcover_training_data.filter(
        ee.Filter.neq("cv_fold", fold_number)
    )
    lulc_fold_testing = landcover_training_data.filter(
        ee.Filter.eq("cv_fold", fold_number)
    )
    lulc_fold_classifier = ee.Classifier.smileRandomForest(
        numberOfTrees=65,
        seed=ANALYSIS_SEED + fold_number,
    ).train(
        features=lulc_fold_training,
        classProperty="class",
        inputProperties=LULC_BANDS,
    )
    lulc_oof_predictions = lulc_oof_predictions.merge(
        lulc_fold_testing.classify(lulc_fold_classifier)
    )

lulc_confusion_matrix = lulc_oof_predictions.errorMatrix(
    "class", "classification", [0, 1, 2]
)
print("Corrected LULC validation observations:", lulc_oof_predictions.size().getInfo())
print("Corrected LULC confusion matrix:", lulc_confusion_matrix.getInfo())
print("Corrected LULC overall accuracy:", lulc_confusion_matrix.accuracy().getInfo())
print("Corrected LULC kappa:", lulc_confusion_matrix.kappa().getInfo())
print("Corrected LULC producers accuracy:", lulc_confusion_matrix.producersAccuracy().getInfo())
print("Corrected LULC consumers accuracy:", lulc_confusion_matrix.consumersAccuracy().getInfo())

lulc_validation_task = ee.batch.Export.table.toDrive(
    collection=lulc_oof_predictions,
    description="india_lulc_grouped_oof_validation",
    folder=DRIVE_FOLDER,
    fileNamePrefix="india_lulc_grouped_oof_validation",
    fileFormat="CSV",
)
lulc_validation_task.start()
print(lulc_validation_task.status())


def classify_landcover(composite):
    return add_landcover_indices(composite).select(LULC_BANDS).classify(
        landcover_classifier
    )


india_landcover = classify_landcover(india_composite)
bangladesh_2024_landcover = classify_landcover(bangladesh_2024_composite)
bangladesh_2025_landcover = classify_landcover(bangladesh_2025_composite)


# %% [markdown]
# 5. Permanent-water and active-aquaculture masks

# %%
# REVIEWER 2, comments 1 and 4: reproduce the documented exclusion rules. JRC
# occurrence above 90% is permanent water; land-cover class 2 is active/mixed
# aquaculture. Class 1 (dry aquaculture) remains eligible.
permanent_water = (
    ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    .select("occurrence")
    .gt(90)
    .unmask(0)
    .rename("permanent_water")
)


def apply_analysis_mask(composite, landcover):
    return composite.updateMask(permanent_water.eq(0)).updateMask(landcover.neq(2))


# %% [markdown]
# 6. Export point-level audit tables and six-band reflectance

# %%
# REVIEWER 2, comment 4: an audit table is exported for every original point so
# exclusions can be attributed to permanent water, active aquaculture or lack of
# a valid cloud-free Landsat value. sampleRegions otherwise drops masked points
# without retaining their identities.
def export_point_dataset(
    label,
    points,
    properties,
    composite,
    landcover,
):
    # REVIEWER 2, comment 4: use exactly the same native Landsat projection for
    # the audit and extracted SR tables. Without this argument, the audit image
    # inherits the permanent-water grid and can disagree at boundary pixels.
    sampling_projection = composite.select("BLUE").projection()
    valid_sr = composite.select("BLUE").mask().unmask(0).rename("valid_sr")
    audit_image = ee.Image.cat(
        [
            permanent_water,
            landcover.unmask(-99).rename("landcover_class"),
            valid_sr,
        ]
    ).toInt()

    audit = audit_image.sampleRegions(
        collection=points,
        properties=properties,
        scale=LANDSAT_SCALE_METRES,
        projection=sampling_projection,
        geometries=True,
        tileScale=4,
    )

    eligible_composite = apply_analysis_mask(composite, landcover)
    extracted = eligible_composite.select(SR_BANDS).sampleRegions(
        collection=points,
        properties=properties,
        scale=LANDSAT_SCALE_METRES,
        projection=sampling_projection,
        geometries=True,
        tileScale=4,
    )

    print(label, "original points:", points.size().getInfo())
    print(label, "points with eligible SR:", extracted.size().getInfo())

    audit_task = ee.batch.Export.table.toDrive(
        collection=audit,
        description=f"{label}_mask_audit",
        folder=DRIVE_FOLDER,
        fileNamePrefix=f"{label}_mask_audit",
        fileFormat="CSV",
    )
    sr_task = ee.batch.Export.table.toDrive(
        collection=extracted,
        description=f"{label}_landsat_sr",
        folder=DRIVE_FOLDER,
        fileNamePrefix=f"{label}_landsat_sr",
        fileFormat="CSV",
    )

    audit_task.start()
    sr_task.start()
    return audit_task, sr_task


india_tasks = export_point_dataset(
    label="india_2024",
    points=india_points,
    properties=["Name", "EC", "Grid_Cell_ID", "Land_cover"],
    composite=india_composite,
    landcover=india_landcover,
)

bangladesh_2024_tasks = export_point_dataset(
    label="bangladesh_2024",
    points=bangladesh_2024_points,
    properties=["sample_id", "EC1_5_dS_m", "collection_date"],
    composite=bangladesh_2024_composite,
    landcover=bangladesh_2024_landcover,
)

bangladesh_2025_tasks = export_point_dataset(
    label="bangladesh_2025",
    points=bangladesh_2025_points,
    properties=["sample_id", "EC1_5_dS_m", "collection_date"],
    composite=bangladesh_2025_composite,
    landcover=bangladesh_2025_landcover,
)


# %% [markdown]
# 7. Check export status

# %%
for dataset_tasks in [india_tasks, bangladesh_2024_tasks, bangladesh_2025_tasks]:
    for task in dataset_tasks:
        print(task.status())


# %% [markdown]
# 8. Calculate the 28 salinity predictors after downloading the SR CSVs
#
# Put the three `*_landsat_sr.csv` exports in
# `data/clean_extraction/gee_exports/`, then run this section locally.

# %%
# REVIEWER 2, comments 2 and 4: all locations use one function and the historical
# predictor definitions required by the existing model. The historical variable
# named NDVI is Red-vs-Green; it is preserved here for model compatibility.
def safe_ratio(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=float),
        where=denominator != 0,
    )


def add_cosal_predictors(data):
    data = data.copy()
    blue = data["BLUE"].to_numpy(dtype=float)
    green = data["GREEN"].to_numpy(dtype=float)
    red = data["RED"].to_numpy(dtype=float)
    nir = data["NIR"].to_numpy(dtype=float)
    swir1 = data["SWIR1"].to_numpy(dtype=float)
    swir2 = data["SWIR2"].to_numpy(dtype=float)

    data["NBR"] = safe_ratio(blue - red, blue + red)
    data["NBG"] = safe_ratio(blue - green, blue + green)
    data["NBNIR"] = safe_ratio(blue - nir, blue + nir)
    data["NBSWIR1"] = safe_ratio(blue - swir1, blue + swir1)
    data["NBSWIR2"] = safe_ratio(blue - swir2, blue + swir2)
    data["NDVI"] = safe_ratio(red - green, red + green)
    data["NDSI2"] = safe_ratio(red - nir, red + nir)
    data["NRSWIR1"] = safe_ratio(red - swir1, red + swir1)
    data["NRSWIR2"] = safe_ratio(red - swir2, red + swir2)
    data["NDWI"] = safe_ratio(green - nir, green + nir)
    data["NGSWIR1"] = safe_ratio(green - swir1, green + swir1)
    data["NGSWIR2"] = safe_ratio(green - swir2, green + swir2)
    data["NNIRSWIR1"] = safe_ratio(nir - swir1, nir + swir1)
    data["NNIRSWIR2"] = safe_ratio(nir - swir2, nir + swir2)
    data["NDSI1"] = safe_ratio(swir1 - swir2, swir1 + swir2)
    data["SI1"] = np.sqrt(green**2 + red**2)
    data["SI2"] = np.sqrt(green * red)
    data["SI3"] = np.sqrt(blue * red)
    data["SI4"] = safe_ratio(red * nir, green)
    data["SI5"] = safe_ratio(blue, red)
    data["SAVI"] = (1.5 * nir) - (0.5 * red) + nir + red
    data["VSSI"] = (2 * green) - 5 * (red + nir)
    return data


# REVIEWER 2, comment 4: read the completed version-4 exports from their actual
# download location. This section is local and does not contact Earth Engine.
# REVIEWER 2, comment 4: use v5 after downloading the grid-consistent files.
GEE_EXPORT_FOLDER = Path("gee/CoSal_clean_extraction_v5")
# REVISION (Reviewer 2): keep the grid-consistent v5 predictors separate from
# earlier extraction runs so that the analysis version is explicit and auditable.
MODEL_INPUT_FOLDER = Path("data/clean_extraction/model_inputs_v5")
MODEL_INPUT_FOLDER.mkdir(parents=True, exist_ok=True)

for input_file in [
    GEE_EXPORT_FOLDER / "india_2024_landsat_sr.csv",
    GEE_EXPORT_FOLDER / "bangladesh_2024_landsat_sr.csv",
    GEE_EXPORT_FOLDER / "bangladesh_2025_landsat_sr.csv",
]:
    if input_file.exists():
        output = add_cosal_predictors(pd.read_csv(input_file))
        output_file = MODEL_INPUT_FOLDER / input_file.name.replace(
            "_landsat_sr.csv", "_model_input.csv"
        )
        output.to_csv(output_file, index=False)
        print("Wrote", output_file, "with", len(output), "observations")
