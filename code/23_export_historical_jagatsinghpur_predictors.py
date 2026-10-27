"""Export clean historical Jagatsinghpur predictor rasters from Earth Engine."""

# REVIEWER 1, historical imagery; REVIEWER 2, comments 4, 5 and 7:
# rebuild every historical composite with the corrected QA bit mask, Collection
# 2 scaling, native 30 m projection, consistent dry-season windows, fixed LULC mask and
# exactly the five predictors used by the frozen revised salinity ensemble.

import json
from pathlib import Path

import ee

PROJECT = "ee-garimajain2002"
DRIVE_FOLDER = "CoSal_revision2_historical_sensor_specific"
SEED = 123
FOLDS = 5
YEARS = (1995, 2001, 2005, 2010, 2014, 2017, 2021, 2024)
PREDICTORS = ["Green", "SWIR2", "NDWI", "NBNIR", "NNIRSWIR1"]
L8_RAW = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
L5_RAW = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]
BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
LULC_BANDS = BANDS + ["LC_NDVI", "LC_NDWI", "LC_NDSI"]

ee.Initialize(project=PROJECT)

district = (ee.FeatureCollection("FAO/GAUL/2015/level2")
            .filter(ee.Filter.eq("ADM1_NAME", "Orissa"))
            .filter(ee.Filter.eq("ADM2_NAME", "Jagatsinghpur")))
sampling_area = ee.FeatureCollection(
    "projects/ee-garimajain2002/assets/Aquaculture_Soil_Salinity/SamplingArea"
)
landsat8_training_points = ee.FeatureCollection([
    ee.FeatureCollection("projects/ee-garimajain2002/assets/LandCoverTrainingPoints/aqua_Feb24"),
    ee.FeatureCollection("projects/ee-garimajain2002/assets/LandCoverTrainingPoints/dryaqua_Feb24"),
    ee.FeatureCollection("projects/ee-garimajain2002/assets/LandCoverTrainingPoints/other_Feb24"),
]).flatten()

# REVIEWER 1, historical land-cover masking: train a separate Landsat 5
# classifier from labels interpreted for the November 2011 Landsat 5 image.
# These assets have no class property, so assign the established coding here:
# other = 0, dry/inactive aquaculture = 1, active/mixed aquaculture = 2.
def set_class(collection, value):
    return ee.FeatureCollection(collection).map(lambda feature: feature.set("class", value))


landsat5_training_points = (set_class(
    "projects/ee-garimajain2002/assets/LandCoverTrainingPoints/other_Dec2011", 0)
    .merge(set_class(
        "projects/ee-garimajain2002/assets/LandCoverTrainingPoints/dryAqua_Dec2011", 1))
    .merge(set_class(
        "projects/ee-garimajain2002/assets/LandCoverTrainingPoints/aqua_Dec2011", 2)))


def qa_mask(image):
    qa = image.select("QA_PIXEL")
    clear = qa.bitwiseAnd(1 << 0).eq(0)
    for bit in (1, 2, 3, 4):
        clear = clear.And(qa.bitwiseAnd(1 << bit).eq(0))
    return image.updateMask(clear).updateMask(image.select("QA_RADSAT").eq(0))


def prepare_l8(image):
    sr = image.select(L8_RAW, BANDS).multiply(0.0000275).add(-0.2)
    return sr.copyProperties(image, image.propertyNames())


def prepare_l5(image):
    sr = image.select(L5_RAW, BANDS).multiply(0.0000275).add(-0.2)
    # Roy et al. (2016), Table 2, ETM+/TM-to-OLI OLS transformation. The
    # coefficients are applied after Collection 2 surface-reflectance scaling.
    slopes = ee.Image.constant([0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071])
    intercepts = ee.Image.constant([0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172])
    harmonized = sr.multiply(slopes).add(intercepts).rename(BANDS)
    return harmonized.copyProperties(image, image.propertyNames())


def collection_for_year(year):
    # REVIEWER 1: February 2001 has no intersecting Landsat 5 scene. Historical
    # reconstructions therefore use the same preceding-December-to-9-March dry
    # season. The field-aligned 2024 model composite remains 1 February–9 March.
    start = "2024-02-01" if year == 2024 else f"{year - 1}-12-01"
    end = f"{year}-03-10"
    if year <= 2010:
        collection_id, raw, prep = "LANDSAT/LT05/C02/T1_L2", L5_RAW, prepare_l5
    else:
        collection_id, raw, prep = "LANDSAT/LC08/C02/T1_L2", L8_RAW, prepare_l8
    collection = (ee.ImageCollection(collection_id).filterBounds(district.geometry())
                  .filterDate(start, end)
                  .select(["QA_PIXEL", "QA_RADSAT"] + raw)
                  .map(qa_mask).map(prep))
    return collection, start, end


def geomedian(collection, region=None):
    if region is None:
        region = district.geometry()
    projection = ee.Image(collection.first()).select("Blue").projection()
    return (collection.reduce(ee.Reducer.geometricMedian(6)).rename(BANDS)
            .setDefaultProjection(projection).clip(region))


def add_indices(image):
    return image.addBands([
        image.normalizedDifference(["NIR", "Red"]).rename("LC_NDVI"),
        image.normalizedDifference(["NIR", "SWIR1"]).rename("LC_NDWI"),
        image.normalizedDifference(["SWIR1", "SWIR2"]).rename("LC_NDSI"),
    ])


def training_sample(image, points):
    training_image = add_indices(image)
    projection = training_image.select("Blue").projection()
    coordinates = ee.Image.pixelCoordinates(projection).rename(
        ["pixel_x", "pixel_y"])
    sampled = ee.Image.cat([
        training_image.select(LULC_BANDS), coordinates
    ]).sampleRegions(
        collection=points, properties=["class"], scale=30,
        projection=projection, geometries=False, tileScale=4)

    def identify_pixel(feature):
        pixel_id = ee.Number(feature.get("pixel_x")).format("%.0f").cat(
            "_").cat(ee.Number(feature.get("pixel_y")).format("%.0f"))
        return feature.set("pixel_id", pixel_id)

    def assign_fold(feature):
        fold = ee.Number(feature.get("pixel_random")).multiply(
            FOLDS).floor().toInt()
        return feature.set("cv_fold", fold)

    return (sampled.map(identify_pixel)
            .randomColumn("pixel_random", SEED, "uniform", ["pixel_id"])
            .map(assign_fold))


def train_classifier(data):
    return ee.Classifier.smileRandomForest(
        numberOfTrees=65, seed=SEED
    ).train(data, "class", LULC_BANDS)


def validate_classifier(data, sensor_name):
    predictions = ee.FeatureCollection([])
    for fold in range(FOLDS):
        classifier = ee.Classifier.smileRandomForest(
            numberOfTrees=65, seed=SEED + fold
        ).train(data.filter(ee.Filter.neq("cv_fold", fold)),
                "class", LULC_BANDS)
        predictions = predictions.merge(
            data.filter(ee.Filter.eq("cv_fold", fold)).classify(classifier))
    matrix = predictions.errorMatrix("class", "classification", [0, 1, 2])
    metrics = {
        "sensor": sensor_name,
        "observations": predictions.size().getInfo(),
        "unique_30m_pixels": predictions.aggregate_count_distinct(
            "pixel_id").getInfo(),
        "fold_counts": predictions.aggregate_histogram("cv_fold").getInfo(),
        "confusion_matrix": matrix.getInfo(),
        "overall_accuracy": matrix.accuracy().getInfo(),
        "kappa": matrix.kappa().getInfo(),
        "producer_accuracy": matrix.producersAccuracy().getInfo(),
        "consumer_accuracy": matrix.consumersAccuracy().getInfo(),
    }
    print(sensor_name, "grouped OOF validation:", metrics, flush=True)
    return metrics


# Landsat 8 classifier: retain the exact applied February 2024 model.
landsat8_training_collection, _, _ = collection_for_year(2024)
landsat8_training_composite = geomedian(landsat8_training_collection)
landsat8_training_data = training_sample(
    landsat8_training_composite, landsat8_training_points)
landsat8_lulc_classifier = train_classifier(landsat8_training_data)

# Landsat 5 classifier: the user confirmed that the Dec2011-named reference
# points were interpreted for November 2011 Landsat 5 imagery. Train from the
# available 4 November 2011 scene over the reference-point area, using the same
# QA, scaling and harmonisation applied to all Landsat 5 historical composites.
landsat5_training_collection = (
    ee.ImageCollection("LANDSAT/LT05/C02/T1_L2")
    .filterBounds(landsat5_training_points.geometry())
    .filterDate("2011-11-01", "2011-12-01")
    .select(["QA_PIXEL", "QA_RADSAT"] + L5_RAW)
    .map(qa_mask).map(prepare_l5))
landsat5_training_region = landsat5_training_points.geometry().bounds().buffer(1000)
landsat5_training_composite = geomedian(
    landsat5_training_collection, landsat5_training_region)
landsat5_training_data = training_sample(
    landsat5_training_composite, landsat5_training_points)
landsat5_lulc_classifier = train_classifier(landsat5_training_data)

print("Landsat 5 November 2011 scenes:",
      landsat5_training_collection.size().getInfo(), flush=True)
print("Landsat 5 reference points sampled:",
      landsat5_training_data.size().getInfo(), flush=True)
print("Landsat 5 sampled class counts:",
      landsat5_training_data.aggregate_histogram("class").getInfo(), flush=True)
print("Landsat 8 reference points sampled:",
      landsat8_training_data.size().getInfo(), flush=True)
print("Landsat 8 sampled class counts:",
      landsat8_training_data.aggregate_histogram("class").getInfo(), flush=True)

# REVIEWER 1: report the historical Landsat 5 mask accuracy separately rather
# than borrowing the 2024 Landsat 8 classifier's validation statistics.
validation_results = [
    validate_classifier(landsat5_training_data, "Landsat 5 (November 2011)"),
    validate_classifier(landsat8_training_data, "Landsat 8 (February 2024)"),
]
validation_output = Path(
    "outputs/revision2_supplement/Supp_03/historical_sensor_lulc_validation.json")
validation_output.parent.mkdir(parents=True, exist_ok=True)
with validation_output.open("w", encoding="utf-8") as handle:
    json.dump(validation_results, handle, indent=2)

permanent_water = (ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
                   .select("occurrence").gt(90).unmask(0)
                   .rename("permanent_water"))
sampling_flag = ee.Image(0).byte().paint(sampling_area, 1).rename("sampling_area")

tasks = []
for year in YEARS:
    collection, start, end = collection_for_year(year)
    scene_count = collection.size().getInfo()
    if scene_count == 0:
        raise RuntimeError(f"No eligible Landsat scenes for {year}")
    composite = geomedian(collection)
    # REVIEWER 1: do not transfer the Landsat 8 land-cover classifier back to
    # Landsat 5. Each sensor family uses its independently trained mask model.
    lulc_classifier = (landsat5_lulc_classifier if year <= 2010
                       else landsat8_lulc_classifier)
    lulc = add_indices(composite).select(LULC_BANDS).classify(
        lulc_classifier).rename("landcover_class")

    # Calculate only predictors required by the frozen 1,900 µS/cm model.
    ndwi = composite.normalizedDifference(["Green", "NIR"]).rename("NDWI")
    nbnir = composite.normalizedDifference(["Blue", "NIR"]).rename("NBNIR")
    nnirswir1 = composite.normalizedDifference(["NIR", "SWIR1"]).rename("NNIRSWIR1")
    predictors = ee.Image.cat([
        composite.select("Green"), composite.select("SWIR2"),
        ndwi, nbnir, nnirswir1,
        lulc, permanent_water, sampling_flag
    ]).clip(district.geometry())

    # Preserve audit bands rather than masking them out here. The R prediction
    # script applies permanent_water == 0 and landcover_class != 2 explicitly.
    description = f"jagatsinghpur_{year}_revision2_sensor_specific_predictors"
    task = ee.batch.Export.image.toDrive(
        image=predictors.toFloat(), description=description,
        folder=DRIVE_FOLDER, fileNamePrefix=description,
        region=district.geometry(), scale=30, maxPixels=1e13,
        fileFormat="GeoTIFF", formatOptions={"cloudOptimized": True})
    task.start()
    tasks.append(task)
    print(year, "window", start, end, "scenes", scene_count,
          "task", task.status(), flush=True)

print("Started", len(tasks), "historical raster exports.", flush=True)
