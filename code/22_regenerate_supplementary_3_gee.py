"""Regenerate Supplementary 3 LULC validation and reducer sensitivity."""

# REVIEWER 1, Supplementary 3; REVIEWER 2, comments 4 and 7: every comparison
# uses the same 876 reference points, native 30 m pixels and seeded folds.

from pathlib import Path
import json
import ee
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "revision2_supplement" / "Supp_03"
OUT.mkdir(parents=True, exist_ok=True)
PROJECT = "ee-garimajain2002"
SEED = 123
FOLDS = 5
BANDS = ["BLUE", "GREEN", "RED", "NIR", "SWIR1", "SWIR2"]
RAW_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]
PREDICTORS = BANDS + ["LC_NDVI", "LC_NDWI", "LC_NDSI"]

ee.Initialize(project=PROJECT)
region = ee.FeatureCollection(
    "projects/ee-garimajain2002/assets/Aquaculture_Soil_Salinity/SamplingArea"
).geometry()
training_points = ee.FeatureCollection([
    ee.FeatureCollection("projects/ee-garimajain2002/assets/LandCoverTrainingPoints/aqua_Feb24"),
    ee.FeatureCollection("projects/ee-garimajain2002/assets/LandCoverTrainingPoints/dryaqua_Feb24"),
    ee.FeatureCollection("projects/ee-garimajain2002/assets/LandCoverTrainingPoints/other_Feb24"),
]).flatten()


def mask(image):
    qa = image.select("QA_PIXEL")
    clear = qa.bitwiseAnd(1).eq(0)
    for bit in (1, 2, 3, 4):
        clear = clear.And(qa.bitwiseAnd(1 << bit).eq(0))
    return image.updateMask(clear).updateMask(image.select("QA_RADSAT").eq(0))


def scale(image):
    return image.select(RAW_BANDS, BANDS).multiply(0.0000275).add(-0.2)


collection = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
              .filterBounds(region).filterDate("2024-02-01", "2024-03-10")
              .select(["QA_PIXEL", "QA_RADSAT"] + RAW_BANDS)
              .map(mask).map(scale))
projection = ee.Image(collection.first()).select("BLUE").projection()


def composite(kind):
    if kind == "geometric_median":
        image = collection.reduce(ee.Reducer.geometricMedian(6)).rename(BANDS)
    elif kind == "median":
        image = collection.median().rename(BANDS)
    elif kind == "percentile_30":
        image = collection.reduce(ee.Reducer.percentile([30])).rename(BANDS)
    elif kind == "mean":
        image = collection.mean().rename(BANDS)
    else:
        raise ValueError(kind)
    return image.setDefaultProjection(projection).clip(region)


def add_indices(image):
    return image.addBands([
        image.normalizedDifference(["NIR", "RED"]).rename("LC_NDVI"),
        image.normalizedDifference(["NIR", "SWIR1"]).rename("LC_NDWI"),
        image.normalizedDifference(["SWIR1", "SWIR2"]).rename("LC_NDSI"),
    ])


def prepare(image):
    coords = ee.Image.pixelCoordinates(projection).rename(["pixel_x", "pixel_y"])
    sampled = ee.Image.cat([add_indices(image).select(PREDICTORS), coords]).sampleRegions(
        collection=training_points, properties=["class"], scale=30,
        projection=projection, geometries=False, tileScale=4)

    def identify(f):
        pid = ee.Number(f.get("pixel_x")).format("%.0f").cat("_").cat(
            ee.Number(f.get("pixel_y")).format("%.0f"))
        return f.set("pixel_id", pid)

    def fold(f):
        return f.set("cv_fold", ee.Number(f.get("pixel_random")).multiply(FOLDS).floor().toInt())

    return (sampled.map(identify)
            .randomColumn("pixel_random", SEED, "uniform", ["pixel_id"])
            .map(fold))


def validate(data, trees=65, variables_per_split=None):
    predictions = ee.FeatureCollection([])
    for fold in range(FOLDS):
        kwargs = {"numberOfTrees": trees, "seed": SEED + fold}
        if variables_per_split is not None:
            kwargs["variablesPerSplit"] = variables_per_split
        classifier = ee.Classifier.smileRandomForest(**kwargs).train(
            data.filter(ee.Filter.neq("cv_fold", fold)), "class", PREDICTORS)
        predictions = predictions.merge(
            data.filter(ee.Filter.eq("cv_fold", fold)).classify(classifier))
    matrix = predictions.errorMatrix("class", "classification", [0, 1, 2])
    return {
        "n": predictions.size().getInfo(),
        "confusion_matrix": matrix.getInfo(),
        "accuracy": matrix.accuracy().getInfo(),
        "kappa": matrix.kappa().getInfo(),
        "producer_accuracy": matrix.producersAccuracy().getInfo(),
        "consumer_accuracy": matrix.consumersAccuracy().getInfo(),
    }


reducer_results = []
geomedian_data = None
for reducer in ("geometric_median", "median", "percentile_30", "mean"):
    data = prepare(composite(reducer))
    if reducer == "geometric_median":
        geomedian_data = data
    result = validate(data)
    reducer_results.append({"reducer": reducer, **result})
    print(reducer, result)

with open(OUT / "reducer_validation_details.json", "w", encoding="utf-8") as handle:
    json.dump(reducer_results, handle, indent=2)
pd.DataFrame([{k: v for k, v in row.items() if not isinstance(v, list)}
              for row in reducer_results]).to_csv(
    OUT / "reducer_accuracy_comparison.csv", index=False)

# Hyperparameter sensitivity is reported rather than silently optimizing the
# mask after inspecting its exclusions. The applied mask remains 65 trees with
# Earth Engine's default sqrt(p) variables per split (three of nine predictors).
tuning = []
for trees in (20, 40, 65, 100, 150):
    for mtry in (2, 3, 4, 5):
        result = validate(geomedian_data, trees=trees, variables_per_split=mtry)
        tuning.append({"trees": trees, "variables_per_split": mtry,
                       "accuracy": result["accuracy"], "kappa": result["kappa"]})
        print("tuning", trees, mtry, result["accuracy"], result["kappa"])
pd.DataFrame(tuning).to_csv(OUT / "random_forest_hyperparameter_sensitivity.csv",
                            index=False)

applied = next(x for x in reducer_results if x["reducer"] == "geometric_median")
class_rows = []
for class_id, label in enumerate(("Other land", "Dry/inactive aquaculture",
                                  "Active/mixed aquaculture")):
    class_rows.append({
        "class": class_id, "label": label,
        "n": sum(applied["confusion_matrix"][class_id]),
        "producer_accuracy": applied["producer_accuracy"][class_id][0],
        "consumer_accuracy": applied["consumer_accuracy"][0][class_id],
    })
pd.DataFrame(class_rows).to_csv(OUT / "class_accuracy_applied_geomedian.csv",
                                index=False)
