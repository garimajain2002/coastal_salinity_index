# Clean satellite extraction inputs

This folder supports the revised, parallel extraction requested in response to Reviewer 2. It does not overwrite the historical model inputs.

## Point files for Earth Engine

- `points/india_2024_points_for_gee.csv`: all 113 Indian EC1:2 observations, joined one-to-one to coordinates from `Soil_Consolidated_Sampling_Locations_Final_02Apr2024.kmz`.
- `points/bangladesh_2024_points_for_gee.csv`: 162 continuous EC1:5 observations.
- `points/bangladesh_2025_points_for_gee.csv`: 187 continuous EC1:5 observations.

Upload each CSV to Earth Engine as a table using `longitude` for longitude and `latitude` for latitude. Paste the resulting asset IDs into `code/00_clean_satellite_extraction.py`.

The India file contains `Name`, `EC`, `Grid_Cell_ID`, `Land_cover`, `Soil_Type`, `pH`, `longitude`, and `latitude`. Upload it in the same way and paste its asset ID into `code/00_clean_satellite_extraction.py`.

Six pairs of Indian observations have identical coordinates in the supplied KMZ, leaving 107 unique locations. They are retained as separate laboratory observations and remain together through the existing `Grid_Cell_ID` grouping. This must be considered when summarising the extraction and model split.

## Outputs

The Python extraction exports two tables per dataset:

- `*_mask_audit.csv` retains every input point and records permanent-water, land-cover and valid-SR fields.
- `*_landsat_sr.csv` contains the points remaining after permanent-water and active-aquaculture masking, with six scaled Landsat surface-reflectance bands.

Download the SR exports into `data/clean_extraction/gee_exports/`. The final notebook section calculates all 28 historical CoSal predictors consistently and writes model-ready files into `data/clean_extraction/model_inputs/`.
