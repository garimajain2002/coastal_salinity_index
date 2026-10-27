# CoSal

CoSal is a remote-sensing and machine-learning workflow for screening coastal
soil salinity in humid agricultural and aquaculture regions. This repository
contains the revised, leakage-controlled analysis accompanying the manuscript.

The primary model was developed from 108 eligible soil observations from
coastal Odisha, India. Predictor selection, model tuning, ensemble construction
and probability-cutoff selection use training data only. The frozen model is
evaluated on a spatially held-out India set and independently on 245 eligible
observations from coastal southwest Bangladesh.

## Repository structure

- `code/` — analysis scripts in execution order.
- `data/` — final soil data, EC-method evidence and required harmonised inputs.
- `gee/` — final Earth Engine point extractions and historical predictor exports.
- `outputs/` — final model, validation, SHAP and historical reconstruction outputs.
- `supplementary/` — regenerated supplementary tables and figures.
- `bangladesh_model_experiment/` — clearly separated secondary Bangladesh-specific
  model experiment; it is not the primary CoSal-SA analysis.
- `journal/` — manuscript-related working documents.
- `#references/` — source references retained for provenance.

See `SUBMISSION_FILE_GUIDE.md` for the complete execution order and the files
used in the revised manuscript. Material under the local `archive/` directory
is superseded and is intentionally excluded from Git.

## Important interpretation

The value 1,900 µS cm⁻¹ is an operational EC1:2 screening cutoff, not a rice-yield
or land-suitability threshold. Historical products are model-based
reconstructions rather than direct observations of historical salinity.

## Earlier preprint

An earlier version of the workflow is available as:

Garima Jain, Wenxin Yang, Showmitra Kumar Sarkar, Amy E. Frazier and Dylan S.
Connor. *CoSal: A remote sensing and machine learning framework for mapping
coastal soil salinity trends around aquaculture in South Asia*. Research Square,
Version 1, 25 March 2025. https://doi.org/10.21203/rs.3.rs-6173117/v1

The revised analysis in this repository differs substantially from that
preprint in its satellite extraction, spatial evaluation, leakage controls,
external data, EC-method treatment, model interpretation and historical
reconstruction.
