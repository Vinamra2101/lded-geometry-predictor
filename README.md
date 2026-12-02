# L-DED Geometry Predictor

Predict single-track height, width and penetration in Ti-6Al-4V laser directed energy deposition from laser power, scanning speed and powder feed rate. The Streamlit workspace couples an equal-scale geometry schematic with six-model LOOCV comparisons and process-response analysis.

![Prediction workspace at 1440 × 900](assets/screenshots/predictor-1440x900.png)

## Input and output parameters

| Parameter | Units | Supplied range |
|---|---|---:|
| Laser power | W | 150–300 |
| Scan speed | mm/min | 120–240 |
| Powder feed rate | g/min | 24–36 |
| Track height | mm | 0.15949–0.79964 |
| Track width | mm | 1.18944–1.99591 |
| Penetration depth | mm | 0.03770–0.14949 |

The Predictor opens directly to synchronized fields/sliders, a reset control, an aligned output row and a dimensioned cross-section. Model Evaluation shows a six-row comparison and selected-model diagnostics. Process Analysis separates response surfaces, contours, sensitivity, GPR uncertainty and attribution. Dataset provides unit-labelled columns, sorting, filters and unchanged source CSV export.

## Modelling methodology

Each output is fitted independently with Linear Regression, degree-2 Polynomial Regression, Random Forest, SVR, GPR and XGBoost.

- **A — Original inputs:** P in W, V in mm/min, F in g/min.
- **B — Engineered descriptor:** height P/V × F¹ᐟ⁴; width P/V¹ᐟ³; penetration P × V × F⁻¹ᐟ⁸. Each output uses its own single descriptor.
- **Validation:** 32-fold leave-one-out. Input and target scalers are fitted inside each training fold. R², MAE and RMSE are calculated from pooled held-out predictions.
- **Selection:** minimum LOOCV RMSE across both approaches for each output. Settings are fixed; no hyperparameter tuning is performed. GPR kernel optimization is disabled. Seeds are 42.

The empirical descriptors have composite units, not units of length. The models map them to mm. See [methodology and uncertainty definitions](docs/methodology.md) for fixed settings, units and validation scope.

## Model performance

<!-- METRICS:START -->
| Output | Selected model | Approach | LOOCV R² | MAE (mm) | RMSE (mm) |
|---|---|:---:|---:|---:|---:|
| Height | GPR | B | 0.9470 | 0.03265 | 0.04381 |
| Width | Linear Regression | A | 0.9679 | 0.03514 | 0.04080 |
| Penetration | Linear Regression | B | 0.9093 | 0.00695 | 0.00881 |

| Model | Approach | Height R² | Width R² | Penetration R² |
|---|:---:|---:|---:|---:|
| Linear Regression | A | 0.7562 | 0.9679 | 0.8544 |
| Linear Regression | B | 0.9208 | 0.9466 | 0.9093 |
| Polynomial Regression | A | 0.8958 | 0.9658 | 0.8545 |
| Polynomial Regression | B | 0.9384 | 0.9417 | 0.9063 |
| Random Forest | A | 0.8269 | 0.8792 | 0.8699 |
| Random Forest | B | 0.9102 | 0.9175 | 0.8745 |
| SVR | A | 0.8042 | 0.9343 | 0.7895 |
| SVR | B | 0.9434 | 0.9453 | 0.8771 |
| GPR | A | 0.8427 | 0.9521 | 0.8509 |
| GPR | B | 0.9470 | 0.9462 | 0.9012 |
| XGBoost | A | 0.9061 | 0.9337 | 0.8697 |
| XGBoost | B | 0.8901 | 0.9204 | 0.8498 |
<!-- METRICS:END -->

Tables are generated from executed [model metrics](results/model_metrics.csv). Full MAE/RMSE comparisons and all [1,152 held-out predictions](results/predictions.csv) are included. `python train.py` reproduces the results and refreshes these tables and the [offline figures](results/figures/).

These scores measure agreement with **synthetic, R²-calibrated reconstructions**. Winner scores reuse the data used for selection and may be optimistic; they are not independent experimental validation.

## Installation and execution

Tested with Python 3.14.6. From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Windows activation: `.venv\Scripts\activate`. On macOS, install `libomp` with Homebrew if XGBoost reports a missing OpenMP library. First launch fits the models; later interactions use the in-memory cache. No API keys are required.

```bash
pip install -r requirements-dev.txt
pytest -q
# Against the running app:
python -m playwright install chromium
python tests/browser_smoke.py
# Or use installed Google Chrome:
python tests/browser_smoke.py --channel chrome
```

For Streamlit Community Cloud, push this folder as the repository root, select `app.py` and Python 3.14. Dependency and theme configuration are included. See [official deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Remote deployment has not been performed.

The figure toolbar exports 1600 × 1000 SVGs. 2D charts retain vector lines and text; 3D surfaces are rasterized within SVG. Responsive screenshots and test evidence are indexed in the [design review](docs/design-review.md) and [verification record](results/verification.md).

## Repository structure

```text
app.py                         Four-tab Streamlit workspace
assets/workspace.css           Theme tokens and responsive component rules
assets/screenshots/            Actual desktop, laptop and mobile captures
data/dataset.csv               Unmodified supplied source
src/preprocessing.py           Schema, unit and source-integrity checks
src/feature_engineering.py     Output-specific descriptors
src/models.py                  Fixed estimator definitions
src/evaluation.py              LOOCV metrics and ranking
src/prediction.py              Domain guard and GPR uncertainty conversion
src/visualization.py           Scientific Plotly figures
src/ui.py                      Inputs, tables and figure presentation
src/analysis.py                Permutation importance and exact SHAP
src/reporting.py               Generated README performance tables
train.py                       Rebuild results and offline figures
results/                       Metrics, predictions and verification evidence
tests/                         Scientific, interaction and browser checks
```

## Data provenance and limitations

Source: user-supplied `nabhani_synthetic_reconstruction.csv`, copied byte-for-byte to `data/dataset.csv`. All 32 rows are labelled “Synthetic R2-calibrated” and “not measured.” Rows 5 and 6 additionally identify imputed width/depth; other rows use provisional graph assignments. No underlying paper, DOI, original measurement table or reconstruction code was supplied, so experimental authorship is not asserted.

- Initial output values, source row IDs, original units and provenance are retained. Targets are the three `*_synthetic_mm` columns. Only P, V and F are model inputs.
- A sampled convex hull limits predictions. Missing source rows have unknown status; the hull is not a verified successful-process window. Nonpositive and nonfinite geometry is withheld, not clipped.
- Reconstruction/calibration may embed whole-table information that this project's fold-isolated training cannot remove. LOOCV does not establish transfer across batches, machines or parameter regimes. No independent holdout measurements exist.
- The equal-scale cross-section is an elliptical schematic. Its shape and substrate thickness are not inferred from measurements.
- GPR ±1.96σ is model-conditional uncertainty including assumed noise, not verified experimental coverage. Training-fit permutation importance and interventional SHAP are exploratory; shuffled/masked combinations can leave sampled support and do not establish causality.

The redesign preserves the dataset, estimator definitions, cross-validation workflow and numerical result files. Further scientific qualifications are in [methodology](docs/methodology.md).
