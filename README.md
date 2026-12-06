# L-DED Geometry Predictor — Ti6Al4V

Machine learning-based prediction of single-track height, width and penetration depth in powder-fed Laser Directed Energy Deposition (L-DED) of Ti6Al4V (Grade 5 titanium alloy).

[**Open application**](https://lded-geometry-predictor.streamlit.app/)

![Predictor](assets/screenshots/predictor-1440x900.png)

## Process parameters

| Parameter        | Unit   | Range   |
| ---------------- | ------ | ------- |
| Laser power      | W      | 150–300 |
| Scan speed       | mm/min | 120–240 |
| Powder feed rate | g/min  | 24–36   |

## Model performance

| Output            | Selected model    | R²     | MAE (mm) | RMSE (mm) |
| ----------------- | ----------------- | ------ | -------- | --------- |
| Height            | XGBoost           | 0.9061 | 0.047    | 0.058     |
| Width             | Linear Regression | 0.9679 | 0.035    | 0.041     |
| Penetration depth | Random Forest     | 0.8699 | 0.008    | 0.011     |

Leave-one-out cross-validation across 32 observations. These are exploratory modelling results, not independent experimental validation.

The dataset comprises synthetic, reconstructed and R²-calibrated observations rather than independently measured experimental data. The original publication, DOI and measurement table have not been verified. Data provenance and limitations are described in the [methodology](docs/methodology.md).

## Methodology

- Linear Regression
- Polynomial Regression
- Random Forest
- Support Vector Regression
- Gaussian Process Regression
- XGBoost

Models use only the three original process parameters. Each output selects the lowest leave-one-out cross-validation RMSE among all six models. The application and this table report the saved held-out results; fixed estimator settings are unchanged.

## Process analysis

- Interactive geometry prediction
- Response surfaces and contour maps
- Parameter sensitivity
- Predictive uncertainty
- Permutation importance
- Correlation analysis

## Software

Python · Scikit-learn · XGBoost · NumPy · Pandas · SciPy · Plotly · Streamlit
