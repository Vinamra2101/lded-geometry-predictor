# L-DED Geometry Predictor

Prediction of Ti-6Al-4V single-track geometry in laser directed energy deposition using machine learning.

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

## Methodology

- Linear Regression
- Polynomial Regression
- Random Forest
- Support Vector Regression
- Gaussian Process Regression
- XGBoost

Models were evaluated using process parameters. Model selection was based on the lowest cross-validation RMSE.

## Process analysis

- Interactive geometry prediction
- Response surfaces and contour maps
- Parameter sensitivity
- Predictive uncertainty
- Permutation importance
- Correlation analysis

## Technologies

Python · Scikit-learn · XGBoost · NumPy · Pandas · SciPy · Plotly · Streamlit

[Data provenance and limitations](data/provenance.md)
