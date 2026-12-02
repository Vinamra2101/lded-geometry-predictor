# L-DED Geometry Predictor

Machine learning-based prediction of single-track geometry in laser directed energy deposition of Ti-6Al-4V.



**[Open Interactive Application](https://lded-geometry-predictor.streamlit.app/)**



## Process parameters

| Input            | Unit   | Range   |
| ---------------- | ------ | ------- |
| Laser power      | W      | 150–300 |
| Scanning speed   | mm/min | 120–240 |
| Powder feed rate | g/min  | 24–36   |

## Predicted geometry

| Output            | Selected model              | R²     |
| ----------------- | --------------------------- | ------ |
| Track height      | Gaussian Process Regression | 0.9470 |
| Track width       | Linear Regression           | 0.9679 |
| Penetration depth | Linear Regression           | 0.9093 |

## Methodology

Six regression models evaluated using Leave-One-Out Cross-Validation:

- Linear Regression
- Polynomial Regression
- Random Forest
- Support Vector Regression
- Gaussian Process Regression
- XGBoost

Performance evaluated using R², MAE and RMSE on reconstructed reference data.

## Process analysis

- Interactive geometry prediction
- Cross-sectional geometry visualisation
- Model performance comparison
- Response surfaces and contour plots
- Parameter sensitivity
- Feature importance
- Prediction uncertainty

## Technologies

Python · Scikit-learn · XGBoost · NumPy · Pandas · Plotly · Streamlit



[Data provenance and limitations](data/provenance.md)
