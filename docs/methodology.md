# Modelling and interpretation

## Fixed estimators

Each of the three outputs is fitted separately under both feature approaches. Linear Regression uses ordinary least squares. Polynomial Regression expands degree 2 without a bias column, followed by scaling and linear regression. Random Forest uses 100 trees and minimum leaf size 2. SVR uses C=10, epsilon=0.05 and gamma="scale". XGBoost uses 100 trees, depth 2, learning rate 0.05 and L2 penalty 2. GPR uses a fixed Constant(1) × RBF(1.5) + WhiteKernel(0.04), alpha=1e-8, with optimizer=None. Reproducible random states are 42.

Input scaling, polynomial expansion and target scaling are inside the estimator. SVR epsilon and the GPR kernel operate in standardized target space. No hyperparameter search or likelihood optimization is performed. Future data-driven hyperparameter tuning must be nested within the outer validation folds.

## Units and feature definitions

Input order is P (W), V (mm/min), F (g/min). Source checks enforce V = 60 × speed_mm_s and F = 0.06 × feed_mg_s. Initial geometry, row IDs and provenance never enter predictors.

| Output | Descriptor | Composite units |
|---|---|---|
| Height | P × V⁻¹ × F¹ᐟ⁴ | W · (mm/min)⁻¹ · (g/min)¹ᐟ⁴ |
| Width | P × V⁻¹ᐟ³ | W · (mm/min)⁻¹ᐟ³ |
| Penetration | P × V × F⁻¹ᐟ⁸ | W · (mm/min) · (g/min)⁻¹ᐟ⁸ |

The descriptors are empirical predictors, not dimensionless groups or lengths. Substituting mm/s or mg/s changes their numeric convention and is not done here. Model outputs and prediction standard deviations are converted back to mm.

## Validation and selection

Each of 32 leave-one-out folds trains on 31 rows and predicts the excluded row once. All learned transformations fit only training rows. Metrics pool the 32 held-out predictions; single-row test-fold R² is not averaged. Across six models, two approaches and three outputs there are 1,152 held-out predictions and 36 full-data fits for the application.

Selection minimizes LOOCV RMSE across 12 candidates per output, with MAE, approach and model name as deterministic tie breaks. Selected-model scores reuse selection data and can be optimistic. They are not a nested estimate of the complete selection procedure. Boundary holdouts may lie outside a fold's training hull; the application separately guards new inputs using the full-source hull.

Source reconstruction and R² calibration may have used information from the whole table. No downstream fold isolation can remove this inherited dependence. Related nearby settings also limit the independence implied by LOOCV. No physical accuracy, batch transfer or machine transfer is established by these results.

## Analysis definitions

GPR uncertainty is returned in original output units after inverse target scaling. The ±1.96σ band includes the fixed WhiteKernel noise component. It is conditional on the chosen kernel and reconstructed table; experimental coverage has not been calibrated.

Permutation importance reports the increase in training MAE after each raw input is shuffled, using 20 repetitions and seed 42. It is in-sample exploratory attribution. Exact interventional SHAP uses all 32 rows as background and the Predictor point as its explained input. Contributions sum with the baseline to the fitted prediction. Shuffled or masked inputs can leave the sampled domain; neither method establishes causal effects.

Response surfaces mask unsupported or nonpositive predictions. 3D markers retain each supplied row's actual reconstructed target and third-input value; contour markers only show rows on the selected slice. The cross-section predicts only three dimensions. Its elliptical cap/fusion profiles, substrate depth and original surface drawing are schematic, with equal horizontal and vertical scales.

Implementation references: [Scikit-learn pipeline leakage guidance](https://scikit-learn.org/stable/common_pitfalls), [GPR prediction API](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html).
