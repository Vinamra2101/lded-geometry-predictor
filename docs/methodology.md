# Modelling and interpretation

## Fixed estimators

Each of the three outputs is fitted separately using only the original process parameters. Linear Regression uses ordinary least squares. Polynomial Regression expands degree 2 without a bias column, followed by scaling and linear regression. Random Forest uses 100 trees and minimum leaf size 2. SVR uses C=10, epsilon=0.05 and gamma="scale". XGBoost uses 100 trees, depth 2, learning rate 0.05 and L2 penalty 2. GPR uses a fixed Constant(1) × RBF(1.5) + WhiteKernel(0.04), alpha=1e-8, with optimizer=None. Reproducible random states are 42.

Input scaling, polynomial expansion and target scaling are inside the estimator. SVR epsilon and the GPR kernel operate in standardized target space. No hyperparameter search or likelihood optimization is performed. Future data-driven hyperparameter tuning must be nested within the outer validation folds.

## Units and feature definitions

Input order is P (W), V (mm/min), F (g/min). The CSV stores inputs in these units and geometry in mm. Row IDs never enter predictors.

The three inputs are laser power, scan speed and powder feed rate, retained in that order for every output. Approach A is the retained internal identifier; engineered descriptors are no longer evaluated. Substituting mm/s or mg/s changes the numeric convention and is not done here. Model outputs and prediction standard deviations are converted back to mm.

## Validation and selection

Each of 32 leave-one-out folds trains on 31 rows and predicts the excluded row once. All learned transformations fit only training rows. R², MAE and RMSE pool the 32 held-out predictions; single-row test-fold R² is not averaged. Across six models and three outputs there are 576 held-out predictions and 18 full-data fits for the application.

Selection minimizes LOOCV RMSE across all six models per output, with MAE and model name as deterministic tie breaks (the approach identifier is constant). Selected-model scores reuse selection data and can be optimistic. They are not a nested estimate of the complete selection procedure. Boundary holdouts may lie outside a fold's training hull; the application separately guards new inputs using the full-source hull.

`results/` records the held-out predictions, metrics, dataset checksum and execution versions. `python train.py` regenerates these results and the existing README performance table. The application verifies the dataset checksum and reports the same saved evaluation while refitting estimators for prediction. Floating-point differences between platforms can change tied Random Forest splits despite a fixed seed; a fresh evaluation can therefore differ slightly from the archived run.

All 32 supplied rows are synthetic, reconstructed and R²-calibrated, not independently measured experiments. Historical source annotations identify imputed width/depth at original row IDs 5 and 6 and provisional graph assignments elsewhere. No source publication, DOI, original experimental measurements or reconstruction code was supplied. Scores describe agreement with this supplied table, not experimental predictive accuracy.

Source estimates and R² calibration may have used information from the whole table. No downstream fold isolation can remove this inherited dependence. Related nearby settings also limit the independence implied by LOOCV. No physical accuracy, batch transfer or machine transfer is established by these results.

New predictions remain restricted to the sampled convex hull, with nonfinite or nonpositive geometry withheld. GPR uncertainty is converted back to mm; ±1.96σ is conditional model uncertainty, not verified experimental coverage. Training permutation importance and SHAP remain exploratory and do not establish causality.
