"""Predeclared settings. No data-driven hyperparameter tuning."""
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from xgboost import XGBRegressor
from .feature_engineering import ProcessFeatures

SEED = 42
MODEL_NAMES = ['Linear Regression', 'Polynomial Regression', 'Random Forest', 'SVR', 'GPR', 'XGBoost']
COLORS = dict(zip(MODEL_NAMES, ['#3569b0', '#9070ba', '#258476', '#ce8740', '#c45864', '#657482']))


def make_model(name, approach, output):
    regressors = {
        'Linear Regression': LinearRegression(),
        'Polynomial Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                               random_state=SEED, n_jobs=1),
        'SVR': SVR(C=10, epsilon=0.05, gamma='scale'),
        # Fixed kernel: no likelihood or CV hyperparameter optimization.
        'GPR': GaussianProcessRegressor(kernel=ConstantKernel(1.0) * RBF(1.5) + WhiteKernel(0.04),
                                        optimizer=None, alpha=1e-8, normalize_y=False,
                                        random_state=SEED),
        'XGBoost': XGBRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                               subsample=1.0, colsample_bytree=1.0, reg_lambda=2,
                               objective='reg:squarederror', random_state=SEED, n_jobs=1),
    }
    if name not in regressors:
        raise ValueError(f'Unknown model: {name}')
    steps = [('features', ProcessFeatures(approach, output))]
    if name == 'Polynomial Regression':
        steps.append(('polynomial', PolynomialFeatures(degree=2, include_bias=False)))
    steps += [('scale', StandardScaler()), ('regressor', regressors[name])]
    return TransformedTargetRegressor(regressor=Pipeline(steps), transformer=StandardScaler())
