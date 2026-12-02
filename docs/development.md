# Developer setup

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

For Streamlit Community Cloud, push this folder as the repository root, select `app.py` and Python 3.14. Dependency and theme configuration are included. See [official deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). The public deployment is [L-DED Geometry Predictor](https://lded-geometry-predictor.streamlit.app/).

The figure toolbar exports 1600 × 1000 SVGs. 2D charts retain vector lines and text; 3D surfaces are rasterized within SVG. Responsive screenshots and test evidence are indexed in the [design review](design-review.md) and [verification record](../results/verification.md).


## Reproduce results

```bash
python train.py
```

Training uses fixed estimator definitions and the supplied dataset. Numeric outputs are written to `results/model_metrics.csv` and `results/predictions.csv`; offline figures are written to `results/figures/`. The repository README is a fixed recruiter-facing document; numeric methodology and comparison evidence remain in the result files and [methodology](methodology.md).

## Hosting configuration

Repository: `Vinamra2101/lded-geometry-predictor`

Branch: `codex/initial-project`

Entrypoint: `app.py`

Python: `3.14` (Community Cloud provisioned Python 3.14.10)

Dependency files: `requirements.txt` and `packages.txt`

When deploying from the private repository, explicitly make the application public under Streamlit App settings → Sharing → This app is public and searchable. Keep the GitHub repository private. Verify the deployed app without an authenticated browser session before publishing its URL.

Public access was verified after signing out of Streamlit: the predictor, dynamic input updates, model evaluation, response/contour plots and dataset rendered without an account prompt. The GitHub source repository remains private.
