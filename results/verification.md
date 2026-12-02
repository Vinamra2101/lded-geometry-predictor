# Verification record

Local redesign verification: 2 December 2026, Python 3.14.6, macOS ARM64, Google Chrome. Scientific package versions remain recorded in `run_metadata.json`.

| Check | Observed result |
|---|---|
| Automated suite | `56 passed in 10.23s` |
| Source and numerical integrity | Dataset, five modelling modules, metrics and held-out predictions byte-identical to the pre-redesign project |
| Model API agreement | Browser outputs at minimum, maximum and intermediate supported inputs match the fitted estimator APIs to the displayed four decimals |
| Input controls | Numeric/slider synchronization, reset, parameter-state persistence across tabs and unsupported-domain blocking passed |
| Evaluation | Six-row model comparison, all model selectors, original/engineered approaches, metric comparison and selected-model diagnostics passed |
| Process analysis | Response, contour, sensitivity, GPR uncertainty, importance, SHAP and correlation sections rendered; one selected analysis at a time |
| Dataset | Source-assignment/range filters and byte-identical original CSV download passed |
| Figure export | Actual `lded-figure.svg` downloaded; SVG markup inspected |
| Responsive captures | Every page at 1440 × 900, 1920 × 1080, 1280 × 800 and 390 × 844, plus four scrolled mobile detail views |
| Layout bounds | Header visible and workspace within viewport at all four sizes |
| Text contrast | All four text colours exceed 4.5:1 on white; primary 15.43, secondary 5.56, accent 7.16, warning 5.14 |
| Visual review | Original and redesigned desktop/mobile pages inspected; second pass corrected header, nested metric typography, mobile density and dimension-label placement |
| Plot conventions | Equal-scale parity with 1:1 reference; residual zero reference; physical response axes; perceptually uniform contour scale; equal mm cross-section |
| Offline figures | 53 HTML exports restyled using unchanged metrics, predictions and fixed estimators; shared local Plotly library retained |
| JavaScript errors | None observed during the completed browser verification |
| Dependencies | No new runtime dependencies introduced; unused UI imports removed |
| Deployment | Community Cloud configuration retained; deployment and Linux CI not executed in this local redesign |

Detailed evidence: [browser run](browser_verification.json), [before/after hashes](redesign_integrity.json), [contrast calculations](contrast_check.json), [screen review](../docs/design-review.md).

The original project trained 36 model/output/approach combinations with 1,152 LOOCV predictions. That workflow and its numeric files were preserved. Regression tests cover fold-local scaling, descriptor units, independently reproduced LOOCV output, GPR uncertainty rescaling, every model/output/approach response and sensitivity combination, SHAP additivity, domain protection and app controls.

The five-second review is an expert inspection, not a participant study. Browser checks establish application behaviour, not experimental geometry accuracy. The source remains synthetic and reconstructed.

Reproduce with `pytest -q` and `python tests/browser_smoke.py --channel chrome` against `streamlit run app.py`. The browser script refreshes screenshots and its JSON evidence.
