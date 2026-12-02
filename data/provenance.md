# Data provenance and limitations

Source: user-supplied `nabhani_synthetic_reconstruction.csv`, copied byte-for-byte to `data/dataset.csv`. All 32 rows are labelled “Synthetic R2-calibrated” and “not measured.” Rows 5 and 6 additionally identify imputed width/depth; other rows use provisional graph assignments. No underlying paper, DOI, original measurement table or reconstruction code was supplied, so experimental authorship is not asserted.

- Initial output values, source row IDs, original units and provenance are retained. Targets are the three `*_synthetic_mm` columns. Only P, V and F are model inputs.
- A sampled convex hull limits predictions. Missing source rows have unknown status; the hull is not a verified successful-process window. Nonpositive and nonfinite geometry is withheld, not clipped.
- Reconstruction/calibration may embed whole-table information that this project's fold-isolated training cannot remove. LOOCV does not establish transfer across batches, machines or parameter regimes. No independent holdout measurements exist.
- The equal-scale cross-section is an elliptical schematic. Its shape and substrate thickness are not inferred from measurements.
- GPR ±1.96σ is model-conditional uncertainty including assumed noise, not verified experimental coverage. Training-fit permutation importance and interventional SHAP are exploratory; shuffled/masked combinations can leave sampled support and do not establish causality.

Further scientific qualifications are in [methodology](../docs/methodology.md).

## Source integrity and units

The supplied CSV is retained without numerical or metadata edits. Its original `speed_mm_s` and `feed_mg_s` columns are preserved alongside `speed_mm_min` and `feed_g_min`. Validation enforces 1 mm/s = 60 mm/min and 1 mg/s = 0.06 g/min. The `*_initial_mm` columns are earlier reconstructed values, not independently verified measurements. No original measurement table or reconstruction code is available in the supplied materials.

The source SHA-256 and before/after integrity evidence are recorded in [redesign_integrity.json](../results/redesign_integrity.json).
