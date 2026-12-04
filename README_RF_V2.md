# Tuned Random Forest v2 — Startup MVP

Run `pip install -r requirements.txt` and `streamlit run app.py`.

**Model:** Refit RandomForestClassifier on 6,105 historical US20 training companies (2005–2008) with US17 tree preprocessing, target `label_h2` (two-year exit). No new unsupported features were introduced. Only inputs available under the original US17 cutoff-safe contract are used.

**Selection:** Five candidate configurations trained on 2005–2007, validated on 2008; chosen by lowest Brier score, NOT by probability spread. See `RF_TUNING_REPORT.json` and `RF_TUNING_RESULTS.csv`. Final model refit on all training years. Reported validation metrics are for development-fit candidate, not an independent evaluation of the final refit. An external post-2008 test set is needed for final generalization claims.

**Funding:** Form accepts raw USD and transforms via `log1p`; it accepts rounds as a nonnegative integer count. Location features must be entered together. The diagnostic expander shows the exact features sent to preprocessing. SHAP explains the RF v2 model. The sector stability panel is descriptive, not model output. Existing company names and Neo4j integration remain.

**Rebuild:** `python train_rf_v2.py` (requires scikit-learn and pandas). Saved model was built with the environment's scikit-learn version; use a compatible environment to load it. Run `python test_rf_v2.py` to check output variability and SHAP consistency.
