# Startup Success Predictor — US23 Random Forest + SHAP + Neo4j

## Run on Mac (Python 3.13 recommended)

```bash
cd ~/Downloads/Startup_MVP_Random_Forest_Neo4j
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_integration.py
python -m streamlit run app.py
```

The saved Random Forest uses scikit-learn **1.6.1**. Do not retrain the model in the app. Do not upload secrets to GitHub.

## Neo4j Aura configuration

Create `.streamlit/secrets.toml` (excluded from the ZIP and git). Copy `.streamlit/secrets.toml.example` and fill in **current** Aura credentials under `[neo4j]`. The previously uploaded password has been exposed in chat; **rotate it in Aura first**.

The existing US20 graph may already contain 6,105 company nodes. For existing companies, the dashboard queries them by ID. For **new startups**, enter model-ready US17 traits, click Score, and optionally click **Save Startup to Neo4j** to persist the new company and real user-supplied sector/geography/hub classifications. Without clicking Save, the graph correctly shows that the new company is not in Neo4j. This is not a claim of independently verified identity or funding relationships.

The model requires historical cutoff-safe engineered traits. A name and basic sector alone cannot yield a trustworthy score. For funding amounts, input `log1p(USD)` in the corresponding `_log` fields; do not enter raw dollar amounts. Unknown values must follow the US17 missingness flags. Neo4j connectivity requires your Mac to reach the Aura instance over TLS; this environment has not live-tested your private Aura account.

## Architecture

`data/US20_train.csv` -> `services.load_companies()` -> Streamlit company selection -> saved US17 preprocessor -> saved US23 Random Forest -> probability + SHAP TreeExplainer. `services.graph_query()` -> Neo4j Aura graph. New company -> user-confirmed `services.save_new_startup()` -> Neo4j.

## Limitations

Predictions are provisional historical model estimates, not investment advice. New startup scoring requires the same 16 US17 engineered traits (including missingness semantics) used for training. Do not treat manually supplied values as independently verified. No founder or investor nodes are invented. No secret is bundled. `test_integration.py` verifies the local model; live Neo4j requires separate verification.

## New startup quick test

On **Dashboard → New Startup**, enter a startup name and sector. The five `*_known`/`*_disclosed` flags default to `0` (unknown/not disclosed); leave the corresponding values blank unless you set the flag to `1`. Click **Score with real Random Forest + SHAP**. The resulting score is provisional and may be unreliable with sparse input. If your Neo4j credentials are configured, click **Save Startup to Neo4j** to create its graph node. A score by itself does **not** write to Neo4j.
