# Dashboard MVP 9 — Neo4j transfer (updated)

Only Neo4j code was changed; scoring, model, SHAP, inputs and visuals are untouched.

- `app.py` -> `neo4j_config()` now finds credentials from (1) st.secrets, (2) `.streamlit/secrets.toml`
  next to app.py (works even if Streamlit is launched from another folder), (3) NEO4J_* env vars.
  This fixes "Neo4j not configured".
- `services.py` -> `graph_query()` retries direct `bolt+s://` if `neo4j+s://` routing fails.

Run from the project folder:  python -m streamlit run app.py
Keep this ZIP private: it contains live Neo4j credentials.
