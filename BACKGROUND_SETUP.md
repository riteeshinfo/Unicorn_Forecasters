# Light Finance Background — Startup MVP

The light-blue financial backdrop is bundled at `assets/light_finance_background.jpg` and automatically loaded by `app.py`. No external image hosting is needed. The requested visual mockup is included at `assets/design_reference.png` for comparison only; using the entire mockup as a CSS background would duplicate buttons and text.

## Run on macOS
```bash
cd ~/Downloads/Startup_MVP_Random_Forest_Light_Background
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
For Neo4j, create `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example` with your current rotated credentials. Do not commit this file to GitHub.

The Random Forest, SHAP, and Neo4j code is unchanged. Only background styling and bundled image assets have been added.
