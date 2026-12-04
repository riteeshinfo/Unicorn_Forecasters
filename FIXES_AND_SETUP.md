# Dashboard fixes and local setup

- Streamlit alert backgrounds (info, warning, error, success) now force both the outer alert and nested BaseWeb notification to white, with black text.
- Neo4j reads and explicit user-requested saves use the same secure connection adapter. It first attempts the configured `neo4j+s://` Aura URI; on a routing discovery failure only, it retries `bolt+s://` with the same hostname and TLS certificate verification. It does not bypass TLS.
- Actual Aura connectivity **cannot be guaranteed from the packaged code**; test from the computer/server running Streamlit.
- The private `.streamlit/secrets.toml` and local `.venv` are intentionally excluded from the distributable ZIP.

## Run on Mac

```bash
cd ~/Downloads/Dashboard_MVP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit secrets.toml with your own Aura connection values (do not share it)
python test_neo4j_connection.py
python -m streamlit run app.py
```

If you already have a valid local `secrets.toml`, keep it instead of copying the example.

If connection still fails, check Aura is running and test `nc -vz -G 10 YOUR_INSTANCE.databases.neo4j.io 7687` on Mac. Also verify the database name in Aura. The GMU OpenStack VM is separate from Aura; test on whichever machine hosts Streamlit.

If your credentials were shared in an archive, rotate the Neo4j password in Aura and update your local secrets file.
