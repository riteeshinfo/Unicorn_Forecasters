"""Authoritative saved-model scoring, SHAP, and read-only Neo4j graph adapter."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
import shap

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'model'))
from us17_preprocess import INPUT_TRAITS

MODEL_PATH = ROOT / 'model' / 'us23_random_forest_v2.joblib'


def load_model():
    # Load only trusted team-produced joblib files.
    bundle = joblib.load(MODEL_PATH)
    for key in ('model', 'preprocessor', 'feature_columns'):
        if key not in bundle:
            raise ValueError(f'Model bundle missing {key}')
    return bundle


def load_companies():
    df = pd.read_csv(ROOT / 'data' / 'US20_train.csv', dtype={'id': str})
    missing = set(INPUT_TRAITS + ['id']) - set(df.columns)
    if missing:
        raise ValueError(f'Missing approved model columns: {sorted(missing)}')
    if df['id'].duplicated().any():
        raise ValueError('Duplicate company IDs in dataset')
    return df


def score_company(raw_record, bundle):
    record = {c: raw_record.get(c, np.nan) for c in INPUT_TRAITS}
    record['id'] = str(raw_record.get('id', 'new:unsaved'))
    X = bundle['preprocessor'].transform(pd.DataFrame([record], columns=['id'] + INPUT_TRAITS))
    expected = list(bundle['feature_columns'])
    if list(X.columns) != expected:
        raise ValueError('Model feature contract mismatch; scoring aborted')
    forest = bundle['model']
    cls = list(forest.classes_).index(1)
    prediction = float(forest.predict_proba(X)[0, cls])
    explainer = shap.TreeExplainer(forest, model_output='raw')
    explanation = explainer(X)
    values = explanation.values[0, :, cls] if explanation.values.ndim == 3 else explanation.values[0]
    baseline = (float(explanation.base_values[0, cls]) if explanation.base_values.ndim == 2
                else float(explanation.base_values[0]))
    if not np.isclose(baseline + np.sum(values), prediction, atol=1e-7):
        raise ValueError('SHAP additivity verification failed')
    features = pd.DataFrame({'feature': expected, 'feature_value': X.iloc[0].to_numpy(), 'shap_value': values})
    features['abs_shap'] = features['shap_value'].abs()
    return {'probability': prediction, 'baseline': baseline, 'features': features,
            'model_version': bundle.get('model_version', 'Tuned Random Forest v2'), 'trees': len(forest.estimators_)}


GRAPH_QUERY = '''MATCH (c:Company)
                   WHERE toString(c.id) = $cid OR toString(c.company_id) = $cid
                   OPTIONAL MATCH (c)-[r]-(n)
                   RETURN coalesce(c.name,c.company_name,toString(c.id),$cid) AS company,
                          type(r) AS relationship,
                          labels(n) AS neighbor_labels,
                          coalesce(n.name,n.company_name,toString(n.year),toString(n.id)) AS neighbor,
                          elementId(n) AS neighbor_id
                   LIMIT 100'''


def _run_read(GraphDatabase, uri, username, password, database, query_text, **params):
    """Try the configured URI; if Aura routing fails, retry direct bolt+s."""
    uris = [uri]
    if uri.startswith('neo4j+s://'):
        uris.append('bolt+s://' + uri[len('neo4j+s://'):])
    last = None
    for u in uris:
        try:
            with GraphDatabase.driver(u, auth=(username, password), connection_timeout=10) as driver:
                driver.verify_connectivity()
                with driver.session(database=database) as session:
                    return [dict(r) for r in session.run(query_text, **params)]
        except Exception as exc:
            last = exc
    raise last


def graph_query(company_id, config):
    """Read-only query; adjust labels/relationship names to the team's real graph schema."""
    from neo4j import GraphDatabase
    uri, username, password = config['uri'], config['username'], config['password']
    database = config.get('database') or None
    if not all((uri, username, password)):
        raise ValueError('Neo4j credentials are incomplete')
    result = _run_read(GraphDatabase, uri, username, password, database, query_text=GRAPH_QUERY, cid=str(company_id))
    if not result:
        return [], 'No matching :Company node found. Verify the graph labels and ID mapping.'
    edges = [r for r in result if r.get('relationship') and r.get('neighbor')]
    return edges, None if edges else 'Company node exists, but no connected relationships were returned.'


def save_new_startup(record, config):
    """User-initiated persistence. Only user-supplied attributes, never inferred people/investors."""
    from neo4j import GraphDatabase
    cid = str(record['id'])
    if not cid.startswith('new:') or cid == 'new:unsaved':
        raise ValueError('Expected a generated new-startup ID')
    def binary_class(value, yes, no):
        if pd.isna(value): return None
        return yes if int(value) == 1 else no
    sector = record.get('sector')
    sector = str(sector) if sector and pd.notna(sector) else None
    geo = binary_class(record.get('is_usa'), 'USA', 'Outside USA') if record.get('location_known') == 1 else None
    hub = binary_class(record.get('is_hub'), 'Startup hub', 'Non-hub') if record.get('location_known') == 1 else None
    query = """MERGE (c:Company {id:$id})
    SET c.name=$name, c.sector=$sector, c.source='user_supplied', c.as_of=$as_of
    FOREACH (_ IN CASE WHEN $sector IS NOT NULL THEN [1] ELSE [] END |
      MERGE (s:Sector {name:$sector}) MERGE (c)-[:IN_SECTOR]->(s))
    FOREACH (_ IN CASE WHEN $geo IS NOT NULL THEN [1] ELSE [] END |
      MERGE (g:GeographyClass {name:$geo}) MERGE (c)-[:IN_GEOGRAPHY_CLASS]->(g))
    FOREACH (_ IN CASE WHEN $hub IS NOT NULL THEN [1] ELSE [] END |
      MERGE (h:HubClass {name:$hub}) MERGE (c)-[:IN_HUB_CLASS]->(h))
    RETURN c.id AS id"""
    with GraphDatabase.driver(config['uri'],auth=(config['username'],config['password']),connection_timeout=15) as driver:
        driver.verify_connectivity()
        with driver.session(database=config.get('database') or None) as session:
            return session.execute_write(lambda tx: tx.run(query,id=cid,name=str(record['company_name']),sector=sector,geo=geo,hub=hub,as_of=str(record.get('as_of','User-supplied'))).single()['id'])
