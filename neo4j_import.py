"""Import genuine US20 historical company traits to Neo4j Aura.

Only company nodes and verifiable classification relationships are created.
No invented founder/investor/round nodes. No labels/outcomes imported.
Idempotent: rerunning MERGEs nodes and edges without duplication.
"""
import argparse
import math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent

def clean(v):
    if v is None or pd.isna(v):
        return None
    if isinstance(v, str):
        return v.strip() or None
    if hasattr(v, 'item'):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v

def get_config():
    import tomllib
    path = ROOT / '.streamlit' / 'secrets.toml'
    if not path.exists():
        raise SystemExit('Missing .streamlit/secrets.toml. Run setup_neo4j.py first.')
    config = tomllib.loads(path.read_text())['neo4j']
    for key in ('uri','username','password'):
        if not config.get(key):
            raise SystemExit(f'Missing neo4j.{key} in secrets.toml')
    return config

def build_rows(csv_path):
    df = pd.read_csv(csv_path, dtype={'id':str})
    needed = {'id','sector','is_usa','is_hub','t0_year','first_round_amt_log','hub_density'}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.id.duplicated().any():
        raise ValueError('Duplicate company IDs; refusing import')
    rows=[]
    for _, r in df.iterrows():
        usa=clean(r['is_usa'])
        hub=clean(r['is_hub'])
        rows.append({
            'id':str(r['id']), 'company_name':clean(r.get('company_name')), 'sector':clean(r['sector']),
            'geo':('USA' if float(usa)==1 else 'Outside USA') if usa is not None else None,
            'hub':('Startup hub' if float(hub)==1 else 'Non-hub') if hub is not None else None,
            'year':int(r['t0_year']) if clean(r['t0_year']) is not None else None,
            'as_of':str(clean(r.get('as_of'))) if clean(r.get('as_of')) is not None else None,
            'first_round_amt_log':clean(r['first_round_amt_log']),
            'hub_density':clean(r['hub_density']),
        })
    return rows

CYPHER = '''
UNWIND $rows AS row
MERGE (c:Company {id: row.id})
SET c.source = 'US20_train', c.name = row.company_name, c.sector = row.sector,
    c.first_round_amt_log = row.first_round_amt_log,
    c.hub_density = row.hub_density, c.as_of = row.as_of
FOREACH (_ IN CASE WHEN row.sector IS NOT NULL THEN [1] ELSE [] END |
  MERGE (s:Sector {name: row.sector})
  MERGE (c)-[:IN_SECTOR]->(s))
FOREACH (_ IN CASE WHEN row.geo IS NOT NULL THEN [1] ELSE [] END |
  MERGE (g:GeographyClass {name: row.geo})
  MERGE (c)-[:IN_GEOGRAPHY_CLASS]->(g))
FOREACH (_ IN CASE WHEN row.hub IS NOT NULL THEN [1] ELSE [] END |
  MERGE (h:HubClass {name: row.hub})
  MERGE (c)-[:IN_HUB_CLASS]->(h))
FOREACH (_ IN CASE WHEN row.year IS NOT NULL THEN [1] ELSE [] END |
  MERGE (y:FirstFundingYear {year: row.year})
  MERGE (c)-[:FIRST_FUNDED_IN_YEAR]->(y))
'''

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch-size',type=int,default=300)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    rows=build_rows(ROOT/'data'/'US20_train.csv')
    print(f'Real company records ready: {len(rows)}. No outcomes or fabricated relationships.')
    if args.dry_run:
        print('Dry run successful; nothing written to Neo4j.')
        return
    from neo4j import GraphDatabase
    cfg=get_config()
    with GraphDatabase.driver(cfg['uri'],auth=(cfg['username'],cfg['password']),connection_timeout=15) as driver:
        driver.verify_connectivity()
        with driver.session(database=cfg.get('database') or None) as session:
            session.run('CREATE CONSTRAINT company_id_unique IF NOT EXISTS FOR (c:Company) REQUIRE c.id IS UNIQUE').consume()
            session.run('CREATE CONSTRAINT sector_name_unique IF NOT EXISTS FOR (s:Sector) REQUIRE s.name IS UNIQUE').consume()
            session.run('CREATE CONSTRAINT geo_name_unique IF NOT EXISTS FOR (g:GeographyClass) REQUIRE g.name IS UNIQUE').consume()
            session.run('CREATE CONSTRAINT hub_name_unique IF NOT EXISTS FOR (h:HubClass) REQUIRE h.name IS UNIQUE').consume()
            session.run('CREATE CONSTRAINT year_unique IF NOT EXISTS FOR (y:FirstFundingYear) REQUIRE y.year IS UNIQUE').consume()
            for i in range(0,len(rows),args.batch_size):
                batch=rows[i:i+args.batch_size]
                session.execute_write(lambda tx: tx.run(CYPHER,rows=batch).consume())
                print(f'Imported {min(i+len(batch),len(rows))}/{len(rows)}')
            count=session.run('MATCH (c:Company {source:"US20_train"}) RETURN count(c) AS n').single()['n']
            print(f'Import complete. US20 Company nodes in database: {count}')

if __name__=='__main__':
    main()
