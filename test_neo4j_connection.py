"""Check Neo4j Aura connection using local Streamlit secrets. Never print credentials."""
from pathlib import Path
import tomllib
from neo4j import GraphDatabase

config_file = Path(__file__).resolve().parent / '.streamlit' / 'secrets.toml'
if not config_file.exists():
    raise SystemExit('Missing .streamlit/secrets.toml. Configure it locally before testing.')
config = tomllib.loads(config_file.read_text()).get('neo4j', {})
missing = [key for key in ('uri', 'username', 'password') if not config.get(key)]
if missing:
    raise SystemExit('Missing Neo4j settings: ' + ', '.join(missing))
try:
    with GraphDatabase.driver(config['uri'], auth=(config['username'], config['password']), connection_timeout=15) as driver:
        driver.verify_connectivity()
        with driver.session(database=config.get('database') or None) as session:
            result = session.run('RETURN 1 AS ok').single()['ok']
    print('PASS: Secure Neo4j connection and query succeeded:', result)
except Exception as exc:
    print('FAIL:', type(exc).__name__, str(exc))
    raise SystemExit(1)
