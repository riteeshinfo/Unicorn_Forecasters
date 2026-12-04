"""Safely convert an Aura downloaded credentials text file into local Streamlit secrets.
Credentials are never printed and never packaged in the shared project ZIP.
"""
import argparse
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('credentials_file',help='Path to the downloaded Neo4j Aura credentials .txt file')
    args=p.parse_args()
    source=Path(args.credentials_file).expanduser()
    if not source.is_file():
        raise SystemExit(f'File not found: {source}')
    cfg={}
    for line in source.read_text().splitlines():
        if line.startswith('NEO4J_') and '=' in line:
            k,v=line.split('=',1)
            cfg[k]=v.strip()
    required=('NEO4J_URI','NEO4J_USERNAME','NEO4J_PASSWORD')
    if any(not cfg.get(k) for k in required):
        raise SystemExit('Credentials file missing URI, username, or password.')
    dest=ROOT/'.streamlit'/'secrets.toml'
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        raise SystemExit('secrets.toml already exists. Back it up/remove it manually before replacing.')
    # Use JSON string escaping, which is valid for TOML basic strings.
    import json
    values={
        'uri':cfg['NEO4J_URI'], 'username':cfg['NEO4J_USERNAME'],
        'password':cfg['NEO4J_PASSWORD'], 'database':cfg.get('NEO4J_DATABASE','neo4j')
    }
    dest.write_text('[neo4j]\n'+''.join(f'{k} = {json.dumps(v)}\n' for k,v in values.items()))
    os.chmod(dest,0o600)
    print('Created private .streamlit/secrets.toml. Credentials were not displayed.')

if __name__=='__main__':
    main()
