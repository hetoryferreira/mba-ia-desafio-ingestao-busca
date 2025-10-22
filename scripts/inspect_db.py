"""Simple DB inspection helper for pgvector/langchain_postgres collections.

Usage:
  python3 scripts/inspect_db.py

It prints collections (uuid, name) and sample embedding dimensions.
"""
from pathlib import Path
from dotenv import load_dotenv
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env', override=True)

DB_URL = os.getenv('DATABASE_URL')
if not DB_URL:
    print('DATABASE_URL not set in .env')
    sys.exit(1)

from sqlalchemy import create_engine, text

def list_collections():
    engine = create_engine(DB_URL)
    with engine.connect() as conn:
        q = text('SELECT uuid, name FROM langchain_pg_collection')
        res = conn.execute(q).fetchall()
        if not res:
            print('No collections found in langchain_pg_collection')
            return
        print('Collections:')
        for uuid, name in res:
            print(f'- {uuid}  name={name}')
            # sample dimension
            q2 = text('SELECT embedding::text AS emb_text FROM langchain_pg_embedding WHERE collection_id = :cid LIMIT 5')
            rows = conn.execute(q2, {"cid": str(uuid)}).fetchall()
            if not rows:
                print('  (no embeddings)')
                continue
            dims = []
            for (emb_text,) in rows:
                if not emb_text:
                    continue
                dim = emb_text.strip().strip('[]').count(',') + 1
                dims.append(dim)
            print('  sample dims:', dims)

if __name__ == '__main__':
    list_collections()
