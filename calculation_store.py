"""Independent, immutable calculation manifests and Parquet artifacts."""
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import duckdb
import pandas as pd

from formula_audit import canonical_json


class CalculationStore:
    def __init__(self, root, db_path):
        self.root = Path(root) / 'calculations'
        self.db_path = str(db_path)

    def save_calculation(self, run_id, snapshot_id, records, sets):
        self.root.mkdir(exist_ok=True)
        with duckdb.connect(self.db_path) as db:
            db.execute('''CREATE TABLE IF NOT EXISTS calculation_audits (
                run_id VARCHAR PRIMARY KEY, snapshot_id VARCHAR, directory VARCHAR,
                status VARCHAR, created_at TIMESTAMPTZ DEFAULT now())''')
            if db.execute("SELECT 1 FROM calculation_audits WHERE run_id=? AND status='COMMITTED'", [run_id]).fetchone():
                return
            if not db.execute("SELECT 1 FROM snapshots WHERE snapshot_id=? AND status='COMMITTED'", [snapshot_id]).fetchone():
                raise ValueError('Calculation requires a committed market snapshot')
            staging = self.root / ('.' + uuid4().hex + '.pending')
            final = self.root / uuid4().hex
            try:
                staging.mkdir()
                pd.DataFrame({'Record': [canonical_json(record) for record in records]}).to_parquet(
                    staging / 'summary.parquet', index=False)
                pd.DataFrame({'Input_ID': list(sets), 'Payload': [canonical_json(value) for value in sets.values()]}).to_parquet(
                    staging / 'inputs.parquet', index=False)
                os.replace(staging, final)
                result = db.execute("INSERT INTO calculation_audits(run_id,snapshot_id,directory,status) VALUES (?,?,?,'COMMITTED') "
                                    "ON CONFLICT DO NOTHING RETURNING run_id", [run_id, snapshot_id, final.name]).fetchone()
                if result is None:
                    shutil.rmtree(final)
                    if not db.execute("SELECT 1 FROM calculation_audits WHERE run_id=? AND status='COMMITTED'",
                                      [run_id]).fetchone():
                        raise RuntimeError('Calculation audit ID exists without a committed artifact')
            finally:
                if staging.exists():
                    shutil.rmtree(staging)

    def load_calculation(self, run_id):
        with duckdb.connect(self.db_path, read_only=True) as db:
            table = db.execute("SELECT 1 FROM information_schema.tables WHERE table_name='calculation_audits'").fetchone()
            if not table:
                return None
            row = db.execute("SELECT directory FROM calculation_audits WHERE run_id=? AND status='COMMITTED'", [run_id]).fetchone()
        if row is None:
            return None
        root = self.root.resolve()
        path = (root / row[0]).resolve()
        if not path.is_relative_to(root):
            return None
        records = [json.loads(value) for value in pd.read_parquet(path / 'summary.parquet')['Record']]
        inputs = pd.read_parquet(path / 'inputs.parquet')
        return dict(run_id=run_id, persistence='COMMITTED', records=records,
                    tickers=next((record['Portfolio_Tickers'] for record in records if 'Portfolio_Tickers' in record), []),
                    sets=dict(zip(inputs['Input_ID'], inputs['Payload'].map(json.loads))))
