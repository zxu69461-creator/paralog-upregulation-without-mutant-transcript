"""Minimal stand-in for the authors' project helper (provenance logging around a DuckDB file).

The analysis scripts call Project(__file__), P.connect(), P.root, and `with P.run(...) as run:` with run.input(),
run.table() and run.parquet(). This module gives them the same interface without the provenance tables: results are
written to db/tadapt.duckdb (tables) and db/parquet/ (large tables) under the repository root.
"""
import contextlib
import os
from pathlib import Path

import duckdb


def _root(start):
    p = Path(start).resolve()
    for d in [p] + list(p.parents):
        if (d / 'scripts').is_dir() and (d / 'README.md').exists():
            return d
    return p.parent


class Project:
    def __init__(self, anchor='.', name='tadapt'):
        self.root = _root(anchor)
        self.db = self.root / 'db' / f'{name}.duckdb'
        self.parquet_dir = self.root / 'db' / 'parquet'

    def connect(self, read_only=False):
        self.db.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(self.db), read_only=read_only)
        con.execute(f"SET file_search_path = '{self.root}'")
        return con

    @contextlib.contextmanager
    def run(self, script, params=None):
        yield Run(self)


class Run:
    def __init__(self, project):
        self.p = project

    def input(self, dataset_id, path=None, url=None, n_rows=None, note=''):
        return None

    def table(self, name, df, note=None, replace=True):
        with self.p.connect() as con:
            con.register('_df', df)
            con.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _df')
            con.unregister('_df')
            return con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]

    def parquet(self, name, df, note=None):
        self.p.parquet_dir.mkdir(parents=True, exist_ok=True)
        out = self.p.parquet_dir / f'{name}.parquet'
        with self.p.connect() as con:
            con.register('_df', df)
            con.execute(f"COPY (SELECT * FROM _df) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
            con.unregister('_df')
            con.execute(f"CREATE OR REPLACE VIEW \"{name}\" AS SELECT * FROM read_parquet('{os.path.relpath(out, self.p.root)}')")
            return con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchone()[0]
