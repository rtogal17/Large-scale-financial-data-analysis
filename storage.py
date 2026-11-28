"""Durable Parquet snapshots + DuckDB manifest. One local writer per app process.
Only committed and validated snapshots are returned. Raw data are never mutated.
"""
from __future__ import annotations
from pathlib import Path
from datetime import date, datetime, timedelta
from decimal import Decimal
import base64
import hashlib
import json
import math
import numbers
import os
import threading
import time
import uuid
from datetime import timezone

import numpy as np
import pandas as pd
import duckdb

from data_pipeline import DataResult, LOG


class SnapshotIntegrityError(ValueError):
    """Manifest and payload disagree or cannot prove the required scope."""


def _type_name(value):
    value_type = type(value)
    return f'{value_type.__module__}.{value_type.__qualname__}'


def _encode_value(value):
    """Encode supported scalar/container values with explicit type tags."""
    if value is pd.NA:
        return {'kind': 'pandas_na'}
    if value is pd.NaT:
        return {'kind': 'pandas_nat'}
    if isinstance(value, np.generic):
        return {'kind': 'numpy', 'dtype': value.dtype.str,
                'value': _encode_value(value.item())}
    if value is None:
        return {'kind': 'none'}
    if isinstance(value, bool):
        return {'kind': 'bool', 'value': value}
    if isinstance(value, int):
        return {'kind': 'int', 'value': str(value)}
    if isinstance(value, float):
        if math.isnan(value):
            encoded = 'nan'
        elif math.isinf(value):
            encoded = 'inf' if value > 0 else '-inf'
        else:
            encoded = value.hex()
        return {'kind': 'float', 'value': encoded}
    if isinstance(value, str):
        return {'kind': 'str', 'value': value}
    if isinstance(value, pd.Timestamp):
        return {'kind': 'pandas_timestamp', 'value': value.isoformat()}
    if isinstance(value, datetime):
        return {'kind': 'datetime', 'value': value.isoformat(), 'fold': value.fold}
    if isinstance(value, date):
        return {'kind': 'date', 'value': value.isoformat()}
    if isinstance(value, pd.Timedelta):
        return {'kind': 'pandas_timedelta', 'value': value.isoformat()}
    if isinstance(value, timedelta):
        return {'kind': 'timedelta', 'value': value.total_seconds()}
    if isinstance(value, Decimal):
        return {'kind': 'decimal', 'value': str(value)}
    if isinstance(value, bytes):
        return {'kind': 'bytes', 'value': base64.b64encode(value).decode('ascii')}
    if isinstance(value, tuple):
        return {'kind': 'tuple', 'value': [_encode_value(item) for item in value]}
    if isinstance(value, list):
        return {'kind': 'list', 'value': [_encode_value(item) for item in value]}
    if isinstance(value, dict):
        return {'kind': 'dict', 'value': [[_encode_value(key), _encode_value(item)]
                                          for key, item in value.items()]}
    raise TypeError(f'Unsupported Parquet scalar type: {_type_name(value)}')


def _decode_value(value):
    kind = value['kind']
    if kind == 'pandas_na':
        return pd.NA
    if kind == 'pandas_nat':
        return pd.NaT
    if kind == 'numpy':
        return np.dtype(value['dtype']).type(_decode_value(value['value']))
    if kind == 'none':
        return None
    if kind == 'bool':
        return bool(value['value'])
    if kind == 'int':
        return int(value['value'])
    if kind == 'float':
        if value['value'] == 'nan':
            return float('nan')
        if value['value'] == 'inf':
            return float('inf')
        if value['value'] == '-inf':
            return float('-inf')
        return float.fromhex(value['value'])
    if kind == 'str':
        return value['value']
    if kind == 'pandas_timestamp':
        return pd.Timestamp(value['value'])
    if kind == 'datetime':
        return datetime.fromisoformat(value['value']).replace(fold=value['fold'])
    if kind == 'date':
        return date.fromisoformat(value['value'])
    if kind == 'pandas_timedelta':
        return pd.Timedelta(value['value'])
    if kind == 'timedelta':
        return timedelta(seconds=value['value'])
    if kind == 'decimal':
        return Decimal(value['value'])
    if kind == 'bytes':
        return base64.b64decode(value['value'])
    if kind == 'tuple':
        return tuple(_decode_value(item) for item in value['value'])
    if kind == 'list':
        return [_decode_value(item) for item in value['value']]
    if kind == 'dict':
        return {_decode_value(key): _decode_value(item) for key, item in value['value']}
    raise ValueError(f'Unknown tagged value kind: {kind}')


def _tagged_json(value):
    return json.dumps(_encode_value(value), separators=(',', ':'), ensure_ascii=False)


def _raw_numeric(value):
    if value is None or value is pd.NA or value is pd.NaT or isinstance(value, (bool, np.bool_)):
        return np.nan
    if not isinstance(value, (str, numbers.Number, np.number)):
        return np.nan
    try:
        numeric = float(pd.to_numeric(value, errors='coerce'))
    except (TypeError, ValueError, OverflowError):
        return np.nan
    return numeric if math.isfinite(numeric) else np.nan


def _serialize_raw(raw):
    columns = [{'label': _tagged_json(label), 'dtype': str(raw.dtypes.iloc[position])}
               for position, label in enumerate(raw.columns)]
    index_values = [_tagged_json(value) for value in raw.index.tolist()]
    if isinstance(raw.index, pd.MultiIndex):
        index_metadata = {'kind': 'multi', 'names': [_tagged_json(name) for name in raw.index.names],
                          'values': index_values}
    else:
        index_metadata = {'kind': 'index', 'name': _tagged_json(raw.index.name),
                          'dtype': str(raw.index.dtype), 'values': index_values}
        if isinstance(raw.index, pd.DatetimeIndex) and raw.index.freq is not None:
            index_metadata['freq'] = raw.index.freqstr

    # Scalar indexing can deepcopy frame attrs when pandas boxes a column.
    values = pd.DataFrame(raw, copy=False)
    records = []
    for row_position in range(len(raw)):
        for column_position in range(len(raw.columns)):
            value = values.iat[row_position, column_position]
            records.append((row_position, column_position, _tagged_json(value),
                            _type_name(value), _raw_numeric(value)))
    serialized = pd.DataFrame({
        'Row_Ordinal': pd.Series([row[0] for row in records], dtype='int64'),
        'Column_Ordinal': pd.Series([row[1] for row in records], dtype='int64'),
        'Raw': pd.Series([row[2] for row in records], dtype='string'),
        'Raw_Type': pd.Series([row[3] for row in records], dtype='string'),
        'Raw_Numeric': pd.Series([row[4] for row in records], dtype='float64'),
    })
    return serialized, {'columns': columns, 'index': index_metadata, 'row_count': len(raw)}


def _restore_raw(path, schema):
    serialized = pd.read_parquet(path)
    column_metadata = schema['columns']
    row_count = schema['row_count']
    values = [[None] * len(column_metadata) for _ in range(row_count)]
    for row in serialized.itertuples(index=False):
        values[row.Row_Ordinal][row.Column_Ordinal] = _decode_value(json.loads(row.Raw))

    index_metadata = schema['index']
    index_values = [_decode_value(json.loads(value)) for value in index_metadata['values']]
    if index_metadata['kind'] == 'multi':
        index = pd.MultiIndex.from_tuples(index_values,
                                          names=[_decode_value(json.loads(name))
                                                 for name in index_metadata['names']])
    else:
        index = pd.Index(index_values, name=_decode_value(json.loads(index_metadata['name'])))
        try:
            index = index.astype(index_metadata['dtype'])
        except (TypeError, ValueError):
            pass
        if isinstance(index, pd.DatetimeIndex) and index_metadata.get('freq'):
            index = pd.DatetimeIndex(index, freq=index_metadata['freq'])

    columns = []
    for position, metadata in enumerate(column_metadata):
        label = _decode_value(json.loads(metadata['label']))
        column_values = [row[position] for row in values]
        try:
            column = pd.Series(column_values, index=index, dtype=metadata['dtype'], name=label)
        except (TypeError, ValueError):
            column = pd.Series(column_values, index=index, dtype=object, name=label)
        columns.append(column)
    if not columns:
        return pd.DataFrame(index=index)
    raw = pd.concat(columns, axis=1)
    raw.columns = [_decode_value(json.loads(column['label'])) for column in column_metadata]
    return raw


def _serialize_audit(audit):
    serialized = audit.copy(deep=True)
    original_columns = [_tagged_json(column) for column in audit.columns]
    tagged_positions = []
    raw_position = None
    for position, column in enumerate(audit.columns):
        values = audit.iloc[:, position].tolist()
        if column == 'Raw':
            raw_position = position
            encoded = [_tagged_json(value) for value in values]
            serialized.isetitem(position, pd.Series(encoded, index=audit.index, dtype='string'))
            serialized['Raw_Type'] = pd.Series([_type_name(value) for value in values],
                                               index=audit.index, dtype='string')
            serialized['Raw_Numeric'] = pd.Series([_raw_numeric(value) for value in values],
                                                  index=audit.index, dtype='float64')
        elif audit.dtypes.iloc[position] == object:
            encoded = [_tagged_json(value) for value in values]
            serialized.isetitem(position, pd.Series(encoded, index=audit.index, dtype='string'))
            tagged_positions.append(position)
    return serialized, {'original_columns': original_columns,
                        'tagged_positions': tagged_positions, 'raw_position': raw_position}


def _restore_audit(path, schema):
    audit = pd.read_parquet(path)
    for position in schema['tagged_positions']:
        values = [_decode_value(json.loads(value)) for value in audit.iloc[:, position].tolist()]
        audit.isetitem(position, pd.Series(values, index=audit.index, dtype=object))
    raw_position = schema['raw_position']
    if raw_position is not None:
        values = [_decode_value(json.loads(value)) for value in audit.iloc[:, raw_position].tolist()]
        audit.isetitem(raw_position, pd.Series(values, index=audit.index, dtype=object))
    original_columns = [_decode_value(json.loads(value)) for value in schema['original_columns']]
    audit = audit.iloc[:, :len(original_columns)].copy()
    audit.columns = original_columns
    return audit


class SnapshotStore:
    def __init__(self, root='market_store'):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.snapshots = self.root / 'snapshots'
        self.snapshots.mkdir(exist_ok=True)
        self.db_path = self.root / 'metadata.duckdb'
        self._lock = threading.RLock()
        with self._connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS snapshots (
                snapshot_id VARCHAR PRIMARY KEY,
                request_key VARCHAR NOT NULL,
                loaded_at VARCHAR NOT NULL,
                load_seconds DOUBLE NOT NULL,
                ttl_seconds INTEGER NOT NULL,
                source VARCHAR NOT NULL,
                summary_json VARCHAR NOT NULL,
                relative_path VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                committed_at VARCHAR NOT NULL
            )''')
            db.execute('CREATE INDEX IF NOT EXISTS idx_snapshot_key ON snapshots(request_key, loaded_at)')

    def _connect(self):
        return duckdb.connect(str(self.db_path))

    @staticmethod
    def key(tickers, start, anomaly_threshold, source_id='yahoo_legacy', *, schema=4):
        request = {'tickers': sorted(set(tickers)), 'start': str(start), 'threshold': float(anomaly_threshold), 'schema': schema, 'source_id': source_id}
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def save(self, result: DataResult, key: str) -> str:
        """Write complete immutable files before registering snapshot in manifest."""
        if result.clean.empty or not result.clean.notna().any().any():
            raise ValueError('Refusing to persist an empty/invalid snapshot')
        sid = uuid.uuid4().hex
        staging = self.snapshots / f'.{sid}.pending'
        final = self.snapshots / sid
        storage_started = time.perf_counter()
        serialization_seconds = 0.0
        LOG.info('[STORE] START snapshot=%s', sid)
        with self._lock:
            try:
                staging.mkdir()
                serialization_started = time.perf_counter()
                raw_serializable, raw_schema = _serialize_raw(result.raw)
                raw_serializable.to_parquet(staging / 'raw.parquet', engine='pyarrow', index=False)
                result.clean.to_parquet(staging / 'validated.parquet', engine='pyarrow')
                audit_serializable, audit_schema = _serialize_audit(result.audit)
                audit_serializable.to_parquet(staging / 'audit.parquet', engine='pyarrow', index=False)
                auxiliary_schemas = {}
                for attribute, filename in (
                    ('retry_evidence', 'retry_evidence.parquet'),
                    ('calendar_audit', 'calendar_audit.parquet'),
                    ('formula_eligibility', 'formula_eligibility.parquet'),
                    ('anomaly_audit', 'anomaly_audit.parquet'),
                    ('verification_evidence', 'verification_evidence.parquet'),
                ):
                    frame = getattr(result, attribute, pd.DataFrame())
                    if frame is not None and len(frame.columns):
                        serialized, schema = _serialize_audit(frame)
                        serialized.to_parquet(staging / filename, engine='pyarrow', index=False)
                        auxiliary_schemas[attribute] = {'filename': filename, 'schema': schema}
                serialization_seconds = time.perf_counter()-serialization_started
                LOG.info('[STORE] SERIALIZATION duration=%.3fs', serialization_seconds)
                metadata = {'snapshot_id': sid, 'data_run_id': result.data_run_id, 'request_key': key,
                            'loaded_at': result.loaded_at.isoformat(),
                            'fetched_at': result.fetched_at.isoformat() if result.fetched_at else None,
                            'load_seconds': result.load_seconds,
                            'ttl_seconds': result.ttl_seconds, 'source': result.source,
                            'summary': result.summary, 'storage_schema_version': 4,
                            'raw_schema': raw_schema, 'audit_schema': audit_schema,
                            'auxiliary_schemas': auxiliary_schemas,
                            'sessions_by_ticker': {
                                ticker: [pd.Timestamp(day).date().isoformat() for day in days]
                                for ticker, days in result.sessions_by_ticker.items()
                            }}
                (staging / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=str), encoding='utf-8')
                # Atomically expose directory before committing metadata.
                os.replace(staging, final)
                try:
                    with self._connect() as db:
                        db.execute('BEGIN TRANSACTION')
                        committed_at = datetime.now(timezone.utc)
                        db.execute('''INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                                   [sid, key, metadata['loaded_at'], result.load_seconds,
                                    result.ttl_seconds, result.source,
                                    json.dumps(result.summary, default=str),
                                    str(final.relative_to(self.root)), 'COMMITTED',
                                    committed_at.isoformat()])
                        db.execute('COMMIT')
                except Exception:
                    # Unindexed files are harmless and never returned.
                    raise
            finally:
                if staging.exists():
                    import shutil
                    shutil.rmtree(staging)
        LOG.info('[STORE] COMMITTED snapshot=%s rows=%d', sid, len(result.clean))
        LOG.info('[STORE] DURATION serialization=%.3fs total=%.3fs',
             serialization_seconds, time.perf_counter()-storage_started)
        result.snapshot_id = sid
        result.persistence_status = 'COMMITTED'
        result.committed_at = committed_at
        return sid

    def load_latest(self, key, *, tickers=None, start=None, now=None, on_reject=None) -> DataResult | None:
        """Read the newest usable commit for the supplied exact-scope key(s)."""
        keys = [key] if isinstance(key, str) else list(key)
        now = now or datetime.now(timezone.utc)
        with self._lock:
            with self._connect() as db:
                rows = db.execute('''SELECT snapshot_id, relative_path, loaded_at, load_seconds,
                                     ttl_seconds, source, summary_json, request_key, committed_at
                                     FROM snapshots WHERE request_key IN (SELECT unnest(?))
                                     AND status='COMMITTED'
                                     ORDER BY TRY_CAST(loaded_at AS TIMESTAMPTZ) DESC NULLS LAST,
                                              TRY_CAST(committed_at AS TIMESTAMPTZ) DESC NULLS LAST,
                                              snapshot_id DESC''', [keys]).fetchall()
            for sid, relative, loaded, seconds, ttl, source, summary_json, request_key, committed in rows:
                try:
                    path = (self.root / relative).resolve()
                    if path.parent != self.snapshots or path.name != sid:
                        raise SnapshotIntegrityError('SNAPSHOT_PATH_MISMATCH')
                    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
                    schema_version = metadata.get('storage_schema_version', 1)
                    if type(schema_version) is not int or schema_version not in (1, 2, 3, 4):
                        raise SnapshotIntegrityError('UNSUPPORTED_SCHEMA')
                    timestamp = datetime.fromisoformat(loaded)
                    if timestamp.utcoffset() is None or (tickers is not None and timestamp > now):
                        raise SnapshotIntegrityError('INVALID_LOAD_TIMESTAMP')
                    if not math.isfinite(seconds) or seconds < 0 or ttl not in (900, 1800):
                        raise SnapshotIntegrityError('INVALID_TTL_METADATA')
                    committed_at = datetime.fromisoformat(committed)
                    if committed_at.utcoffset() is None:
                        raise SnapshotIntegrityError('INVALID_COMMIT_TIMESTAMP')
                    summary = json.loads(summary_json)
                    expected = dict(snapshot_id=sid, request_key=request_key, loaded_at=loaded,
                                    load_seconds=seconds, ttl_seconds=ttl, source=source, summary=summary)
                    if any((name in metadata or schema_version == 4) and metadata.get(name) != value
                           for name, value in expected.items()):
                        raise SnapshotIntegrityError('MANIFEST_METADATA_MISMATCH')
                    if schema_version == 4 and not metadata.get('data_run_id'):
                        raise SnapshotIntegrityError('MISSING_RUN_ID')
                    if schema_version >= 2:
                        raw = _restore_raw(path / 'raw.parquet', metadata['raw_schema'])
                        audit = _restore_audit(path / 'audit.parquet', metadata['audit_schema'])
                    else:
                        raw = pd.read_parquet(path / 'raw.parquet')
                        raw.columns = metadata['raw_columns']
                        audit = pd.read_parquet(path / 'audit.parquet')
                    clean = pd.read_parquet(path / 'validated.parquet')
                    if clean.empty or not clean.notna().any().any():
                        raise SnapshotIntegrityError('EMPTY_CLEAN')
                    if tickers is not None:
                        if not clean.columns.is_unique or set(clean.columns) != set(tickers):
                            raise SnapshotIntegrityError('TICKER_SCOPE_MISMATCH')
                        if (not isinstance(clean.index, pd.DatetimeIndex) or clean.index.hasnans
                                or not clean.index.is_unique
                                or clean.index.min().date() < date.fromisoformat(start)):
                            raise SnapshotIntegrityError('DATE_SCOPE_MISMATCH')
                        values = clean.to_numpy(dtype=float, na_value=np.nan)
                        observed = values[~np.isnan(values)]
                        if not np.isfinite(observed).all() or (observed <= 0).any():
                            raise SnapshotIntegrityError('INVALID_CLEAN_PRICE')
                    result = DataResult(raw, clean, audit, summary, timestamp, float(seconds), int(ttl),
                                        source=source, cache_status='DISK_HIT',
                                        persistence_status='COMMITTED', snapshot_id=sid,
                                        data_run_id=metadata.get('data_run_id', sid),
                                        committed_at=committed_at)
                    if metadata.get('fetched_at'):
                        result.fetched_at = datetime.fromisoformat(metadata['fetched_at'])
                        if result.fetched_at.utcoffset() is None:
                            raise SnapshotIntegrityError('INVALID_FETCH_TIMESTAMP')
                    if schema_version >= 3:
                        for attribute, table_metadata in metadata.get('auxiliary_schemas', {}).items():
                            if (attribute not in ('retry_evidence', 'calendar_audit', 'formula_eligibility',
                                                  'anomaly_audit', 'verification_evidence')
                                    or table_metadata['filename'] != f'{attribute}.parquet'):
                                raise SnapshotIntegrityError('INVALID_AUXILIARY_SCHEMA')
                            table_path = path / table_metadata['filename']
                            if not table_path.resolve().is_relative_to(path):
                                raise SnapshotIntegrityError('INVALID_AUXILIARY_PATH')
                            setattr(result, attribute,
                                    _restore_audit(table_path, table_metadata['schema']))
                        result.sessions_by_ticker = {
                            ticker: [date.fromisoformat(day) for day in days]
                            for ticker, days in metadata.get('sessions_by_ticker', {}).items()
                        }
                        if 'formula_audit_cells' in summary:
                            formula = result.formula_eligibility
                            if len(formula) != summary['formula_audit_cells']:
                                raise SnapshotIntegrityError('FORMULA_ELIGIBILITY_COUNT_MISMATCH')
                            for column, count in (('Price_Eligible', 'eligible_prices'),
                                                  ('Return_Eligible', 'formula_eligible_returns')):
                                if count in summary and (column not in formula
                                                         or not pd.api.types.is_bool_dtype(formula[column])
                                                         or int(formula[column].sum()) != summary[count]):
                                    raise SnapshotIntegrityError('FORMULA_ELIGIBILITY_FLAG_MISMATCH')
                    LOG.info('[STORE] RESTORED snapshot=%s', sid)
                    return result
                except Exception as exc:
                    reason = str(exc) if isinstance(exc, SnapshotIntegrityError) else type(exc).__name__
                    LOG.warning('[STORE] BAD_SNAPSHOT snapshot=%s reason=%s', sid, reason)
                    if on_reject is not None:
                        on_reject(sid, reason)
                    continue
        return None

    def list_snapshots(self, limit=30):
        with self._lock:
            with self._connect() as db:
                return db.execute('''SELECT snapshot_id, loaded_at, status, load_seconds, ttl_seconds,
                                     source FROM snapshots ORDER BY committed_at DESC LIMIT ?''', [limit]).df()
