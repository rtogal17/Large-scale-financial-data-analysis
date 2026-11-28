import json
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone

duckdb = pytest.importorskip('duckdb')
pytest.importorskip('pyarrow')
from data_pipeline import DataCache, DataResult
from storage import SnapshotStore


def test_disk_roundtrip_duplicates_audit(tmp_path):
    store = SnapshotStore(tmp_path/'store')
    raw = pd.DataFrame([[100., 100.], [101., 101.]],
                       index=pd.to_datetime(['2026-11-19', '2026-11-20']), columns=['AAPL', 'AAPL'])
    clean = pd.DataFrame({'AAPL': [100., 101.]}, index=raw.index)
    audit = pd.DataFrame([{'Date': raw.index[0], 'Ticker': 'AAPL', 'Raw': '[100,100]',
                           'Clean': 100., 'Issue': 'IDENTICAL_DUPLICATES', 'Action': 'REPAIR'}])
    r = DataResult(raw,clean,audit,{'raw_rows':2},datetime.now(timezone.utc),.5,900)
    r.retry_evidence = pd.DataFrame([{
        'Ticker': 'AAPL', 'Date': raw.index[0].date(), 'Source': 'Alpaca', 'Attempt': 1,
        'Result': 'RECOVERED', 'Retry_Value': 100.0,
    }])
    r.calendar_audit = pd.DataFrame([{
        'Ticker': 'AAPL', 'Date': raw.index[0].date(), 'Session_Status': 'RECOVERED',
        'Expected_Observation': True, 'Raw_Present': False, 'Observed_Price': False,
        'Raw': np.nan, 'Calendar_ID': 'US_EQUITY_ALPACA', 'Source': 'Alpaca',
    }]).astype({'Raw': object})
    r.formula_eligibility = pd.DataFrame([{
        'Ticker': 'AAPL', 'Date': raw.index[0].date(), 'Clean': 100.0,
        'Price_Eligible': True, 'Return': np.nan, 'Return_Eligible': False,
        'Formula_Block_Reason': 'NO_PREVIOUS_EXPECTED_SESSION',
    }])
    r.sessions_by_ticker = {'AAPL': [raw.index[0].date(), raw.index[1].date()]}
    key = store.key(('AAPL',), '2026-11-19', .35)
    sid = store.save(r, key)
    restored = SnapshotStore(tmp_path/'store').load_latest(key)
    assert sid and restored.cache_status == 'DISK_HIT'
    assert restored.raw.columns.tolist() == ['AAPL','AAPL']
    pd.testing.assert_frame_equal(restored.clean, clean, check_freq=False)
    assert restored.audit.iloc[0].Action == 'REPAIR'
    pd.testing.assert_frame_equal(restored.retry_evidence, r.retry_evidence)
    pd.testing.assert_frame_equal(restored.calendar_audit, r.calendar_audit)
    pd.testing.assert_frame_equal(restored.formula_eligibility, r.formula_eligibility)
    assert restored.sessions_by_ticker == r.sessions_by_ticker


def test_mixed_audit_raw_roundtrip_preserves_scalar_types(tmp_path):
    store = SnapshotStore(tmp_path/'store')
    index = pd.to_datetime(['2026-11-19', '2026-11-20'])
    raw_index = pd.to_datetime(['2026-11-19', '2026-11-19', '2026-11-20', '2026-11-21'])
    raw = pd.DataFrame({'AAPL': pd.Series([100.0, 'bad', None, np.nan],
                                         index=raw_index, dtype=object)})
    clean = raw.copy()
    clean = pd.DataFrame({'AAPL': [100.0, 101.0]}, index=index)
    audit = pd.DataFrame({
        'Date': [index[0]] * 5,
        'Ticker': ['AAPL'] * 5,
        'Raw': pd.Series([np.float64(150.0), '100.0', None, np.nan, '[100,100]'], dtype=object),
        'Clean': [np.nan, 100.0, np.nan, np.nan, 100.0],
        'Issue': ['LARGE_DAILY_JUMP', 'NUMERIC_STRING', 'MISSING_PRICE',
                  'MISSING_PRICE', 'IDENTICAL_DUPLICATES'],
        'Action': ['FLAG', 'REPAIR', 'RETRY', 'RETRY', 'REPAIR'],
    })
    result = DataResult(raw, clean, audit, {'raw_rows': 2}, datetime.now(timezone.utc), .5, 900)
    key = store.key(('AAPL',), '2026-11-19', .35)

    snapshot_id = store.save(result, key)
    restored = store.load_latest(key)

    assert snapshot_id and restored is not None
    assert [type(value) for value in restored.audit['Raw']] == [
        np.float64, str, type(None), float, str,
    ]
    assert np.isnan(restored.audit['Raw'].iloc[3])
    assert restored.audit['Raw'].iloc[4] == '[100,100]'
    assert restored.raw.index.equals(raw.index)
    assert restored.raw.index.has_duplicates
    assert [type(value) for value in restored.raw['AAPL'].tolist()] == [
        type(value) for value in raw['AAPL'].tolist()
    ]
    assert restored.raw.iloc[1, 0] == 'bad'
    assert restored.raw.iloc[2, 0] is None
    assert np.isnan(restored.raw.iloc[3, 0])
    pd.testing.assert_frame_equal(restored.clean, clean, check_freq=False)

    raw_on_disk = pd.read_parquet(store.snapshots/snapshot_id/'raw.parquet')
    audit_on_disk = pd.read_parquet(store.snapshots/snapshot_id/'audit.parquet')
    assert {'Raw', 'Raw_Type', 'Raw_Numeric'} <= set(raw_on_disk.columns)
    assert raw_on_disk['Raw_Numeric'].dtype == np.dtype('float64')
    assert {'Raw_Type', 'Raw_Numeric'} <= set(audit_on_disk.columns)


def test_legacy_snapshot_without_schema_version_still_loads(tmp_path):
    store = SnapshotStore(tmp_path/'legacy')
    key = store.key(('AAPL',), '2026-11-19', .35)
    snapshot_id = 'legacy-v1'
    directory = store.snapshots/snapshot_id
    directory.mkdir()
    loaded_at = datetime.now(timezone.utc).isoformat()
    raw = pd.DataFrame({'AAPL': [100.0, 101.0]},
                       index=pd.to_datetime(['2026-11-19', '2026-11-20']))
    clean = raw.copy()
    audit = pd.DataFrame([{'Date': '2026-11-19', 'Ticker': 'AAPL', 'Raw': '[100,100]',
                           'Clean': 100.0, 'Issue': 'IDENTICAL_DUPLICATES', 'Action': 'REPAIR'}])
    raw.to_parquet(directory/'raw.parquet', engine='pyarrow')
    clean.to_parquet(directory/'validated.parquet', engine='pyarrow')
    audit.to_parquet(directory/'audit.parquet', engine='pyarrow', index=False)
    (directory/'metadata.json').write_text(json.dumps({'raw_columns': ['AAPL']}), encoding='utf-8')
    with store._connect() as db:
        db.execute('INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                   [snapshot_id, key, loaded_at, .5, 900, 'Yahoo Finance', '{"raw_rows":2}',
                    str(directory.relative_to(store.root)), 'COMMITTED', loaded_at])

    restored = store.load_latest(key)

    assert restored is not None
    assert restored.persistence_status == 'COMMITTED'
    pd.testing.assert_frame_equal(restored.raw, raw)
    pd.testing.assert_frame_equal(restored.clean, clean)


def test_failed_serialization_does_not_commit_or_remove_previous_snapshot(tmp_path):
    store = SnapshotStore(tmp_path/'store')
    key = store.key(('AAPL',), '2026-11-19', .35)
    index = pd.to_datetime(['2026-11-19', '2026-11-20'])
    previous = DataResult(
        pd.DataFrame({'AAPL': [100.0, 101.0]}, index=index),
        pd.DataFrame({'AAPL': [100.0, 101.0]}, index=index),
        pd.DataFrame([{'Raw': 'previous', 'Issue': 'NONE'}]),
        {'raw_rows': 2}, datetime.now(timezone.utc), .5, 900,
    )
    previous_id = store.save(previous, key)

    class UnsupportedValue:
        pass

    invalid = DataResult(
        pd.DataFrame({'AAPL': pd.Series([UnsupportedValue()], dtype=object)}),
        pd.DataFrame({'AAPL': [200.0]}, index=pd.to_datetime(['2026-11-19'])),
        pd.DataFrame([{'Raw': 'new', 'Issue': 'TEST'}]),
        {'raw_rows': 1}, datetime.now(timezone.utc), .5, 900,
    )
    with pytest.raises(TypeError, match='Unsupported Parquet scalar type'):
        store.save(invalid, key)

    restored = store.load_latest(key)
    manifest = store.list_snapshots(limit=10)

    assert restored is not None
    assert restored.raw.iloc[0, 0] == 100.0
    assert manifest.snapshot_id.tolist() == [previous_id]
    assert manifest.status.tolist() == ['COMMITTED']


def test_cache_recovers_from_disk_when_api_fails(tmp_path):
    store = SnapshotStore(tmp_path/'store')
    def ok_fetcher(tickers, **kw):
        idx = pd.date_range('2026-11-18', periods=3)
        return pd.DataFrame({'Close': [100., 101., 102.]}, index=idx)
    first = DataCache(store=store).get(['AAPL'], '2026-11-18', fetcher=ok_fetcher)
    assert first.clean['AAPL'].notna().all()
    def broken_fetcher(*a, **kw):
        raise ConnectionError('offline')
    restored = DataCache(store=SnapshotStore(tmp_path/'store')).get(
        ['AAPL'], '2026-11-18', refresh=True, fetcher=broken_fetcher)
    assert restored.cache_status == 'DISK_STALE_FALLBACK'
    assert restored.failure_stage == 'FETCH_FAILED'
    pd.testing.assert_frame_equal(restored.clean, first.clean, check_freq=False)


def test_storage_failure_serves_ram_until_ttl_and_preserves_old_snapshot(tmp_path, monkeypatch, caplog):
    store = SnapshotStore(tmp_path/'store')
    original_cache = DataCache(store=store)
    original = original_cache.get(
        ['AAPL'], '2026-11-18',
        fetcher=lambda tickers, **kw: pd.DataFrame(
            {'Close': [100.0, 101.0]}, index=pd.date_range('2026-11-18', periods=2)),
    )
    old_snapshot = store.load_latest(store.key(('AAPL',), '2026-11-18', .35))
    assert old_snapshot is not None

    def failed_save(result, key):
        raise OSError('simulated disk failure')

    monkeypatch.setattr(store, 'save', failed_save)
    cache = DataCache(store=store)
    calls = []

    def fresh_fetch(tickers, **kw):
        calls.append(1)
        return pd.DataFrame({'Close': [200.0, 201.0]},
                            index=pd.date_range('2026-11-18', periods=2))

    refreshed = cache.get(['AAPL'], '2026-11-18', refresh=True, fetcher=fresh_fetch)
    repeated = cache.get(['AAPL'], '2026-11-18', fetcher=fresh_fetch)
    disk_snapshot = store.load_latest(store.key(('AAPL',), '2026-11-18', .35))

    assert refreshed.persistence_status == 'FAILED'
    assert refreshed.failure_stage == 'STORAGE_FAILED'
    assert refreshed.clean['AAPL'].iloc[0] == 200.0
    assert repeated.cache_status == 'HIT'
    assert repeated.persistence_status == 'FAILED'
    assert repeated.clean['AAPL'].iloc[0] == 200.0
    assert calls == [1]
    assert disk_snapshot is not None
    assert disk_snapshot.clean['AAPL'].iloc[0] == old_snapshot.clean['AAPL'].iloc[0] == 100.0
    assert '[FETCH] SUCCESS' in caplog.text
    assert '[VALIDATION] SUCCESS' in caplog.text
    assert '[STORE] FAILED status=STORAGE_FAILED' in caplog.text
    assert '[CACHE] READY persistence=FAILED ttl=15min' in caplog.text
    assert '[AVAILABILITY] Serving validated data from RAM' in caplog.text


def test_validation_failure_falls_back_without_publishing_new_data(tmp_path):
    store = SnapshotStore(tmp_path/'store')
    first = DataCache(store=store).get(
        ['AAPL'], '2026-11-18',
        fetcher=lambda tickers, **kw: pd.DataFrame(
            {'Close': [100.0, 101.0]}, index=pd.date_range('2026-11-18', periods=2)),
    )
    cache = DataCache(store=SnapshotStore(tmp_path/'store'))
    calls = []

    def invalid_fetch(tickers, **kw):
        calls.append(1)
        return pd.DataFrame()

    stale = cache.get(['AAPL'], '2026-11-18', refresh=True, fetcher=invalid_fetch)
    still_cached = cache.get(['AAPL'], '2026-11-18', fetcher=invalid_fetch)

    assert stale.cache_status == 'DISK_STALE_FALLBACK'
    assert stale.failure_stage == 'VALIDATION_FAILED'
    assert still_cached.clean['AAPL'].equals(first.clean['AAPL'])
    assert calls == [1]


def test_calendar_snapshot_roundtrip_excludes_non_committed_and_incomplete(tmp_path):
    from datetime import date

    from test_calendar_quality import FixedCalendarManager, _calendar, _result
    from calendar_quality import apply_calendar_quality

    days = [date(2026, 1, day) for day in (5, 6, 7)]
    raw = pd.DataFrame({'AAPL': [100., 110.]}, index=pd.to_datetime([days[0], days[2]]))
    result = apply_calendar_quality(
        _result(raw), ('AAPL',), days[0], FixedCalendarManager(_calendar(days)),
        lambda *_: pd.DataFrame({'Close': [105.]}, index=pd.to_datetime([days[1]])),
        sleeper=lambda _: None,
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc),
    )
    store = SnapshotStore(tmp_path)
    key = store.key(('AAPL',), str(days[0]), .35)
    store.save(result, key)
    staged = store.save(result, key)
    broken = store.save(result, key)
    with store._connect() as db:
        db.execute("""UPDATE snapshots SET status='PENDING', summary_json='{"pending": true}'
                      WHERE snapshot_id=?""", [staged])
    (store.snapshots / broken / 'retry_evidence.parquet').unlink()

    restored = store.load_latest(key)
    assert restored.summary == result.summary
    for attribute in ('raw', 'clean', 'retry_evidence', 'calendar_audit', 'formula_eligibility'):
        pd.testing.assert_frame_equal(getattr(restored, attribute), getattr(result, attribute))
    assert restored.sessions_by_ticker == result.sessions_by_ticker


def test_v2_request_key_is_available_for_stale_fallback(tmp_path):
    store = SnapshotStore(tmp_path)
    request = ('AAPL',), '2026-01-05', .35
    dates = pd.date_range('2026-01-05', periods=2)
    prices = pd.DataFrame({'AAPL': [100., 101.]}, index=dates)
    bundle = DataResult(prices, prices, pd.DataFrame(), {}, datetime.now(timezone.utc), .1, 900)
    sid = store.save(bundle, store.key(*request, schema=2))
    path = store.snapshots / sid / 'metadata.json'
    metadata = json.loads(path.read_text())
    metadata['storage_schema_version'] = 2
    metadata.pop('auxiliary_schemas')
    metadata.pop('sessions_by_ticker')
    path.write_text(json.dumps(metadata))

    def offline(*args, **kwargs):
        raise ConnectionError('offline')

    restored = DataCache(store=store, calendar_manager=object()).get(
        request[0], request[1], fetcher=offline,
    )
    assert restored.cache_status == 'DISK_STALE_FALLBACK'
    assert restored.sessions_by_ticker == {}
    pd.testing.assert_frame_equal(restored.clean, prices, check_freq=False)
