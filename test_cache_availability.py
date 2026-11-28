from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import errno
import json
from threading import Barrier, Event
from time import monotonic

import numpy as np
import pandas as pd
import pytest

import data_pipeline as pipeline
from data_pipeline import DataCache, PipelineStageError
from market_sources import provider_id
from storage import SnapshotStore


START = '2025-01-06'
DAYS = pd.date_range(START, periods=3)


def prices(names, **_):
    columns = pd.MultiIndex.from_product([['Close'], names])
    return pd.DataFrame(np.tile([100., 101., 102.], (len(names), 1)).T,
                        index=DAYS, columns=columns)


def unavailable(*_args, **_kwargs):
    raise ConnectionError('fixture')


def until(predicate):
    deadline = monotonic() + 10
    while not predicate():
        assert monotonic() < deadline
        Event().wait(.002)


@pytest.mark.parametrize(('seconds', 'ttl'), [(0, 900), (59.999, 900), (60, 1800),
                                                   (60.001, 1800), (99, 1800)])
def test_load_duration_threshold(monkeypatch, seconds, ttl):
    from types import SimpleNamespace

    # Only the initial loader is exercised here. Calendar-inclusive timing has its own pipeline.
    ticks = iter([0., 0., seconds, seconds, seconds, seconds])
    monkeypatch.setattr(pipeline, 'time', SimpleNamespace(perf_counter=lambda: next(ticks)))
    result = pipeline.perform_download(('AAPL',), START, prices)
    assert result.ttl_seconds == ttl and result.load_seconds == seconds


@pytest.mark.parametrize('ttl', [900, 1800])
def test_monotonic_age_and_exact_boundary_after_backward_wall_jump(monkeypatch, ttl):
    from types import SimpleNamespace

    wall = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    ticks = [0.]
    original = pipeline.perform_download
    calls = []

    class Wall(datetime):
        @classmethod
        def now(cls, tz=None):
            return wall[0]
    monkeypatch.setattr(pipeline, 'datetime', Wall)
    from time import perf_counter
    monkeypatch.setattr(pipeline, 'time', SimpleNamespace(monotonic=lambda: ticks[0],
                                                         perf_counter=perf_counter))

    def load(*args, **kwargs):
        result = original(*args, **kwargs)
        result.ttl_seconds = ttl
        calls.append(result.data_run_id)
        return result
    monkeypatch.setattr(pipeline, 'perform_download', load)

    cache = DataCache()
    first = cache.get(('AAPL',), START, fetcher=prices)
    wall[0] -= timedelta(hours=1)
    for age in (ttl-1, ttl-.001):
        ticks[0] = age
        hit = cache.get(('AAPL',), START, fetcher=prices)
        assert hit.cache_status == 'HIT' and hit.age_seconds == age
        assert hit.loaded_at == first.loaded_at and hit.fetched_at == first.fetched_at
    ticks[0] = ttl
    stale = cache.get(('AAPL',), START, fetcher=unavailable)
    assert stale.age_seconds == ttl and stale.freshness == 'STALE_FALLBACK'
    ticks[0] = ttl+.001
    refreshed = cache.get(('AAPL',), START, fetcher=prices)
    assert refreshed.data_run_id != first.data_run_id and len(calls) == 2
    assert cache.metrics()['expired_lookups'] == 2


@pytest.mark.parametrize(('feed', 'adjustment', 'start', 'names'), [
    ('sip', 'all', START, ('AAPL', 'SPY')),
    ('iex', 'raw', START, ('AAPL', 'SPY')),
    ('iex', 'all', '2025-01-07', ('AAPL', 'SPY')),
    ('iex', 'all', START, ('AAPL', 'SPY', '^VIX')),
    ('iex', 'all', START, ('AAPL',)),
])
def test_exact_scope_and_symbol_normalization(feed, adjustment, start, names):
    cache = DataCache()
    first = cache.get([' AAPL', 'spy', 'aapl'], START, source_id=provider_id(), fetcher=prices)
    same = cache.get(['SPY', 'AAPL'], START, source_id=provider_id(), fetcher=unavailable)
    assert same.data_run_id == first.data_run_id
    assert first.clean.columns.tolist() == same.clean.columns.tolist() == ['AAPL', 'SPY']
    changed = cache.get(names, start, source_id=provider_id(feed, adjustment), fetcher=prices)
    assert changed.data_run_id != first.data_run_id


@pytest.mark.parametrize('callers', [2, 5, 10, 20])
@pytest.mark.parametrize('fail', [False, True])
def test_same_key_shares_generation_and_no_retry_storm(callers, fail):
    cache = DataCache(waiter_timeout=10)
    entered, release = Event(), Event()
    gate = Barrier(callers)
    logical = []

    def fetch(names, **kwargs):
        logical.append(names)
        entered.set()
        assert release.wait(10)
        return unavailable() if fail else prices(names, **kwargs)

    def lookup():
        gate.wait(10)
        if fail:
            with pytest.raises(PipelineStageError) as error:
                cache.get(('AAPL',), START, fetcher=fetch)
            return error.value.stage
        return cache.get(('AAPL',), START, fetcher=fetch)

    with ThreadPoolExecutor(callers) as pool:
        futures = [pool.submit(lookup) for _ in range(callers)]
        try:
            assert entered.wait(10)
            until(lambda: cache.metrics().get('single_flight_waiters') == callers-1)
        finally:
            release.set()
        results = [future.result(10) for future in futures]
    assert len(logical) == 1 and cache.metrics()['active_generations'] == 0
    assert cache.metrics()['fresh_hit_rate'] == 0.
    if fail:
        assert results == ['FETCH_FAILED']*callers
        assert cache.get(('AAPL',), START, fetcher=prices).freshness == 'FRESH'
    else:
        assert len({result.data_run_id for result in results}) == 1
        assert sum(result.shared_fetch for result in results) == callers-1
        results[0].clean.iloc[0, 0] = 999.
        assert all(result.clean.iloc[0, 0] == 100. for result in results[1:])


def test_refresh_reserves_generation_after_normal_fetch_and_shared_join():
    cache = DataCache(waiter_timeout=10)
    normal_entered, normal_release = Event(), Event()
    refresh_entered, refresh_release = Event(), Event()
    calls = []

    def normal(names, **options):
        calls.append('normal')
        normal_entered.set()
        assert normal_release.wait(10)
        return prices(names, **options)

    def refresh(names, **options):
        calls.append('refresh')
        refresh_entered.set()
        assert refresh_release.wait(10)
        return prices(names, **options) + 100.

    with ThreadPoolExecutor(4) as pool:
        first = pool.submit(cache.get, ('AAPL',), START, fetcher=normal)
        try:
            assert normal_entered.wait(10)
            second = pool.submit(cache.get, ('AAPL',), START, refresh=True, fetcher=refresh)
            until(lambda: cache.metrics()['active_generations'] == 2)
            third = pool.submit(cache.get, ('AAPL',), START, refresh=True, fetcher=refresh)
            fourth = pool.submit(cache.get, ('AAPL',), START, fetcher=normal)
            until(lambda: cache.metrics().get('single_flight_waiters') == 2)
            assert not refresh_entered.is_set()
            normal_release.set()
            assert refresh_entered.wait(10)
        finally:
            normal_release.set()
            refresh_release.set()
        assert first.result(10).clean.iloc[0, 0] == 100.
        forced = second.result(10)
        assert forced.cache_status == 'REFRESHED'
        assert forced.clean.iloc[0, 0] == 200.
        assert {third.result(10).data_run_id, fourth.result(10).data_run_id} == {forced.data_run_id}
    assert calls == ['normal', 'refresh']
    assert cache.get(('AAPL',), START, fetcher=unavailable).data_run_id == forced.data_run_id
    newer = cache.get(('AAPL',), START, refresh=True, fetcher=prices)
    assert newer.data_run_id != forced.data_run_id


def test_different_keys_are_concurrent_and_waiter_timeout_does_not_cancel():
    cache = DataCache(waiter_timeout=.01)
    entered, release = Event(), Event()
    gate = Barrier(2)

    def load(names, **options):
        gate.wait(10)
        entered.set()
        assert release.wait(10)
        return prices(names, **options)

    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(cache.get, ('AAPL',), START, fetcher=load)
        two = pool.submit(cache.get, ('SPY',), START, fetcher=load)
        try:
            assert entered.wait(10)
            with pytest.raises(PipelineStageError, match='still running') as error:
                cache.get(('AAPL',), START, fetcher=unavailable)
            assert error.value.stage == 'WAIT_TIMEOUT'
            assert cache.metrics()['active_generations'] == 2
        finally:
            release.set()
        assert one.result(10).data_run_id != two.result(10).data_run_id
    assert cache.metrics()['active_generations'] == 0
    assert cache.metrics()['single_flight_timeouts'] == 1


def test_unexpected_leader_exception_clears_generation(monkeypatch):
    cache = DataCache()
    with monkeypatch.context() as patch:
        def broken(*_args, **_kwargs):
            raise AssertionError('fixture')
        patch.setattr(pipeline, 'perform_download', broken)
        with pytest.raises(AssertionError, match='fixture'):
            cache.get(('AAPL',), START, fetcher=prices)
    assert cache.metrics()['active_generations'] == 0
    assert cache.get(('AAPL',), START, fetcher=prices).freshness == 'FRESH'


def test_miss_does_not_expose_nested_raw_audit_or_summary(monkeypatch):
    def load(*_args, **_kwargs):
        clean = pd.DataFrame({'AAPL': [100., 101., 102.]}, index=DAYS)
        raw = clean.astype(object)
        raw.iat[0, 0] = [100.]
        audit = pd.DataFrame({'Raw': [[100., 102.]]})
        return pipeline.DataResult(raw, clean, audit, {'nested': {'list': [1]}},
                                   datetime.now(timezone.utc), .2, 900)
    monkeypatch.setattr(pipeline, 'perform_download', load)
    cache = DataCache()
    first = cache.get(('AAPL',), START, fetcher=prices)
    first.raw.iat[0, 0].append(999)
    first.audit.iat[0, 0].append(999)
    first.summary['nested']['list'].append(999)
    first.clean.iloc[0, 0] = 2000
    second = cache.get(('AAPL',), START, fetcher=unavailable)
    assert second.raw.iat[0, 0] == [100.]
    assert second.audit.iat[0, 0] == [100., 102.]
    assert second.summary['nested']['list'] == [1]
    assert second.clean.iat[0, 0] == 100.


@pytest.mark.parametrize('defect', ['manifest', 'schema', 'missing', 'parquet', 'timestamp', 'tickers', 'date'])
def test_invalid_newest_snapshot_is_rejected_and_previous_restored(tmp_path, defect):
    store = SnapshotStore(tmp_path)
    cache = DataCache(store=store)
    first = cache.get(('AAPL',), START, fetcher=prices)
    latest = cache.get(('AAPL',), START, refresh=True, fetcher=prices)
    directory = store.snapshots / latest.snapshot_id
    path = directory / 'metadata.json'
    if defect == 'missing':
        (directory / 'validated.parquet').unlink()
    elif defect == 'parquet':
        (directory / 'validated.parquet').write_bytes(b'not parquet')
    elif defect in ('tickers', 'date'):
        clean = latest.clean.copy()
        if defect == 'tickers':
            clean.columns = ['MSFT']
        else:
            clean.index -= timedelta(days=10)
        clean.to_parquet(directory / 'validated.parquet')
    else:
        meta = json.loads(path.read_text())
        if defect == 'manifest':
            meta['request_key'] = store.key(('MSFT',), START, .35)
        elif defect == 'schema':
            meta['storage_schema_version'] = 99
        else:
            with store._connect() as db:
                db.execute("UPDATE snapshots SET loaded_at=? WHERE snapshot_id=?",
                           ['2099-01-01T00:00:00+00:00', latest.snapshot_id])
        path.write_text(json.dumps(meta))
    restored_cache = DataCache(store=SnapshotStore(tmp_path))
    restored = restored_cache.get(('AAPL',), START, fetcher=unavailable)
    assert restored.snapshot_id == first.snapshot_id and restored.data_run_id == first.data_run_id
    assert restored.retrieval_source == 'SNAPSHOT' and restored.freshness == 'FRESH'
    assert restored.loaded_at == first.loaded_at and restored.committed_at == first.committed_at
    assert restored_cache.metrics()['snapshot_rejections'] == 1
    assert restored_cache.metrics()['fresh_hit_rate'] == 0


@pytest.mark.parametrize('kind', ['OPEN', 'QUERY', 'PERMISSION', 'DISK_FULL', 'COMMIT'])
def test_storage_fault_keeps_ram_and_no_false_commit(tmp_path, monkeypatch, kind):
    store = SnapshotStore(tmp_path)
    original = DataCache(store=store).get(('AAPL',), START, fetcher=prices)
    connect = store._connect

    def broken_connect():
        raise OSError('fixture open')

    class FailingQuery:
        def __enter__(self):
            self.db = connect()
            return self
        def __exit__(self, *_):
            self.db.close()
        def execute(self, query, args=None):
            if ('SELECT snapshot_id' in query and kind == 'QUERY') or query == 'COMMIT':
                raise OSError('fixture query')
            return self.db.execute(query, args or [])

    with monkeypatch.context() as patch:
        if kind == 'OPEN':
            patch.setattr(store, '_connect', broken_connect)
        elif kind in ('QUERY', 'COMMIT'):
            patch.setattr(store, '_connect', FailingQuery)
        else:
            def broken_save(*_):
                if kind == 'PERMISSION':
                    raise PermissionError('fixture permissions')
                raise OSError(errno.ENOSPC, 'fixture disk full')
            patch.setattr(store, 'save', broken_save)
        cache = DataCache(store=store)
        result = cache.get(('AAPL',), START, refresh=True, fetcher=prices)
        assert result.persistence_status == 'FAILED' and result.snapshot_id is None
        assert result.freshness == 'FRESH'
        hit = cache.get(('AAPL',), START, fetcher=unavailable)
        assert hit.data_run_id == result.data_run_id
        assert cache.metrics()['logical_batch_fetches'] == 1
    assert store.list_snapshots().snapshot_id.tolist() == [original.snapshot_id]


def test_recovery_prefers_newer_compatible_disk_over_older_ram(tmp_path):
    store = SnapshotStore(tmp_path)
    old_cache = DataCache(store=store)
    old = old_cache.get(('AAPL',), START, fetcher=prices)
    new = DataCache(store=store).get(('AAPL',), START, refresh=True, fetcher=prices)
    recovered = old_cache.get(('AAPL',), START, refresh=True, fetcher=unavailable)
    assert recovered.snapshot_id == new.snapshot_id != old.snapshot_id
    assert recovered.freshness == 'STALE_FALLBACK' and recovered.retrieval_source == 'SNAPSHOT'
    with pytest.raises(PipelineStageError, match='fixture'):
        old_cache.get(('AAPL',), START, source_id=provider_id('sip'), fetcher=unavailable)


def test_forward_wall_correction_does_not_stop_monotonic_expiration(monkeypatch):
    from types import SimpleNamespace

    wall = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    tick = [0.]

    class Wall(datetime):
        @classmethod
        def now(cls, tz=None):
            return wall[0]

    monkeypatch.setattr(pipeline, 'datetime', Wall)
    monkeypatch.setattr(pipeline, 'time', SimpleNamespace(monotonic=lambda: tick[0]))
    result = pipeline.DataResult(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {},
                                 wall[0], .2, 900)
    entry = pipeline._CacheEntry.create(result)
    wall[0] = wall[0].astimezone(timezone(timedelta(hours=7)))
    assert entry.age() == 0.
    wall[0] += timedelta(seconds=899)
    assert entry.age() == 899.
    wall[0] -= timedelta(seconds=899)
    tick[0] = 2.
    assert entry.age() == 901.
