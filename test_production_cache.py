from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Event

import pandas as pd
import pytest

from data_pipeline import DataCache, PipelineStageError
from session_freshness import session_freshness
from storage import SnapshotStore
from test_cache_availability import START, prices, unavailable, until


def test_configuration(monkeypatch):
    for key in ('PORTFOLIO_INITIAL_DEADLINE_SECONDS', 'PORTFOLIO_MAX_RESIDENT_ENTRIES'):
        monkeypatch.delenv(key, raising=False)
    default = DataCache()
    assert (default.initial_deadline, default.max_entries) == (120, 16)
    monkeypatch.setenv('PORTFOLIO_INITIAL_DEADLINE_SECONDS', '42.5')
    monkeypatch.setenv('PORTFOLIO_MAX_RESIDENT_ENTRIES', '3')
    custom = DataCache()
    assert (custom.initial_deadline, custom.max_entries) == (42.5, 3)
    for invalid in (0., -1., float('nan'), float('inf'), True, 'wrong'):
        with pytest.raises(ValueError, match='INITIAL_DEADLINE'):
            DataCache(initial_deadline=invalid)
    for invalid in (0, -1, 1.5, True, '1.5'):
        with pytest.raises(ValueError, match='MAX_RESIDENT'):
            DataCache(max_entries=invalid)


@pytest.mark.parametrize(('completion','accepted'), [(119.999,True),(120.,False),(120.001,False)])
def test_deadline_authorization_at_validation_boundary(tmp_path, completion, accepted):
    tick = [0.]
    store = SnapshotStore(tmp_path)
    cache = DataCache(store, initial_clock=lambda: tick[0])
    def fetch(names, **options):
        tick[0] = completion
        return prices(names, **options)
    if accepted:
        assert cache.get(['AAPL'], START, fetcher=fetch).persistence_status == 'COMMITTED'
    else:
        with pytest.raises(PipelineStageError) as error:
            cache.get(['AAPL'], START, fetcher=fetch)
        assert error.value.stage == 'INITIAL_TIMEOUT'
    until(lambda: not cache.metrics()['active_initial_workers_this_cache'])
    assert len(store.list_snapshots()) == int(accepted)
    assert cache.metrics()['current_cache_entries'] == int(accepted)


def test_authorized_commit_runs_outside_caller_deadline(tmp_path, monkeypatch):
    tick = [0.]
    store = SnapshotStore(tmp_path)
    cache = DataCache(store, initial_clock=lambda: tick[0])
    original = store.save
    def save(*args):
        tick[0] = 121.
        return original(*args)
    monkeypatch.setattr(store, 'save', save)
    result = cache.get(['AAPL'], START, fetcher=prices)
    assert result.persistence_status == 'COMMITTED'
    assert store.list_snapshots().snapshot_id.tolist() == [result.snapshot_id]


def test_process_slots_held_after_timeout_and_no_late_publish(tmp_path):
    store = SnapshotStore(tmp_path)
    seed = DataCache(store)
    old = seed.get(['AAPL'], START, fetcher=prices)
    # Seed a disk-only key to check valid restore while all initial slots are busy.
    disk_only = seed.get(['QQQ'], START, fetcher=prices)
    first = DataCache(store, initial_deadline=.5)
    second = DataCache(initial_deadline=.5)
    third = DataCache(store)
    entered = [Event(), Event()]
    release = Event()
    calls = []
    def blocked(i):
        def fetch(names, **options):
            calls.append(names)
            entered[i].set()
            assert release.wait(10)
            return prices(names, **options) * 2
        return fetch
    with ThreadPoolExecutor(3) as pool:
        a = pool.submit(first.get, ['AAPL'], START, refresh=True, fetcher=blocked(0))
        b = pool.submit(second.get, ['SPY'], START, fetcher=blocked(1))
        try:
            assert all(event.wait(10) for event in entered)
            restored = third.get(['QQQ'], START, fetcher=unavailable)
            assert restored.data_run_id == disk_only.data_run_id
            assert third.get(['QQQ'], START, fetcher=unavailable).cache_status == 'HIT'
            fallback = third.get(['AAPL'], START, refresh=True, fetcher=unavailable)
            assert fallback.failure_stage == 'INITIAL_BUSY' and fallback.data_run_id == old.data_run_id
            stale = a.result(5)
            assert stale.failure_stage == 'INITIAL_TIMEOUT' and stale.snapshot_id == old.snapshot_id
            with pytest.raises(PipelineStageError) as error:
                b.result(5)
            assert error.value.stage == 'INITIAL_TIMEOUT'
            for _ in range(5):
                with pytest.raises(PipelineStageError) as error:
                    third.get(['NVDA'], START, fetcher=unavailable)
                assert error.value.stage == 'INITIAL_BUSY'
            assert first.metrics()['active_initial_workers_this_cache'] == 1
            assert second.metrics()['active_initial_workers_this_cache'] == 1
            assert first.metrics()['pending_initial_workers'] == 0
            assert len(calls) == 2
        finally:
            release.set()
    until(lambda: all(not c.metrics()['active_initial_workers_this_cache'] for c in (first,second)))
    assert len(store.list_snapshots()) == 2
    assert first.metrics()['late_initial_results_discarded'] == 1
    result = third.get(['AAPL'], START, refresh=True, fetcher=prices)
    assert result.cache_status == 'REFRESHED' and result.snapshot_id != old.snapshot_id


def test_same_key_waiters_use_one_generation_deadline():
    tick = [0.]
    entered, release = Event(), Event()
    cache = DataCache(initial_clock=lambda: tick[0])
    count = []
    def fetch(names, **options):
        count.append(names)
        entered.set()
        assert release.wait(10)
        return prices(names, **options)
    with ThreadPoolExecutor(5) as pool:
        first = pool.submit(cache.get, ['AAPL'], START, refresh=True, fetcher=fetch)
        try:
            assert entered.wait(10)
            tick[0] = 119.
            others = [pool.submit(cache.get, ['aapl'], START, refresh=True, fetcher=fetch) for _ in range(4)]
            until(lambda: cache.metrics().get('single_flight_waiters') == 4)
            with cache._lock:
                assert next(iter(cache._flights.values())).deadline == 120
            tick[0] = 120.
        finally:
            release.set()
        for future in [first,*others]:
            with pytest.raises(PipelineStageError) as error:
                future.result(5)
            assert error.value.stage == 'INITIAL_TIMEOUT'
    assert len(count) == 1
    until(lambda: not cache.metrics()['active_initial_workers_this_cache'])


def test_start_failure_releases_admission(monkeypatch):
    import data_pipeline as pipeline

    def broken(**_):
        raise OSError('fixture startup failure')

    cache = DataCache()
    with monkeypatch.context() as patch:
        patch.setattr(pipeline.threading, 'Thread', broken)
        with pytest.raises(PipelineStageError) as error:
            cache.get(['AAPL'], START, fetcher=prices)
        assert error.value.stage == 'INITIAL_START_FAILED'
    assert cache.metrics()['active_initial_workers_this_cache'] == 0
    assert cache.get(['AAPL'], START, fetcher=prices).freshness == 'FRESH'


def test_lru_sixteen_and_recent_access():
    cache = DataCache(max_entries=16)
    for index in range(16):
        cache.get([f'S{index}'], START, fetcher=prices)
    current = cache.get(['S0'], START, fetcher=unavailable)
    cache.get(['S16'], START, fetcher=prices)
    assert cache.metrics()['current_cache_entries'] == 16
    assert cache.metrics()['lru_evictions'] == 1
    assert cache.get(['S0'], START, fetcher=unavailable).data_run_id == current.data_run_id
    with pytest.raises(PipelineStageError):
        cache.get(['S1'], START, fetcher=unavailable)
    assert cache.metrics()['current_cache_entries'] == 16


def test_evicted_snapshot_restore_preserves_active_reference_and_timestamp(tmp_path):
    store = SnapshotStore(tmp_path)
    cache = DataCache(store, max_entries=1)
    first = cache.get(['AAPL'], START, fetcher=prices)
    second = cache.get(['SPY'], START, fetcher=prices)
    restored = cache.get(['AAPL'], START, fetcher=unavailable)
    assert restored.retrieval_source == 'SNAPSHOT'
    assert (restored.snapshot_id, restored.data_run_id, restored.loaded_at) == (
        first.snapshot_id, first.data_run_id, first.loaded_at)
    restored.clean.iat[0,0] = 1.
    assert first.clean.iat[0,0] == 100.
    assert set(store.list_snapshots().snapshot_id) == {first.snapshot_id, second.snapshot_id}
    assert cache.metrics()['logical_batch_fetches'] == 2


@pytest.mark.parametrize(('rolling','end','expected'), [
    (False,'2025-01-10',1), (True,None,'UNKNOWN'), (False,None,'UNKNOWN'),
])
def test_session_warning_counts_completed_only(rolling, end, expected):
    now = datetime(2025, 1, 13, 15, tzinfo=timezone.utc)
    result = DataCache().get(['AAPL'], START, fetcher=prices)
    result.calendar_audit = pd.DataFrame({
        'Ticker':['AAPL']*8,
        'Date': pd.date_range('2025-01-06', periods=8),
        'Session_Status':['EXPECTED_SESSION','EXPECTED_SESSION','MARKET_HOLIDAY',
                          'EXPECTED_SESSION','EXPECTED_SESSION','NON_TRADING_DAY',
                          'NON_TRADING_DAY','SESSION_INCOMPLETE'],
        'Expected_Observation':[True,True,False,True,True,False,False,False],
    })
    result.formula_eligibility = pd.DataFrame({
        'Ticker':['AAPL']*3, 'Date':['2025-01-06','2025-01-09','2025-01-10'],
        'Price_Eligible':[True]*3,
    })
    row = session_freshness(result, start=START, end=end, rolling=rolling, now=now)[0]
    assert row['Missing expected sessions'] == expected
    assert row['Latest eligible observation'] == '2025-01-10'


def test_two_initial_generations_share_one_selective_worker(monkeypatch):
    import calendar_quality
    from threading import enumerate as live_threads
    from datetime import date
    from test_calendar_quality import FixedCalendarManager, _calendar

    monkeypatch.setattr(calendar_quality, 'RETRY_DELAYS_SECONDS', (0., 0.))
    dates = [date(2025,1,day) for day in (6,7,8)]
    manager = FixedCalendarManager(_calendar(dates))
    first, second = DataCache(calendar_manager=manager), DataCache(calendar_manager=manager)
    entered, release = Event(), Event()
    def gap(*_args, **_kwargs):
        return pd.DataFrame({'Close':[100.,102.]}, index=pd.to_datetime([dates[0],dates[2]]))
    def retry(*_args):
        entered.set()
        assert release.wait(10)
        return pd.DataFrame({'Close':[101.]}, index=pd.to_datetime([dates[1]]))

    with ThreadPoolExecutor(2) as callers:
        one = callers.submit(first.get, ['AAPL'], START, fetcher=gap, retry_fetcher=retry,
                             retry_budget_seconds=1.)
        try:
            assert entered.wait(10)
            two = callers.submit(second.get, ['SPY'], START, fetcher=gap, retry_fetcher=retry)
            blocked = two.result(5)
            assert blocked.retry_evidence.Result.tolist() == ['SKIPPED_TRANSPORT_BUSY']
            workers = [worker for worker in live_threads() if worker.name == 'market-data-retry']
            assert len(workers) == 1
            assert one.result(5).retry_evidence.Result.tolist() == ['REQUEST_FAILED:TimeoutError']
        finally:
            release.set()
            for worker in live_threads():
                if worker.name == 'market-data-retry':
                    worker.join(5)
    assert not any(worker.name in ('market-data-retry','market-initial-fetch') for worker in live_threads())


def test_expired_older_worker_cannot_overwrite_newer_committed_snapshot(tmp_path):
    store = SnapshotStore(tmp_path)
    first = DataCache(store, initial_deadline=.5)
    second = DataCache(store)
    entered, release = Event(), Event()
    def held(names, **options):
        entered.set()
        assert release.wait(10)
        return prices(names, **options) * 9
    with ThreadPoolExecutor(1) as pool:
        caller = pool.submit(first.get, ['AAPL'], START, fetcher=held)
        try:
            assert entered.wait(10)
            with pytest.raises(PipelineStageError) as error:
                caller.result(5)
            assert error.value.stage == 'INITIAL_TIMEOUT'
            newer = second.get(['AAPL'], START, refresh=True, fetcher=prices)
            assert newer.persistence_status == 'COMMITTED'
            assert first.metrics()['active_initial_workers_this_cache'] == 1
        finally:
            release.set()
    until(lambda: not first.metrics()['active_initial_workers_this_cache'])
    assert store.list_snapshots().snapshot_id.tolist() == [newer.snapshot_id]
    assert first.get(['AAPL'], START, fetcher=unavailable).data_run_id == newer.data_run_id
