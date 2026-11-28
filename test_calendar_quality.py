from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from calendar_quality import apply_calendar_quality
from data_pipeline import DataResult, safe_session_returns
from trading_calendar import CalendarSnapshot, TradingSession

NY = ZoneInfo('America/New_York')


class FixedCalendarManager:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.calls = 0

    def get_equity_calendar(self, start, end):
        self.calls += 1
        return self.snapshot

    def get_vix_calendar(self, start, end):
        return CalendarSnapshot('VIX_CBOE_DAILY', 'CALENDAR_UNKNOWN',
                                'CBOE_VIX_DAILY_UNVERIFIED', start, end, [])


def _calendar(days, *, start=None, end=None):
    start = start or days[0]
    end = end or days[-1]
    sessions = [TradingSession(day, datetime.combine(day, time(9, 30), NY),
                               datetime.combine(day, time(16), NY), 'REGULAR') for day in days]
    return CalendarSnapshot('US_EQUITY_ALPACA', 'VERIFIED', 'ALPACA_TRADING_CALENDAR',
                            start, end, sessions)


def _result(raw):
    clean = raw.astype(float).reindex(index=pd.DatetimeIndex(sorted(set(raw.index))))
    return DataResult(raw.copy(deep=True), clean, pd.DataFrame(), {'raw_rows': len(raw)},
                      datetime(2026, 1, 8, 22, tzinfo=timezone.utc), .1, 900)


def test_missing_full_session_blocks_next_return_but_keeps_later_valid_return():
    days = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 8)]
    clean = pd.DataFrame({'AAPL': [100.0, np.nan, 110.0, 112.0]},
                         index=pd.to_datetime(days))
    returns = safe_session_returns(clean, {'AAPL': days})['AAPL']

    assert pd.isna(returns.loc['2026-01-06'])
    assert pd.isna(returns.loc['2026-01-07'])
    assert np.isclose(returns.loc['2026-01-08'], 112/110-1)


def test_verified_holiday_is_not_missing_and_return_spans_adjacent_sessions():
    days = [date(2026, 1, 5), date(2026, 1, 7)]
    clean = pd.DataFrame({'AAPL': [100.0, 110.0]}, index=pd.to_datetime(days))
    returns = safe_session_returns(clean, {'AAPL': days})['AAPL']
    assert np.isclose(returns.loc['2026-01-07'], .10)


def test_retry_recovers_price_without_mutating_raw_and_produces_formula_audit():
    days = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 8)]
    raw = pd.DataFrame({'AAPL': [100.0, 110.0, 112.0]},
                       index=pd.to_datetime([days[0], days[2], days[3]]))
    raw_before = raw.copy(deep=True)
    manager = FixedCalendarManager(_calendar(days))
    retry_calls = []

    def retry_fetcher(tickers, start, end):
        retry_calls.append((tickers, start, end))
        assert tickers == ('AAPL',)
        return pd.DataFrame({'Close': [105.0]}, index=pd.to_datetime([days[1]]))

    result = apply_calendar_quality(
        _result(raw), ('AAPL',), '2026-01-05', manager, retry_fetcher,
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc), sleeper=lambda _: None,
    )

    pd.testing.assert_frame_equal(result.raw, raw_before)
    assert result.clean.loc['2026-01-06', 'AAPL'] == 105.0
    assert len(result.retry_evidence) == 1
    assert result.retry_evidence.iloc[0].Result == 'RECOVERED'
    assert np.isclose(result.formula_eligibility.query("Date == @days[1]").iloc[0]['Return'], .05)
    assert np.isclose(result.formula_eligibility.query("Date == @days[2]").iloc[0]['Return'], 110/105-1)
    assert result.summary['retry_requests'] == 1
    assert result.summary['retry_recovered'] == 1
    assert retry_calls == [(('AAPL',), days[1], days[1] + pd.Timedelta(days=1))]


def test_retry_bad_value_is_rejected_by_final_validation():
    days = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)]
    raw = pd.DataFrame({'AAPL': [100.0, 110.0]}, index=pd.to_datetime([days[0], days[2]]))
    manager = FixedCalendarManager(_calendar(days))
    attempts = []

    def invalid_retry(tickers, start, end):
        attempts.append(1)
        return pd.DataFrame({'Close': [-5.0]}, index=pd.to_datetime([days[1]]))

    result = apply_calendar_quality(
        _result(raw), ('AAPL',), '2026-01-05', manager, invalid_retry,
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc), sleeper=lambda _: None,
    )

    assert len(attempts) == 2
    assert result.clean.loc['2026-01-06', 'AAPL'] != -5.0
    assert result.retry_evidence.Result.eq('REJECTED_BY_VALIDATION').all()
    assert (result.calendar_audit.Session_Status == 'UNRESOLVED_MISSING').any()
    assert pd.isna(result.formula_eligibility.query("Date == @days[2]").iloc[0]['Return'])


def test_retry_budget_stops_when_retry_after_exceeds_remaining_budget():
    days = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)]
    raw = pd.DataFrame({'AAPL': [100.0, 110.0]}, index=pd.to_datetime([days[0], days[2]]))
    manager = FixedCalendarManager(_calendar(days))
    clock = [0.0]
    calls = []

    def monotonic():
        return clock[0]

    def sleeper(seconds):
        clock[0] += seconds

    def failed_retry(tickers, start, end):
        calls.append((tickers, start, end))
        error = ConnectionError('rate limited')
        error.headers = {'Retry-After': '20'}
        raise error

    result = apply_calendar_quality(
        _result(raw), ('AAPL',), '2026-01-05', manager, failed_retry,
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc),
        sleeper=sleeper, monotonic=monotonic, retry_budget_seconds=15,
    )
    assert len(calls) == 1
    assert result.summary['retry_requests'] == 1
    assert result.summary['retry_unresolved'] == 1
    assert result.retry_evidence.iloc[0].Retry_After_Seconds == 20.0
    assert result.retry_evidence.iloc[0].Result == 'REQUEST_FAILED:ConnectionError'


def test_unknown_calendar_blocks_formula_and_does_not_retry():
    raw = pd.DataFrame({'^VIX': [20.0, 21.0]}, index=pd.to_datetime(['2026-01-05', '2026-01-06']))
    manager = FixedCalendarManager(_calendar([date(2026, 1, 5), date(2026, 1, 6)]))
    calls = []
    result = apply_calendar_quality(
        _result(raw), ('^VIX',), '2026-01-05', manager,
        lambda *args: calls.append(args),
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc), sleeper=lambda _: None,
    )
    assert calls == []
    assert not result.formula_eligibility.Return_Eligible.any()
    assert result.formula_eligibility.Formula_Block_Reason.eq('CALENDAR_UNKNOWN').all()


def test_unknown_missing_before_first_observation_is_not_assumed_prelisting_or_retried():
    days = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7)]
    raw = pd.DataFrame({'AAPL': [100.0, 101.0]}, index=pd.to_datetime(days[1:]))
    manager = FixedCalendarManager(_calendar(days))
    retry_calls = []
    result = apply_calendar_quality(
        _result(raw), ('AAPL',), '2026-01-05', manager,
        lambda *args: retry_calls.append(args),
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc), sleeper=lambda _: None,
    )
    row = result.calendar_audit.query("Date == @days[0]").iloc[0]
    assert row.Session_Status == 'UNKNOWN_MISSING'
    assert 'PRE_LISTING is not inferred' in row.Evidence
    assert retry_calls == []


def test_retry_keeps_both_attempts_with_duplicate_and_anomaly():
    days = [date(2026, 1, day) for day in (5, 6, 7)]
    raw = pd.DataFrame({'AAPL': [100.0, 105.0]}, index=pd.to_datetime([days[0], days[2]]))
    responses = iter([
        pd.DataFrame({'Close': [101., 102.]}, index=pd.to_datetime([days[1]] * 2)),
        pd.DataFrame({'Close': [160.]}, index=pd.to_datetime([days[1]])),
    ])
    result = apply_calendar_quality(
        _result(raw), ('AAPL',), days[0], FixedCalendarManager(_calendar(days)),
        lambda *_: next(responses), sleeper=lambda _: None,
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc),
    )
    assert result.retry_evidence.Attempt.tolist() == [1, 2]
    assert result.retry_evidence.Result.tolist() == ['DUPLICATE_RESPONSE', 'REJECTED_BY_FINAL_VALIDATION']
    assert result.anomaly_audit.set_index('Session_Date').at[days[1], 'Resolution_Action'] == 'QUARANTINE'
    assert pd.isna(result.clean.loc['2026-01-06', 'AAPL'])
    assert result.clean.loc['2026-01-07', 'AAPL'] == 105
    pd.testing.assert_frame_equal(result.raw, raw)


def test_late_retry_response_is_discarded_for_entire_batch():
    days = [date(2026, 1, day) for day in (5, 6, 7)]
    raw = pd.DataFrame({'AAPL': [100., np.nan, 105.], 'MSFT': [101., np.nan, 106.]},
                       index=pd.to_datetime(days))
    clock = [0.]
    calls = []

    def sleeper(seconds):
        clock[0] += seconds

    def fetcher(tickers, start, end):
        calls.append((tickers, start, end))
        clock[0] += 15
        return pd.DataFrame([[102., 103.]], index=pd.to_datetime([days[1]]),
                            columns=pd.MultiIndex.from_product([['Close'], tickers]))

    result = apply_calendar_quality(
        _result(raw), ('AAPL', 'MSFT'), days[0], FixedCalendarManager(_calendar(days)),
        fetcher, monotonic=lambda: clock[0], sleeper=sleeper,
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc),
    )
    assert len(calls) == 1
    assert calls[0][0] == ('AAPL', 'MSFT')
    assert result.summary['retry_observations_requested'] == 2
    assert result.retry_evidence.Result.tolist() == ['REQUEST_FAILED:TimeoutError'] * 2
    assert result.clean.loc['2026-01-06'].isna().all()


def test_blocking_retry_does_not_hold_caller_until_transport_completes():
    from threading import Event
    from time import monotonic

    import pytest

    from calendar_quality import _fetch_before_deadline

    entered, done, release = Event(), Event(), Event()

    def blocked():
        entered.set()
        release.wait()
        done.set()

    try:
        with pytest.raises(TimeoutError):
            _fetch_before_deadline(blocked, (), monotonic() + .1, monotonic)
        assert entered.is_set()
        assert not done.is_set()
    finally:
        release.set()
        assert done.wait(1)


def test_retry_after_http_date_applies_before_other_ranges_in_same_round():
    days = [date(2026, 1, day) for day in range(5, 10)]
    raw = pd.DataFrame({'AAPL': [100., np.nan, 104., np.nan, 108.]}, index=pd.to_datetime(days))
    base = datetime(2026, 1, 10, 22, tzinfo=timezone.utc)
    clock = [0.]
    calls = []

    def sleeper(seconds):
        clock[0] += seconds

    def fetcher(tickers, start, end):
        calls.append((start, clock[0]))
        if len(calls) == 1:
            error = ConnectionError('rate limited')
            error.headers = {'Retry-After': 'Sat, 10 Jan 2026 22:00:04 GMT'}
            raise error
        return pd.DataFrame({'Close': [102. if start == days[1] else 106.]},
                            index=pd.to_datetime([start]))

    result = apply_calendar_quality(
        _result(raw), ('AAPL',), days[0], FixedCalendarManager(_calendar(days)),
        fetcher, monotonic=lambda: clock[0], sleeper=sleeper,
        now=lambda: base + pd.Timedelta(seconds=clock[0]),
    )
    assert calls == [(days[1], 1.), (days[3], 4.), (days[1], 6.)]
    assert result.retry_evidence.Attempt.tolist() == [1, 1, 2]
    assert result.summary['retry_recovered'] == 2
    assert result.summary['retry_observations_requested'] == 3


def test_anomaly_compares_verified_sessions_but_never_across_missing_session():
    days = [date(2026, 1, day) for day in (5, 6, 7)]
    # The move exceeds the adjacent-session threshold but is within the two-session gap screen.
    raw = pd.DataFrame({'AAPL': [103., 140.]}, index=pd.to_datetime([days[0], days[2]]))
    missing = apply_calendar_quality(
        _result(raw), ('AAPL',), days[0], FixedCalendarManager(_calendar(days)),
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc),
    )
    holiday = apply_calendar_quality(
        _result(raw), ('AAPL',), days[0], FixedCalendarManager(_calendar([days[0], days[2]])),
        now=lambda: datetime(2026, 1, 8, 22, tzinfo=timezone.utc),
    )
    assert missing.clean.loc['2026-01-07', 'AAPL'] == 140.
    assert pd.isna(holiday.clean.loc['2026-01-07', 'AAPL'])
    flagged = holiday.anomaly_audit.set_index('Session_Date').loc[days[2]]
    assert flagged.Detection_Reasons == ('ASSET_THRESHOLD',)
    assert flagged.Resolution_Action == 'QUARANTINE'
    assert not flagged.Price_Eligible and not flagged.Return_Eligible


def test_refresh_preserves_verified_snapshot_if_calendar_lookup_fails(tmp_path):
    from data_pipeline import DataCache
    from storage import SnapshotStore

    days = [date(2026, 1, day) for day in (5, 6, 7)]
    raw = pd.DataFrame({'Close': [100., 101., 102.]}, index=pd.to_datetime(days))
    manager = FixedCalendarManager(_calendar(days))
    store = SnapshotStore(tmp_path)
    cache = DataCache(store=store, calendar_manager=manager)
    fetch = lambda *_args, **_kwargs: raw
    first = cache.get(('AAPL',), days[0], fetcher=fetch)
    manager.snapshot = CalendarSnapshot('US_EQUITY_ALPACA', 'CALENDAR_UNKNOWN', 'ALPACA',
                                        days[0], days[-1], [])
    second = cache.get(('AAPL',), days[0], fetcher=fetch, refresh=True)
    assert second.failure_stage == 'CALENDAR_UNAVAILABLE'
    assert second.cache_status == 'STALE_FALLBACK'
    assert second.sessions_by_ticker == first.sessions_by_ticker
    assert len(store.list_snapshots()) == 1


def test_refresh_does_not_enqueue_retry_while_previous_transport_is_running(monkeypatch):
    from threading import Event, enumerate as threads

    import calendar_quality
    from data_pipeline import DataCache

    monkeypatch.setattr(calendar_quality, 'RETRY_DELAYS_SECONDS', (0., 0.))
    days = [date(2026, 1, day) for day in (5, 6, 7)]
    raw = pd.DataFrame({'Close': [100., 110.]}, index=pd.to_datetime([days[0], days[2]]))
    cache = DataCache(calendar_manager=FixedCalendarManager(_calendar(days)))
    calls = []
    release = Event()

    def fetcher(*args):
        calls.append(args)
        assert release.wait(5)
        return pd.DataFrame({'Close': [105.]}, index=pd.to_datetime([days[1]]))

    def get(*, refresh=True):
        return cache.get(('AAPL',), days[0], refresh=refresh, fetcher=lambda *a, **kw: raw,
                         retry_fetcher=fetcher, retry_budget_seconds=.2)

    try:
        timed_out = get()
        assert timed_out.retry_evidence.Result.tolist() == ['REQUEST_FAILED:TimeoutError']
        for _ in range(2):
            skipped = get()
            assert skipped.summary['retry_requests'] == 0
            assert skipped.summary['retry_observations_requested'] == 0
            assert skipped.summary['retry_skipped_busy_observations'] == 1
            assert skipped.retry_evidence.Attempt.tolist() == [0]
            assert skipped.retry_evidence.Result.tolist() == ['SKIPPED_TRANSPORT_BUSY']
        assert len(calls) == 1
    finally:
        release.set()
        for worker in threads():
            if worker.name == 'market-data-retry':
                worker.join(2)
    cached = get(refresh=False)
    assert cached.cache_status == 'HIT'
    assert pd.Timestamp(days[1]) not in cached.raw.index
    assert pd.isna(cached.clean.loc['2026-01-06', 'AAPL'])
    recovered = get()
    assert len(calls) == 2
    assert recovered.retry_evidence.Result.tolist() == ['RECOVERED']
    assert recovered.clean.loc['2026-01-06', 'AAPL'] == 105.


def test_cboe_vix_dates_allow_yahoo_returns_without_filling_missing_prices(tmp_path):
    from storage import SnapshotStore
    from trading_calendar import TradingCalendarManager

    jan = {day: date(2026, 1, day) for day in (5, 6, 7, 8, 9, 12, 13)}
    raw = pd.DataFrame({'^VIX': [20., 21., 22., 23., 24., 25.]},
                       index=pd.to_datetime([jan[5], jan[6], jan[7], jan[9], jan[12], jan[13]]))
    calendar = TradingCalendarManager(
        tmp_path / 'calendar.duckdb', now=lambda: datetime(2026, 1, 13, 22, tzinfo=timezone.utc),
        vix_fetcher=lambda: tuple(jan[day] for day in (5, 6, 8, 9, 12, 13)),
    )
    result = apply_calendar_quality(
        _result(raw), ('^VIX',), jan[5], calendar,
        retry_fetcher=lambda *_: (_ for _ in ()).throw(AssertionError('equity retry called for VIX')),
        now=calendar.now,
    )
    pd.testing.assert_frame_equal(result.raw, raw)
    assert result.clean['^VIX'].count() == raw['^VIX'].count()
    assert pd.isna(result.clean.at[pd.Timestamp(jan[8]), '^VIX'])
    assert result.sessions_by_ticker['^VIX'] == [jan[day] for day in (5, 6, 8, 9, 12)]
    audit = result.formula_eligibility.set_index('Date')
    assert np.isclose(audit.at[jan[6], 'Return'], 21 / 20 - 1)
    assert np.isclose(audit.at[jan[12], 'Return'], 24 / 23 - 1)
    assert audit.at[jan[9], 'Formula_Block_Reason'] == 'PREVIOUS_SESSION_MISSING'
    assert audit.at[jan[7], 'Formula_Block_Reason'] == 'NO_CBOE_CLOSE_ENTRY'
    assert audit.at[jan[13], 'Formula_Block_Reason'] == 'CALENDAR_UNKNOWN'
    assert result.summary['vix_return_eligible'] == 2
    assert result.retry_evidence.empty
    store = SnapshotStore(tmp_path / 'snapshots')
    key = store.key(('^VIX',), jan[5], .35)
    store.save(result, key)
    restored = store.load_latest(key)
    assert restored.sessions_by_ticker == result.sessions_by_ticker
    pd.testing.assert_frame_equal(restored.formula_eligibility, result.formula_eligibility)


def test_retry_transport_stays_single_across_ten_refreshes_and_concurrent_caches(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event, Lock, enumerate as threads

    import calendar_quality
    from data_pipeline import DataCache

    monkeypatch.setattr(calendar_quality, 'RETRY_DELAYS_SECONDS', (0., 0.))
    days = [date(2026, 1, day) for day in (5, 6, 7)]
    prices = pd.DataFrame({'Close': [100., 110.]}, index=pd.to_datetime([days[0], days[2]]))
    release = Event()
    calls = []
    caches = [DataCache(calendar_manager=FixedCalendarManager(_calendar(days))) for _ in range(3)]

    def blocked(*args):
        calls.append(args)
        assert release.wait(10)
        return pd.DataFrame({'Close': [105.]}, index=pd.to_datetime([days[1]]))

    def refresh(cache, refresh=True):
        return cache.get(('AAPL',), days[0], refresh=refresh, fetcher=lambda *a, **kw: prices,
                         retry_fetcher=blocked, retry_budget_seconds=.15)

    def workers():
        return [worker for worker in threads() if worker.name == 'market-data-retry']

    start_together = Barrier(12)
    first_wave_done = Event()
    first_wave_lock = Lock()
    first_wave_completed = 0

    def concurrent_refresh(cache):
        nonlocal first_wave_completed
        start_together.wait(timeout=5)
        if cache is caches[2]:
            # Keep the selective-retry test inside the two initial transport slots.
            # A separate test checks rejection for a third active initial scope.
            assert first_wave_done.wait(5)
            return refresh(cache)
        try:
            return refresh(cache)
        finally:
            with first_wave_lock:
                first_wave_completed += 1
                if first_wave_completed == 8:
                    first_wave_done.set()

    activity = []
    try:
        first = refresh(caches[0])
        assert first.retry_evidence.Result.tolist() == ['REQUEST_FAILED:TimeoutError']
        activity.append(len(workers()))
        for _ in range(9):
            result = refresh(caches[0])
            assert result.retry_evidence.Result.tolist() == ['SKIPPED_TRANSPORT_BUSY']
            assert result.summary['retry_requests'] == 0
            activity.append(len(workers()))
        assert activity == [1] * 10
        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(concurrent_refresh, caches * 4))
        assert len(results) == 12
        assert all(result.retry_evidence.Result.tolist() == ['SKIPPED_TRANSPORT_BUSY'] for result in results)
        assert sum(result.summary['retry_requests'] for result in results) == 0
        assert len(calls) == len(workers()) == 1
        print('10 sequential Refresh: active_workers=[1,1,1,1,1,1,1,1,1,1], sent=1, skipped=9, timeout=1')
        print('12 callers / 3 DataCache instances in two admission waves: active_workers=1, sent=0, skipped=12')
    finally:
        release.set()
        for worker in workers():
            worker.join(2)

    assert not workers()
    assert len(calls) == 1
    for cache in caches:
        cached = refresh(cache, refresh=False)
        assert cached.cache_status == 'HIT'
        assert pd.Timestamp(days[1]) not in cached.raw.index
        assert pd.isna(cached.clean.loc['2026-01-06', 'AAPL'])
    recovered = refresh(caches[1])
    assert len(calls) == 2
    assert recovered.clean.loc['2026-01-06', 'AAPL'] == 105.
    print('Release: active_workers=0, queued_calls_started=0, late_result_published=0; next explicit Refresh recovered=1')
