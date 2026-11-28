from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from anomaly_quality import BarEvidence, ohlc_status, rolling_mad
from calendar_quality import apply_calendar_quality
from data_pipeline import DataCache, safe_session_returns, validate_prices
from storage import SnapshotStore
from test_calendar_quality import FixedCalendarManager, _calendar, _result
from trading_calendar import CalendarSnapshot


def bars(ticker, op, high, low, basis=None, *, ohlc_basis=None, feed=None, volume=None):
    vix = ticker == '^VIX'
    basis = basis or ('yahoo_unadjusted' if vix else 'all')
    return BarEvidence('Yahoo Finance' if vix else 'Alpaca', basis,
                       feed or ('yahoo' if vix else 'iex'), op, high, low, volume,
                       ohlc_basis or basis)


def prepared(ticker, values):
    index = pd.bdate_range('2025-01-06', periods=len(values))
    dates = tuple(index.date)
    raw = pd.DataFrame({ticker: values}, index=index)

    class Manager(FixedCalendarManager):
        def get_vix_calendar(self, start, end):
            return CalendarSnapshot('VIX_CBOE_DAILY', 'PARTIALLY_VERIFIED',
                                    'CBOE_FIXTURE', start, dates[-1], [], published_dates=dates)

    return dates, raw, Manager(_calendar(dates))


def run(ticker, values, *, original=None, verification=None, event=None, **kwargs):
    dates, raw, calendar = prepared(ticker, values)
    target = dates[-2]
    if original:
        raw.attrs['bar_evidence'] = {(ticker, target): original}
    calls = []

    def verify(names, start, end):
        calls.append((names, start, end))
        if callable(verification):
            return verification(names, start, end)
        value, bar = verification
        response = pd.DataFrame({'Close': [value]}, index=pd.to_datetime([target]))
        response.attrs['bar_evidence'] = {(ticker, target): bar}
        if event:
            response.attrs['corporate_actions'] = {(ticker, target): event}
        return response
    now = datetime.combine(dates[-1] + timedelta(days=1), datetime.min.time(), timezone.utc)
    result = apply_calendar_quality(_result(raw), (ticker,), dates[0], calendar,
                                    verification_fetcher=verify if verification is not None else None,
                                    now=lambda: now, sleeper=lambda _: None, **kwargs)
    return result, result.anomaly_audit.set_index('Session_Date').loc[target], calls


@pytest.mark.parametrize('value,issue', [
    (-1, 'NON_POSITIVE_PRICE'), (0, 'NON_POSITIVE_PRICE'), (np.inf, 'NON_FINITE_PRICE'),
    (-np.inf, 'NON_FINITE_PRICE'), ('nope', 'INVALID_FORMAT'), (True, 'INVALID_FORMAT'),
    (None, 'MISSING_PRICE'),
])
def test_structural_issues_and_raw_preservation(value, issue):
    frame = pd.DataFrame({'AAPL': [100., value]}, index=pd.date_range('2025-01-06', periods=2))
    raw, clean, audit, _ = validate_prices(frame, ('AAPL',), structural_only=True, log=False)
    pd.testing.assert_frame_equal(raw, frame)
    assert audit['Issue'].tolist() == [issue]
    assert pd.isna(clean.iloc[-1, 0])


@pytest.mark.parametrize('prices,issue,valid', [
    ([100., 100.], 'DUPLICATE_IDENTICAL', True),
    ([100., 101.], 'DUPLICATE_CONFLICTING', False),
])
def test_duplicate_evidence(prices, issue, valid):
    frame = pd.DataFrame({'AAPL': prices}, index=pd.to_datetime(['2025-01-06'] * 2))
    raw, clean, audit, _ = validate_prices(frame, ('AAPL',), structural_only=True, log=False)
    assert len(raw) == 2
    assert audit['Issue'].tolist() == [issue]
    assert bool(clean.notna().iat[0, 0]) is valid


@pytest.mark.parametrize('ticker,change,threshold', [
    ('AAPL', .25, .25), ('AAPL', -.25, .25), ('SPY', .15, .15), ('SPY', -.15, .15),
    ('^VIX', .50, .50), ('^VIX', -.50, .50), ('CUSTOM', .35, .35),
])
def test_threshold_is_inclusive_in_both_directions(ticker, change, threshold):
    result, row, _ = run(ticker, [100., 100 * (1 + change), 104.])
    assert row.Asset_Threshold == threshold
    assert 'ASSET_THRESHOLD' in row.Detection_Reasons
    assert row.Resolution_Action == 'QUARANTINE'
    assert not row.Price_Eligible and not row.Return_Eligible
    assert result.clean[ticker].iloc[-1] == 104.
    assert not result.formula_eligibility.iloc[-1].Return_Eligible
    if ticker == 'CUSTOM':
        assert row.Asset_Type == 'UNKNOWN' and 'No trusted' in row.Asset_Classification_Reason


def test_vix_between_35_and_50_is_eligible():
    result, row, calls = run('^VIX', [20., 28., 28.1])
    assert row.Return_Eligible and row.OHLC_Status == 'NOT_AVAILABLE'
    assert row.Detection_Reasons == ()
    assert not calls and result.summary['anomaly_candidates'] == 0


@pytest.mark.parametrize('ticker,values,op', [
    ('AAPL', [100., 140., 141.], 136.), ('^VIX', [20., 32., 32.2], 30.),
])
def test_verified_extreme_requires_substantive_support(ticker, values, op):
    bar = bars(ticker, op, values[-2]*1.01, op*.99, volume=0)
    result, row, calls = run(ticker, values, original=bar, verification=(values[-2], bar))
    assert len(calls) == 1
    assert row.Resolution_Status == 'VERIFIED_EXTREME'
    assert 'OPEN_CORROBORATES_DIRECTION_AND_MAGNITUDE' in row.Verification_Evidence
    assert row.Return_Eligible and result.clean.iloc[-2, 0] == values[-2]


def test_repeat_match_is_insufficient_when_open_does_not_support_move():
    bar = bars('AAPL', 100., 145., 99.)
    result, row, _ = run('AAPL', [100., 140., 141.], original=bar, verification=(140., bar))
    assert row.Verification_Status == 'INSUFFICIENT_EVIDENCE'
    assert 'SOURCE_REPEATED_MATCH' in row.Verification_Evidence
    assert pd.isna(result.clean.iloc[-2, 0])


@pytest.mark.parametrize('kind,basis', [('forward_split', 'split'), ('reverse_split', 'all'),
                                      ('cash_dividend', 'dividend')])
def test_corporate_action_same_adjustment_never_rescales(kind, basis):
    bar = bars('AAPL', 100., 141., 99., basis)
    result, row, _ = run('AAPL', [100., 140., 141.], original=bar, verification=(140., bar),
                        event={'kind': kind, 'id': 'fixture', 'source': 'Alpaca'})
    assert row.Resolution_Status == 'CORPORATE_ACTION'
    assert result.clean.iloc[-2, 0] == 140.
    assert row.Corporate_Action['id'] == 'fixture'


def test_adjustment_mismatch_is_blocked_and_vix_ignores_corporate_events():
    bar = bars('AAPL', 130., 145., 129., 'all', ohlc_basis='raw')
    assert ohlc_status(bar, 140.) == 'ADJUSTMENT_BASIS_MISMATCH'
    _, row, _ = run('AAPL', [100., 140., 141.], original=bar,
                    verification=(140., bars('AAPL', 130., 145., 129., 'raw')))
    assert row.Resolution_Status == 'INVALID_DATA'
    assert row.Verification_Status == 'CONTEXT_NOT_CONFIRMED'
    vix = bars('^VIX', 20., 33., 19.)
    _, row, _ = run('^VIX', [20., 32., 33.], original=vix, verification=(32., vix),
                    event={'kind': 'forward_split', 'id': 'ignored', 'source': 'Alpaca'})
    assert row.Corporate_Action is None and row.Resolution_Action == 'QUARANTINE'


def test_correction_recomputes_neighbor_without_duplicate_verification(tmp_path):
    bar = bars('AAPL', 101., 106., 99.)
    result, row, calls = run('AAPL', [100., 1000., 105.], original=bar, verification=(102., bar))
    assert calls[0][1] == pd.Timestamp('2025-01-07').date() and len(calls) == 1
    assert row.Resolution_Status == 'CORRECTED_ERROR'
    assert row.Raw_Price == 1000. and row.Verification_Value == row.Clean_Price == 102.
    assert result.raw.iloc[-2, 0] == 1000. and result.clean.iloc[-1, 0] == 105.
    assert result.formula_eligibility.iloc[-1].Return == pytest.approx(105 / 102 - 1)
    store = SnapshotStore(tmp_path)
    key = store.key(('AAPL',), '2025-01-06', .35)
    store.save(result, key)
    restored = store.load_latest(key)
    for attribute in ('raw', 'clean', 'anomaly_audit', 'verification_evidence'):
        pd.testing.assert_frame_equal(getattr(restored, attribute), getattr(result, attribute))


def test_mad_calculation_and_unavailable_cases():
    history = np.linspace(-.005, .008, 60)
    median = np.median(history)
    mad = np.median(np.abs(history - median))
    assert rolling_mad(history, .035) == pytest.approx((60, median, mad, .6745 * (.035-median)/mad, 'MAD_AVAILABLE'))
    assert rolling_mad([.01] * 19, .035)[-1] == 'MAD_UNAVAILABLE'
    assert rolling_mad([.01] * 20, .035)[-1] == 'MAD_DEGENERATE'
    assert rolling_mad([.01 + i*1e-13 for i in range(20)], .035)[-1] == 'MAD_DEGENERATE'


def test_mad_only_flags_below_threshold_without_using_future_or_quarantine():
    changes = np.tile([-.002, .001, .003, -.001, .002], 15)
    history = 100 * np.r_[1., np.cumprod(1. + changes)]
    values = [*history, history[-1]*1.10, history[-1]*1.001]
    result, row, _ = run('AAPL', values)
    assert row.Reference_Observation_Count == 60
    assert row.Detection_Reasons == ('ROLLING_MAD',)
    median = np.median(changes[-60:])
    mad = np.median(np.abs(changes[-60:] - median))
    assert row.Modified_Z_Score == pytest.approx(0.6745*(.10-median)/mad)
    _, changed_future, _ = run('AAPL', [*values[:-1], 10000.])
    assert changed_future.Modified_Z_Score == row.Modified_Z_Score
    later = result.anomaly_audit.iloc[-1]
    assert pd.isna(later.Observed_Return)
    assert later.Reference_Observation_Count == 59


def test_unknown_calendar_does_not_create_return_or_call_verification():
    dates, raw, _ = prepared('^VIX', [20., 100., 102.])
    manager = FixedCalendarManager(_calendar(dates))
    called = []
    result = apply_calendar_quality(_result(raw), ('^VIX',), dates[0], manager,
                                    verification_fetcher=lambda *args: called.append(args))
    assert not called
    assert result.formula_eligibility.Return_Eligible.sum() == 0


def test_timeout_never_publishes_late_verification():
    clock = [0.]

    def late(*_):
        clock[0] = 16.
        return pd.DataFrame({'Close': [104.]}, index=pd.to_datetime(['2025-01-07']))

    result, row, calls = run('AAPL', [100., 140., 141.], verification=late, monotonic=lambda: clock[0])
    assert row.Verification_Status == 'VERIFICATION_TIMEOUT'
    assert len(calls) == 1
    assert result.raw.iloc[-2, 0] == 140.
    assert pd.isna(result.clean.iloc[-2, 0])


def test_known_leveraged_etf_keeps_verified_move_and_audits_leverage():
    bar = bars('TQQQ', 117., 122., 115.)
    _, row, _ = run('TQQQ', [100., 120., 121.], original=bar, verification=(120., bar))
    assert row.Asset_Type == 'ETF' and row.Leverage == 3.
    assert row.Resolution_Status == 'VERIFIED_EXTREME'


def test_missing_and_anomaly_share_deadline_and_per_session_attempts():
    # The recovered close exceeds the one-session limit. The later close stays within the
    # two-session limit when recovery is quarantined, isolating the deadline assertion.
    dates, raw, calendar = prepared('AAPL', [104., np.nan, 141.])
    key = ('AAPL', dates[1])
    bar = bars('AAPL', 135., 142., 134.)
    ticks = [0.]
    calls = []

    def recover(names, start, end):
        calls.append(('missing', start))
        ticks[0] = 14.
        result = pd.DataFrame({'Close': [140.]}, index=pd.to_datetime([dates[1]]))
        result.attrs['bar_evidence'] = {key: bar}
        return result

    def verify(names, start, end):
        calls.append(('anomaly', start))
        ticks[0] = 15.01
        result = pd.DataFrame({'Close': [140.]}, index=pd.to_datetime([dates[1]]))
        result.attrs['bar_evidence'] = {key: bar}
        return result

    result = apply_calendar_quality(_result(raw), ('AAPL',), dates[0], calendar, recover,
                                    now=lambda: datetime(2025, 1, 9, tzinfo=timezone.utc),
                                    verification_fetcher=verify, monotonic=lambda: ticks[0],
                                    sleeper=lambda delay: None)
    row = result.anomaly_audit.set_index('Session_Date').loc[dates[1]]
    assert calls == [('missing', dates[1]), ('anomaly', dates[1])]
    assert row.Verification_Attempts == 2
    assert row.Verification_Status == 'VERIFICATION_TIMEOUT'
    assert pd.isna(row.Raw_Price) and pd.isna(row.Clean_Price) and not row.Return_Eligible
    assert result.clean.iloc[-1, 0] == 141.


def test_verification_busy_remains_quarantined_without_queue():
    from threading import Event, Thread
    from time import monotonic
    from retry_transport import fetch_before_deadline

    held, release, finished = Event(), Event(), Event()

    def blocked():
        held.set()
        release.wait(5)

    def reserve():
        try:
            fetch_before_deadline(blocked, (), monotonic()+2, monotonic)
        finally:
            finished.set()

    controller = Thread(target=reserve)
    controller.start()
    try:
        assert held.wait(1)
        result, row, calls = run('AAPL', [100., 140., 141.],
                                 verification=lambda *_: pytest.fail('must not enqueue'))
        assert not calls
        assert row.Verification_Status == 'VERIFICATION_WORKER_BUSY'
        assert result.summary['verification_requests'] == 0
        assert pd.isna(row.Clean_Price)
    finally:
        release.set()
        assert finished.wait(3)
        controller.join(1)


def test_calendar_cache_hit_does_not_repeat_verification(tmp_path):
    dates, raw, manager = prepared('AAPL', [100., 140., 141.])
    bar = bars('AAPL', 136., 141., 134.)
    initial = raw.rename(columns={'AAPL': 'Close'})
    initial.attrs['bar_evidence'] = {('AAPL', dates[1]): bar}
    verify_calls = []

    def verify(names, start, end):
        verify_calls.append(names)
        frame = initial.iloc[[1]].copy()
        return frame

    cache = DataCache(calendar_manager=manager, store=SnapshotStore(tmp_path))
    first = cache.get(('AAPL',), dates[0], fetcher=lambda *a, **k: initial, verification_fetcher=verify)
    second = cache.get(('AAPL',), dates[0], fetcher=lambda *a, **k: pytest.fail('HIT requested prices'),
                       verification_fetcher=verify)
    assert len(verify_calls) == 1
    assert first.clean.iloc[-2, 0] == second.clean.iloc[-2, 0] == 140.
    assert second.cache_status == 'HIT'
    pd.testing.assert_frame_equal(first.anomaly_audit, second.anomaly_audit)


def test_verification_wrong_source_or_invalid_price_is_rejected():
    good = bars('AAPL', 133., 141., 131.)
    wrong = BarEvidence('Yahoo Finance', 'all', 'iex', 133., 141., 131., ohlc_basis='all')
    for bar, value, reason in [(wrong, 140., 'CONTEXT_NOT_CONFIRMED'), (good, np.inf, 'INVALID_VERIFICATION')]:
        _, row, _ = run('AAPL', [100., 140., 141.], original=good, verification=(value, bar))
        assert row.Verification_Status == reason
        assert pd.isna(row.Clean_Price)


def test_missing_equity_session_does_not_extend_mad_window():
    changes = np.tile([-.002, .001, .003, -.001, .002], 16)
    history = 100 * np.r_[1., np.cumprod(1. + changes)]
    history[-25] = np.nan
    _, row, _ = run('AAPL', [*history, history[-1]*1.1, history[-1]*1.001])
    assert row.Reference_Observation_Count == 58


def test_complete_eligible_data_preserves_return_inputs():
    cycle = np.tile([-.002, .001, .003, -.001, .002], 20)
    values = 100 * np.r_[1., np.cumprod(1. + cycle)]
    result, _, calls = run('AAPL', values.tolist())
    assert result.summary['anomaly_candidates'] == 0 and not calls
    np.testing.assert_allclose(
        safe_session_returns(result.clean, result.sessions_by_ticker)['AAPL'].dropna(),
        pd.Series(values).pct_change(fill_method=None).dropna(),
        rtol=1e-12,
    )


def test_storage_failure_on_hybrid_snapshot_keeps_validated_ram(tmp_path, monkeypatch):
    dates, raw, manager = prepared('AAPL', [100., 110., 111.])
    initial = raw.rename(columns={'AAPL': 'Close'})
    store = SnapshotStore(tmp_path)

    def fail(*args):
        raise OSError('offline fixture')

    monkeypatch.setattr(store, 'save', fail)
    cache = DataCache(store=store, calendar_manager=manager)
    first = cache.get(('AAPL',), dates[0], fetcher=lambda *a, **k: initial)
    second = cache.get(('AAPL',), dates[0], fetcher=lambda *a, **k: pytest.fail('unexpected download'))
    assert first.failure_stage == second.failure_stage == 'STORAGE_FAILED'
    assert second.cache_status == 'HIT' and not second.anomaly_audit.empty
    pd.testing.assert_frame_equal(first.clean, second.clean)


def test_v3_schema_remains_readable_without_anomaly_auxiliaries(tmp_path):
    import json

    store = SnapshotStore(tmp_path)
    dates, raw, manager = prepared('AAPL', [100., 101., 102.])
    bundle = _result(raw)
    bundle.sessions_by_ticker = {'AAPL': list(dates)}
    key = store.key(('AAPL',), dates[0], .35, schema=3)
    sid = store.save(bundle, key)
    file = store.snapshots / sid / 'metadata.json'
    metadata = json.loads(file.read_text())
    metadata['storage_schema_version'] = 3
    file.write_text(json.dumps(metadata))
    restored = store.load_latest(key)
    assert restored.sessions_by_ticker == {'AAPL': list(dates)}
    assert restored.anomaly_audit.empty and restored.verification_evidence.empty
    pd.testing.assert_frame_equal(restored.raw, raw)
    cache = DataCache(store=store, calendar_manager=manager)

    def offline(*args, **kwargs):
        raise OSError('offline fixture')

    stale = cache.get(('AAPL',), dates[0], fetcher=offline)
    assert stale.cache_status == 'DISK_STALE_FALLBACK'
