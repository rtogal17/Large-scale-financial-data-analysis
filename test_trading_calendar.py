from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from trading_calendar import (
    CalendarSnapshot,
    TradingCalendarManager,
    TradingSession,
    classify_ticker_observations,
    expected_equity_sessions,
)

NY = ZoneInfo('America/New_York')


def test_calendar_fetch_persists_and_cache_hit_skips_fetch(tmp_path):
    calls = []

    def fetcher(start, end):
        calls.append((start, end))
        return [
            {'date': date(2026, 10, 30), 'open': time(9, 30), 'close': time(16, 0)},
            {'date': date(2026, 11, 2), 'open': time(9, 30), 'close': time(13, 0)},
        ]

    now = lambda: datetime(2026, 11, 30, 18, tzinfo=timezone.utc)
    manager = TradingCalendarManager(tmp_path/'calendar.duckdb', fetcher=fetcher, now=now)
    first = manager.get_equity_calendar(date(2026, 10, 30), date(2026, 11, 2))
    second = manager.get_equity_calendar(date(2026, 10, 30), date(2026, 11, 2))

    assert first.status == second.status == 'VERIFIED'
    assert len(first.sessions) == 2
    assert first.sessions[1].session_type == 'EARLY_CLOSE'
    assert first.sessions[1].session_close.hour == 13
    assert first.sessions[1].session_close.tzinfo.key == 'America/New_York'
    assert first.sessions[0].session_close.utcoffset() != first.sessions[1].session_close.utcoffset()
    assert second.source == 'ALPACA_TRADING_CALENDAR'
    assert calls == [(date(2026, 10, 30), date(2026, 11, 2))]


def test_calendar_api_failure_uses_sufficient_historical_local_coverage(tmp_path):
    fixed_now = datetime(2026, 12, 1, 16, tzinfo=timezone.utc)
    manager = TradingCalendarManager(
        tmp_path/'calendar.duckdb',
        fetcher=lambda start, end: [{'date': date(2026, 11, 2), 'open': time(9, 30), 'close': time(16)}],
        now=lambda: fixed_now,
    )
    manager.get_equity_calendar(date(2026, 11, 2), date(2026, 11, 2))
    manager.fetcher = lambda start, end: (_ for _ in ()).throw(ConnectionError('offline'))
    fallback = manager.get_equity_calendar(date(2026, 11, 2), date(2026, 11, 2))

    assert fallback.status == 'VERIFIED'
    assert fallback.sessions[0].session_date == date(2026, 11, 2)


def test_calendar_api_failure_does_not_use_out_of_date_future_coverage(tmp_path):
    fixed_now = datetime(2026, 11, 20, 15, tzinfo=timezone.utc)
    manager = TradingCalendarManager(
        tmp_path/'calendar.duckdb',
        fetcher=lambda start, end: [{'date': date(2027, 1, 20), 'open': time(9, 30), 'close': time(16)}],
        now=lambda: fixed_now,
    )
    manager.get_equity_calendar(date(2027, 1, 20), date(2027, 1, 20))
    manager.now = lambda: fixed_now + timedelta(days=45)
    manager.fetcher = lambda start, end: (_ for _ in ()).throw(ConnectionError('offline'))
    result = manager.get_equity_calendar(date(2027, 1, 20), date(2027, 1, 20))

    assert result.status == 'CALENDAR_UNKNOWN'
    assert result.sessions == []


def test_weekend_holiday_early_close_dst_and_incomplete_session():
    start, end = date(2026, 7, 2), date(2026, 7, 5)
    snapshot = CalendarSnapshot(
        'US_EQUITY_ALPACA', 'VERIFIED', 'ALPACA_TRADING_CALENDAR', start, end,
        [
            # July 3 is an explicitly closed holiday; July 2 is an early close.
            TradingSession(
                date(2026, 7, 2), datetime(2026, 7, 2, 9, 30, tzinfo=NY),
                datetime(2026, 7, 2, 13, 0, tzinfo=NY), 'EARLY_CLOSE'),
        ],
    )
    expected, statuses = expected_equity_sessions(
        snapshot, now=datetime(2026, 7, 2, 18, tzinfo=timezone.utc),
    )
    by_date = {row['Date']: row['Session_Status'] for row in statuses}

    assert expected == [date(2026, 7, 2)]
    assert by_date[date(2026, 7, 2)] == 'EXPECTED_SESSION'
    assert by_date[date(2026, 7, 3)] == 'MARKET_HOLIDAY'
    assert by_date[date(2026, 7, 4)] == 'NON_TRADING_DAY'
    assert by_date[date(2026, 7, 5)] == 'NON_TRADING_DAY'

    incomplete, incomplete_statuses = expected_equity_sessions(
        snapshot, now=datetime(2026, 7, 2, 16, tzinfo=timezone.utc),
    )
    assert incomplete == []
    assert incomplete_statuses[0]['Session_Status'] == 'SESSION_INCOMPLETE'


def test_missing_session_absent_from_raw_index_and_calendar_mismatch():
    raw = pd.DataFrame({'AAPL': [100.0, 110.0, 112.0]},
                       index=pd.to_datetime(['2026-01-05', '2026-01-07', '2026-01-08']))
    expected = [date(2026, 1, 5), date(2026, 1, 6), date(2026, 1, 7), date(2026, 1, 8)]
    statuses = [{'Date': day, 'Session_Status': 'EXPECTED_SESSION', 'Expected_Observation': True}
                for day in expected]
    audit = classify_ticker_observations('AAPL', raw, expected,
                                         calendar_status='VERIFIED', session_status=statuses)
    missing = next(row for row in audit if row['Date'] == date(2026, 1, 6))
    assert missing['Session_Status'] == 'MISSING_PRICE'
    assert missing['Raw_Present'] is False
    assert missing['Action'] == 'SELECTIVE_RETRY'

    with_holiday_price = pd.concat([raw, pd.DataFrame({'AAPL': [105.0]},
        index=pd.to_datetime(['2026-01-06']))]).sort_index(kind='stable')
    holiday_statuses = [dict(row, Session_Status='MARKET_HOLIDAY', Expected_Observation=False)
                        if row['Date'] == date(2026, 1, 6) else row for row in statuses]
    mismatch_audit = classify_ticker_observations('AAPL', with_holiday_price, expected[:1] + expected[2:],
                                                  calendar_status='VERIFIED', session_status=holiday_statuses)
    mismatch = next(row for row in mismatch_audit if row['Date'] == date(2026, 1, 6))
    assert mismatch['Session_Status'] == 'CALENDAR_SOURCE_MISMATCH'
    assert mismatch['Action'] == 'REVIEW_KEEP_RAW'


def test_vix_calendar_remains_unknown_without_verified_source(tmp_path):
    def unavailable():
        raise OSError('offline fixture')

    manager = TradingCalendarManager(tmp_path/'calendar.duckdb', vix_fetcher=unavailable)
    result = manager.get_vix_calendar(date(2026, 1, 1), date(2026, 1, 31))
    assert result.status == 'CALENDAR_UNKNOWN'
    assert result.sessions == []


def test_calendar_cache_covers_next_date_without_new_request(tmp_path):
    day = date(2026, 1, 5)
    clock = [datetime(2026, 1, 5, 23, tzinfo=timezone.utc)]
    calls = []

    def fetcher(start, end):
        calls.append((start, end))
        return [{'date': session, 'open': time(9, 30), 'close': time(16)}
                for session in pd.bdate_range(start, end).date]

    manager = TradingCalendarManager(tmp_path / 'calendar.duckdb', fetcher=fetcher,
                                     now=lambda: clock[0])
    first = manager.get_equity_calendar(day, day)
    clock[0] += timedelta(days=1)
    second = manager.get_equity_calendar(day, day + timedelta(days=1))
    assert first.coverage_end == day
    assert second.cache_status == 'HIT'
    assert first.fetch_attempts == 1 and second.fetch_attempts == 0
    assert calls == [(day, day + timedelta(days=7))]


def test_vix_published_dates_are_cached_and_today_is_not_verified(tmp_path):
    clock = [datetime(2026, 1, 8, 22, tzinfo=timezone.utc)]
    days = tuple(date(2026, 1, day) for day in (5, 6, 7, 8))
    calls = []

    def fetcher():
        calls.append(True)
        return days

    path = tmp_path / 'calendar.duckdb'
    manager = TradingCalendarManager(path, now=lambda: clock[0], vix_fetcher=fetcher)
    first = manager.get_vix_calendar(days[0], days[-1])
    assert first.status == 'PARTIALLY_VERIFIED'
    assert first.published_dates == days[:-1]
    assert first.coverage_end == days[-2]
    assert first.fetch_attempts == 1
    reopened = TradingCalendarManager(path, now=lambda: clock[0], vix_fetcher=fetcher)
    second = reopened.get_vix_calendar(days[0], days[-1])
    assert second.published_dates == first.published_dates
    assert second.cache_status == 'HIT'
    assert len(calls) == 1

    clock[0] += timedelta(days=1)
    extended = reopened.get_vix_calendar(days[0], days[-1])
    assert extended.status == 'VERIFIED'
    assert extended.published_dates == days
    assert len(calls) == 2

    clock[0] += timedelta(days=3)

    def unavailable():
        calls.append(False)
        raise OSError('reference unavailable')

    reopened.vix_fetcher = unavailable
    requested_end = clock[0].astimezone(NY).date()
    stale = reopened.get_vix_calendar(days[0], requested_end)
    assert stale.cache_status == 'STALE_FALLBACK'
    assert stale.status == 'PARTIALLY_VERIFIED'
    assert stale.published_dates == days
    assert reopened.get_vix_calendar(days[0], requested_end).fetch_attempts == 0
    assert calls == [True, True, False]


def test_vix_official_seed_is_clipped_and_persisted_without_network(tmp_path):
    from unittest.mock import Mock

    manager = TradingCalendarManager(tmp_path / 'calendar.duckdb',
                                     now=lambda: datetime(2026, 11, 26, 17, tzinfo=timezone.utc))
    manager.vix_fetcher = Mock(side_effect=AssertionError('covered reference must not fetch'))
    result = manager.get_vix_calendar(date(1989, 12, 29), date(2026, 11, 26))
    assert result.status == 'PARTIALLY_VERIFIED'
    assert result.coverage_start == date(1990, 1, 2)
    assert result.coverage_end == date(2026, 11, 25)
    assert len(result.published_dates) == 9324
    assert result.cache_status == 'SEED'
    assert manager.get_vix_calendar(date(2026, 11, 24), date(2026, 11, 25)).cache_status == 'HIT'
    manager.vix_fetcher.assert_not_called()


def test_cboe_close_csv_parser_returns_only_dates_and_rejects_invalid_data():
    import pytest

    from vix_calendar import parse_cboe_close_dates

    assert parse_cboe_close_dates('DATE,CLOSE\n01/05/2026,20\n01/06/2026,21\n') == (
        date(2026, 1, 5), date(2026, 1, 6),
    )
    for rows in ('', '01/05/2026,NaN\n', '01/03/2026,20\n',
                 '01/05/2026,20\n01/05/2026,21\n'):
        with pytest.raises(ValueError):
            parse_cboe_close_dates(f'DATE,CLOSE\n{rows}')
