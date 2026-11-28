"""Trading-session calendar with DuckDB persistence and explicit unknown coverage."""
from __future__ import annotations

from csv import Error as CSVError
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from http.client import HTTPException
import os
import time as monotonic_time
from threading import Lock
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from data_pipeline import LOG
from vix_calendar import CBOE_VIX_SOURCE, fetch_cboe_close_dates, read_seed_dates

NEW_YORK = ZoneInfo('America/New_York')
EQUITY_CALENDAR_ID = 'US_EQUITY_ALPACA'
VIX_CALENDAR_ID = 'VIX_CBOE_DAILY'
CALENDAR_VERSION = '1'
CALENDAR_REFRESH_DAYS = 30
DAILY_BAR_PUBLICATION_DELAY = timedelta(minutes=15)
EQUITY_CALENDAR_SOURCE = 'ALPACA_TRADING_CALENDAR'


class CalendarPayloadError(ValueError):
    """A validation failure with a diagnostic message controlled by this module."""

    def __init__(self, classification: str, message: str):
        super().__init__(message)
        self.classification = classification


def _session_date(value) -> date:
    if isinstance(value, datetime):
        if value.utcoffset() is not None or value.time() != time.min:
            raise CalendarPayloadError('INVALID_SESSION_DATE', 'Calendar date must be a date or naive midnight')
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise CalendarPayloadError('INVALID_SESSION_DATE', 'Calendar date is not a supported ISO date')


def _session_time(day: date, value) -> datetime:
    if isinstance(value, datetime):
        if value.utcoffset() is not None:
            utc = value.astimezone(timezone.utc)
            if utc.astimezone(value.tzinfo).replace(tzinfo=None) != value.replace(tzinfo=None):
                raise CalendarPayloadError('INVALID_SESSION_TIME', 'Calendar timestamp does not identify an existing local time')
            local = utc.astimezone(NEW_YORK)
            if local.date() != day:
                raise CalendarPayloadError('INVALID_SESSION_TIME', 'Calendar timestamp resolves to another New York date')
            return local
        # The SDK attaches the session date to HH:MM. A time-only strptime value
        # can instead carry its default 1900-01-01 placeholder.
        if value.date() not in (day, date(1900, 1, 1)) or value.tzinfo is not None:
            raise CalendarPayloadError('INVALID_SESSION_TIME', 'Calendar datetime date does not match the session')
        value = value.time()
    if isinstance(value, str):
        try:
            value = time.fromisoformat(value)
        except ValueError:
            raise CalendarPayloadError('INVALID_SESSION_TIME', 'Calendar time is not valid ISO wall time') from None
    if not isinstance(value, time) or value.tzinfo is not None:
        raise CalendarPayloadError('INVALID_SESSION_TIME', 'Calendar wall time requires an unzoned time or a dated timestamp')
    local = datetime.combine(day, value, tzinfo=NEW_YORK)
    if local.replace(fold=0).utcoffset() != local.replace(fold=1).utcoffset():
        raise CalendarPayloadError('INVALID_SESSION_TIME', 'Calendar wall time is ambiguous or nonexistent in New York')
    return local


@dataclass(frozen=True)
class TradingSession:
    session_date: date
    session_open: datetime
    session_close: datetime
    session_type: str
    timezone: str = 'America/New_York'


@dataclass
class CalendarSnapshot:
    calendar_id: str
    status: str
    source: str
    coverage_start: date
    coverage_end: date
    sessions: list[TradingSession]
    fetched_at: datetime | None = None
    reason: str | None = None
    cache_status: str = 'MISS'
    lookup_seconds: float = 0.0
    fetch_attempts: int = 0
    published_dates: tuple[date, ...] = ()
    diagnostics: tuple[dict, ...] = ()

    def session_map(self) -> dict[date, TradingSession]:
        return {session.session_date: session for session in self.sessions}


class TradingCalendarStore:
    """Calendar tables share the existing DuckDB file without changing snapshot tables."""

    def __init__(self, db_path):
        self.db_path = str(db_path)
        with duckdb.connect(self.db_path) as db:
            db.execute('''CREATE TABLE IF NOT EXISTS trading_calendar_sessions (
                Calendar_ID VARCHAR NOT NULL,
                Session_Date DATE NOT NULL,
                Session_Open VARCHAR NOT NULL,
                Session_Close VARCHAR NOT NULL,
                Session_Type VARCHAR NOT NULL,
                Timezone VARCHAR NOT NULL,
                Calendar_Source VARCHAR NOT NULL,
                Fetched_At VARCHAR NOT NULL,
                Coverage_Start DATE NOT NULL,
                Coverage_End DATE NOT NULL,
                Calendar_Version VARCHAR NOT NULL,
                PRIMARY KEY (Calendar_ID, Session_Date, Calendar_Version)
            )''')
            db.execute('''CREATE TABLE IF NOT EXISTS trading_calendar_coverage (
                Calendar_ID VARCHAR NOT NULL,
                Coverage_Start DATE NOT NULL,
                Coverage_End DATE NOT NULL,
                Calendar_Source VARCHAR NOT NULL,
                Fetched_At VARCHAR NOT NULL,
                Calendar_Version VARCHAR NOT NULL,
                PRIMARY KEY (Calendar_ID, Coverage_Start, Coverage_End, Calendar_Version)
            )''')

    def load_coverage(self, calendar_id: str, start: date, end: date,
                      *, now: datetime | None = None, allow_stale: bool = False) -> CalendarSnapshot | None:
        now = now or datetime.now(timezone.utc)
        with duckdb.connect(self.db_path) as db:
            rows = db.execute('''SELECT Coverage_Start, Coverage_End, Calendar_Source, Fetched_At
                                 FROM trading_calendar_coverage
                                 WHERE Calendar_ID=? AND Calendar_Version=?
                                   AND Coverage_Start<=? AND Coverage_End>=?
                                 ORDER BY Fetched_At DESC''', [calendar_id, CALENDAR_VERSION, start, end]).fetchall()
            if not rows:
                return None
            coverage_start, coverage_end, source, fetched_text = rows[0]
            fetched_at = datetime.fromisoformat(fetched_text)
            entirely_historical = end < now.astimezone(NEW_YORK).date()
            is_stale = now.astimezone(timezone.utc)-fetched_at > timedelta(days=CALENDAR_REFRESH_DAYS)
            if not entirely_historical and is_stale:
                return None
            if entirely_historical and is_stale and not allow_stale:
                return None
            sessions = db.execute('''SELECT Session_Date, Session_Open, Session_Close, Session_Type, Timezone
                                     FROM trading_calendar_sessions
                                     WHERE Calendar_ID=? AND Calendar_Version=?
                                       AND Session_Date BETWEEN ? AND ? ORDER BY Session_Date''',
                                  [calendar_id, CALENDAR_VERSION, start, end]).fetchall()
        session_values = [TradingSession(
            session_date=row[0], session_open=datetime.fromisoformat(row[1]).astimezone(ZoneInfo(row[4])),
            session_close=datetime.fromisoformat(row[2]).astimezone(ZoneInfo(row[4])),
            session_type=row[3], timezone=row[4],
        ) for row in sessions]
        return CalendarSnapshot(calendar_id, 'VERIFIED', source, start, end, session_values, fetched_at)

    def save_coverage(self, snapshot: CalendarSnapshot) -> None:
        fetched_at = snapshot.fetched_at or datetime.now(timezone.utc)
        with duckdb.connect(self.db_path) as db:
            db.execute('BEGIN TRANSACTION')
            db.execute('''DELETE FROM trading_calendar_sessions
                         WHERE Calendar_ID=? AND Calendar_Version=? AND Session_Date BETWEEN ? AND ?''',
                       [snapshot.calendar_id, CALENDAR_VERSION, snapshot.coverage_start, snapshot.coverage_end])
            for session in snapshot.sessions:
                db.execute('''INSERT OR REPLACE INTO trading_calendar_sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', [
                    snapshot.calendar_id, session.session_date, session.session_open.isoformat(),
                    session.session_close.isoformat(), session.session_type, session.timezone,
                    snapshot.source, fetched_at.isoformat(), snapshot.coverage_start,
                    snapshot.coverage_end, CALENDAR_VERSION,
                ])
            db.execute('''INSERT OR REPLACE INTO trading_calendar_coverage VALUES (?, ?, ?, ?, ?, ?)''', [
                snapshot.calendar_id, snapshot.coverage_start, snapshot.coverage_end,
                snapshot.source, fetched_at.isoformat(), CALENDAR_VERSION,
            ])
            db.execute('COMMIT')

    def load_vix_reference(self) -> tuple[tuple[date, ...], datetime | None]:
        with duckdb.connect(self.db_path) as db:
            db.execute('''CREATE TABLE IF NOT EXISTS vix_calendar_published_dates (
                Session_Date DATE PRIMARY KEY, Reference_Fetched_At TIMESTAMPTZ
            )''')
            days, fetched_at = db.execute('''
                SELECT list(Session_Date ORDER BY Session_Date), max(Reference_Fetched_At)
                FROM vix_calendar_published_dates
            ''').fetchone()
        return tuple(days or ()), fetched_at

    def save_vix_reference(self, days: tuple[date, ...], fetched_at: datetime | None) -> None:
        with duckdb.connect(self.db_path) as db:
            db.execute('BEGIN TRANSACTION')
            db.execute('DELETE FROM vix_calendar_published_dates')
            db.execute('''INSERT INTO vix_calendar_published_dates
                          SELECT unnest(?::DATE[]), ?::TIMESTAMPTZ''', [list(days), fetched_at])
            db.execute('COMMIT')


class TradingCalendarManager:
    def __init__(self, db_path, *, fetcher: Callable | None = None,
                 now: Callable[[], datetime] | None = None,
                 vix_fetcher: Callable | None = None):
        self.store = TradingCalendarStore(db_path)
        self.fetcher = fetcher or self._fetch_alpaca_calendar
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.vix_fetcher = vix_fetcher or fetch_cboe_close_dates
        self.use_vix_seed = vix_fetcher is None
        self._vix_lock = Lock()
        self._vix_last_attempt = None

    @staticmethod
    def _fetch_alpaca_calendar(start: date, end: date) -> Iterable:
        key = os.getenv('ALPACA_API_KEY', '').strip()
        secret = os.getenv('ALPACA_SECRET_KEY', '').strip()
        if not key or not secret:
            raise RuntimeError('Alpaca calendar credentials are not configured')
        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import GetCalendarRequest
        client = TradingClient(key, secret, paper=True)
        try:
            return client.get_calendar(GetCalendarRequest(start=start, end=end))
        except (ValueError, TypeError) as exc:
            raise CalendarPayloadError('SDK_MODEL_NORMALIZATION_FAILURE',
                                       'Alpaca calendar response could not be decoded into SDK models') from exc

    @staticmethod
    def _field(item, name):
        if isinstance(item, dict):
            return item[name]
        return getattr(item, name)

    def _normalize(self, items, start: date, end: date) -> list[TradingSession]:
        sessions = []
        for item in items:
            session_date = _session_date(self._field(item, 'date'))
            session_open = _session_time(session_date, self._field(item, 'open'))
            session_close = _session_time(session_date, self._field(item, 'close'))
            session_type = 'EARLY_CLOSE' if session_close.time() < time(16, 0) else 'REGULAR'
            sessions.append(TradingSession(session_date, session_open, session_close, session_type))
        return sorted((session for session in sessions if start <= session.session_date <= end),
                      key=lambda session: session.session_date)

    def get_equity_calendar(self, start: date, end: date, *, fetcher: Callable | None = None) -> CalendarSnapshot:
        now = self.now()
        lookup_started = monotonic_time.perf_counter()
        failures = []

        def record_failure(stage, classification, exc, message):
            if isinstance(exc, CalendarPayloadError):
                classification, message = exc.classification, str(exc)
            failures.append(dict(source=EQUITY_CALENDAR_SOURCE, requested_start=start.isoformat(),
                                 requested_end=end.isoformat(), stage=stage, classification=classification,
                                 exception_type=type(exc.__cause__ or exc).__name__, message=message))

        def finish(snapshot, used_fallback=False):
            snapshot.diagnostics = tuple(dict(failure, coverage_status=snapshot.status,
                                              fallback_used=used_fallback) for failure in failures)
            for diagnostic in snapshot.diagnostics:
                LOG.warning('[CALENDAR] failure=%s', diagnostic)
            return snapshot

        if start < date(1970, 1, 1) or end > date(2029, 12, 31) or end < start:
            message = 'Alpaca calendar documentation coverage is 1970-2029'
            record_failure('coverage', 'UNSUPPORTED_COVERAGE', ValueError(message), message)
            return finish(CalendarSnapshot(EQUITY_CALENDAR_ID, 'CALENDAR_UNKNOWN',
                                           EQUITY_CALENDAR_SOURCE, start, end, [], now, message))
        try:
            cached = self.store.load_coverage(EQUITY_CALENDAR_ID, start, end, now=now)
        except Exception as exc:
            record_failure('retrieval', 'CALENDAR_RETRIEVAL_FAILURE', exc, 'Calendar cache read failed')
            cached = None
        if cached is not None:
            cached.cache_status = 'HIT'
            cached.lookup_seconds = monotonic_time.perf_counter()-lookup_started
            LOG.info('[CALENDAR] source=%s coverage=%s..%s cache=HIT lookup=%.3fs',
                     cached.source, start.isoformat(), end.isoformat(), cached.lookup_seconds)
            return cached
        selected_fetcher = fetcher or self.fetcher
        fetch_started = monotonic_time.monotonic()
        fetch_end = end
        if end == now.astimezone(NEW_YORK).date():
            fetch_end = min(end + timedelta(days=7), date(2029, 12, 31))
        stage = 'provider'
        classification = 'PROVIDER_OR_TRANSPORT_FAILURE'
        message = 'Alpaca calendar request failed'
        try:
            items = selected_fetcher(start, fetch_end)
            stage = 'normalization'
            classification = 'SDK_MODEL_NORMALIZATION_FAILURE'
            message = 'Calendar records could not be normalized'
            items = list(items)
            sessions = self._normalize(items, start, fetch_end)
            stage = 'coverage'
            if len({session.session_date for session in sessions}) != len(sessions):
                raise CalendarPayloadError('DUPLICATE_SESSIONS', 'Calendar response contains duplicate session dates')
            if any(s.session_open.astimezone(timezone.utc) >= s.session_close.astimezone(timezone.utc) for s in sessions):
                raise CalendarPayloadError('INVALID_SESSION_BOUNDARIES', 'Calendar open must precede close')
            if not sessions and len(pd.bdate_range(start, fetch_end)) > 1:
                raise CalendarPayloadError('INSUFFICIENT_COVERAGE' if items else 'EMPTY_COVERAGE',
                                           'Calendar response provides no sessions inside the requested weekday range')
            snapshot = CalendarSnapshot(EQUITY_CALENDAR_ID, 'VERIFIED', EQUITY_CALENDAR_SOURCE,
                                        start, fetch_end, sessions, now, fetch_attempts=1)
            stage = 'persistence'
            classification = 'CALENDAR_PERSISTENCE_FAILURE'
            message = 'Calendar coverage could not be persisted'
            self.store.save_coverage(snapshot)
            snapshot.coverage_end = end
            snapshot.sessions = [session for session in sessions if session.session_date <= end]
            duration = monotonic_time.monotonic()-fetch_started
            snapshot.lookup_seconds = monotonic_time.perf_counter()-lookup_started
            LOG.info('[CALENDAR] source=%s coverage=%s..%s cache=MISS duration=%.3fs sessions=%d',
                     snapshot.source, start.isoformat(), end.isoformat(), duration, len(sessions))
            return finish(snapshot)
        except Exception as exc:
            if isinstance(exc, CalendarPayloadError) and exc.classification == 'SDK_MODEL_NORMALIZATION_FAILURE':
                stage = 'normalization'
            record_failure(stage, classification, exc, message)
            try:
                stale = self.store.load_coverage(EQUITY_CALENDAR_ID, start, end, now=now, allow_stale=True)
            except Exception as lookup_error:
                record_failure('fallback_retrieval', 'CALENDAR_RETRIEVAL_FAILURE', lookup_error,
                               'Fallback calendar cache read failed')
                stale = None
            if stale is not None:
                stale.cache_status = 'STALE_FALLBACK'
                stale.lookup_seconds = monotonic_time.perf_counter()-lookup_started
                stale.fetch_attempts = 1
                return finish(stale, used_fallback=True)
            return finish(CalendarSnapshot(EQUITY_CALENDAR_ID, 'CALENDAR_UNKNOWN',
                                           EQUITY_CALENDAR_SOURCE, start, end, [], now, failures[0]['message'],
                                           'MISS', monotonic_time.perf_counter()-lookup_started, 1))

    def get_vix_calendar(self, start: date, end: date) -> CalendarSnapshot:
        now = self.now()
        started = monotonic_time.perf_counter()
        yesterday = now.astimezone(NEW_YORK).date() - timedelta(days=1)
        historical_end = min(end, yesterday)
        cache_status = 'HIT'
        attempts = 0
        days, fetched_at = (), None
        with self._vix_lock:
            try:
                days, fetched_at = self.store.load_vix_reference()
                if not days and self.use_vix_seed:
                    days = read_seed_dates()
                    self.store.save_vix_reference(days, None)
                    cache_status = 'SEED'
                last_attempt = self._vix_last_attempt or fetched_at
                if (start <= historical_end and (not days or historical_end > days[-1])
                        and (last_attempt is None or now - last_attempt >= timedelta(hours=1))):
                    self._vix_last_attempt = now
                    attempts = 1
                    updated = tuple(day for day in self.vix_fetcher() if day <= yesterday)
                    if not updated or not set(days).issubset(updated):
                        raise ValueError('Cboe reference lost previously verified dates')
                    self.store.save_vix_reference(updated, now)
                    days, fetched_at = updated, now
                    cache_status = 'MISS'
            except (OSError, HTTPException, CSVError, ValueError, TypeError, duckdb.Error) as exc:
                cache_status = 'STALE_FALLBACK' if days else 'UNAVAILABLE'
                LOG.warning('[CALENDAR] VIX reference unavailable reason=%s', type(exc).__name__)

        overlap_start = max(start, days[0]) if days else start
        overlap_end = min(historical_end, days[-1]) if days else historical_end
        published = tuple(day for day in days if overlap_start <= day <= overlap_end)
        status = 'CALENDAR_UNKNOWN'
        if days and overlap_start <= overlap_end:
            status = 'VERIFIED' if (start, end) == (overlap_start, overlap_end) else 'PARTIALLY_VERIFIED'
        reason = ('Historical Cboe close dates only; current Yahoo daily-bar completion unverified'
                  if status != 'CALENDAR_UNKNOWN' else 'No verified historical Cboe coverage for request')
        LOG.info('[CALENDAR] VIX status=%s coverage=%s..%s cache=%s sessions=%d',
                 status, overlap_start, overlap_end, cache_status, len(published))
        return CalendarSnapshot(VIX_CALENDAR_ID, status, CBOE_VIX_SOURCE, overlap_start,
                                overlap_end, [], fetched_at, reason, cache_status,
                                monotonic_time.perf_counter() - started, attempts, published)


def expected_equity_sessions(snapshot: CalendarSnapshot, *, now: datetime,
                             publication_delay: timedelta = DAILY_BAR_PUBLICATION_DELAY) -> tuple[list[date], list[dict]]:
    if snapshot.status != 'VERIFIED':
        return [], []
    current = now.astimezone(NEW_YORK)
    expected = []
    session_status = []
    sessions = snapshot.session_map()
    day = snapshot.coverage_start
    while day <= snapshot.coverage_end:
        session = sessions.get(day)
        if session is None:
            status = 'NON_TRADING_DAY' if day.weekday() >= 5 else 'MARKET_HOLIDAY'
            session_status.append({'Date': day, 'Session_Status': status, 'Expected_Observation': False})
        elif current < session.session_close + publication_delay:
            session_status.append({'Date': day, 'Session_Status': 'SESSION_INCOMPLETE',
                                   'Expected_Observation': False})
        else:
            expected.append(day)
            session_status.append({'Date': day, 'Session_Status': 'EXPECTED_SESSION',
                                   'Expected_Observation': True})
        if session is not None:
            session_status[-1].update(Session_Open=session.session_open.isoformat(),
                                      Session_Close=session.session_close.isoformat(),
                                      Session_Type=session.session_type,
                                      Session_Timezone=session.timezone)
        day += timedelta(days=1)
    return expected, session_status


def classify_ticker_observations(ticker: str, raw: pd.DataFrame, expected_dates: list[date],
                                 *, calendar_status: str, session_status: list[dict]) -> list[dict]:
    raw_dates = set(raw.index.date)
    values_by_day = {day: [] for day in raw_dates}
    for column in np.flatnonzero(raw.columns == ticker):
        for stamp, value in raw.iloc[:, column].items():
            values_by_day[stamp.date()].append(value)

    if calendar_status != 'VERIFIED':
        return [{'Ticker': ticker, 'Date': day, 'Session_Status': 'CALENDAR_UNKNOWN',
                 'Expected_Observation': None, 'Raw_Present': True,
                 'Raw': values if len(values) > 1 else (values[0] if values else np.nan),
                 'Issue': 'CALENDAR_UNKNOWN', 'Evidence': 'No verified session calendar',
                 'Action': 'BLOCK_PENDING_CALENDAR',
                 'Observed_Price': any(pd.notna(value) for value in values)}
                for day, values in sorted(values_by_day.items())]
    observed_dates = [day for day, values in values_by_day.items() if any(pd.notna(value) for value in values)]
    first_observed = min(observed_dates) if observed_dates else None
    statuses = {row['Date']: row for row in session_status}
    audit = []
    expected_set = set(expected_dates)
    all_days = sorted(set(statuses) | raw_dates)
    for day in all_days:
        row = statuses.get(day, {'Session_Status': 'CALENDAR_MISMATCH', 'Expected_Observation': False})
        values = values_by_day.get(day, [])
        present = day in raw_dates
        observed = any(pd.notna(value) for value in values)
        status = row['Session_Status']
        issue = status
        evidence = 'Alpaca calendar coverage' if status not in ('CALENDAR_MISMATCH',) else 'Price date outside calendar coverage'
        action = 'NO_RETRY'
        if day in expected_set and not observed:
            status = 'UNKNOWN_MISSING' if first_observed is None or day < first_observed else 'MISSING_PRICE'
            issue = status
            evidence = ('No listing-date evidence; PRE_LISTING is not inferred from first observation'
                        if status == 'UNKNOWN_MISSING' else
                        'Completed Alpaca session; no close observation; listing/halt status not independently checked')
            action = 'NO_RETRY' if status == 'UNKNOWN_MISSING' else 'SELECTIVE_RETRY'
        elif day not in expected_set and observed and status in ('NON_TRADING_DAY', 'MARKET_HOLIDAY'):
            status = 'CALENDAR_SOURCE_MISMATCH'
            issue = status
            evidence = 'Price observation exists outside Alpaca expected-session calendar'
            action = 'REVIEW_KEEP_RAW'
        audit.append({'Ticker': ticker, 'Date': day, 'Session_Status': status,
                      'Expected_Observation': day in expected_set, 'Raw_Present': present,
                      'Observed_Price': observed,
                  'Calendar_Source': 'Alpaca calendar coverage',
                  'Calendar_ID': 'US_EQUITY_ALPACA', 'Source': 'Alpaca',
                      'Raw': values if len(values) > 1 else (values[0] if values else np.nan),
                      'Issue': issue, 'Evidence': evidence, 'Action': action,
                      'Session_Open': row.get('Session_Open'),
                      'Session_Close': row.get('Session_Close'),
                      'Session_Type': row.get('Session_Type'),
                      'Session_Timezone': row.get('Session_Timezone')})
    return audit
