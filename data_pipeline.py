"""Auditable market-data ingestion, quality checks and adaptive in-memory cache.
No silent forward filling; data marked REVIEW remains in raw/audit but not in calculations.
"""
from __future__ import annotations
from collections import Counter, OrderedDict
from concurrent.futures import wait
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from cache_configuration import SELECTIVE_DEADLINE, adaptive_ttl, resolve_cache_controls
from initial_generation import Generation, InitialExpired, SLOTS

LOG = logging.getLogger('portfolio.dq')
if not LOG.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s', '%H:%M:%S'))
    LOG.addHandler(handler)
LOG.setLevel(logging.INFO)

FACTORS = ('SPY', 'QQQ', 'IWM', '^VIX')

@dataclass
class DataResult:
    raw: pd.DataFrame
    clean: pd.DataFrame
    audit: pd.DataFrame
    summary: dict
    loaded_at: datetime
    load_seconds: float
    ttl_seconds: int
    source: str = 'Yahoo Finance'
    cache_status: str = 'MISS'
    persistence_status: str = 'NOT_CONFIGURED'
    failure_stage: str | None = None
    retry_evidence: pd.DataFrame = field(default_factory=pd.DataFrame)
    calendar_audit: pd.DataFrame = field(default_factory=pd.DataFrame)
    formula_eligibility: pd.DataFrame = field(default_factory=pd.DataFrame)
    sessions_by_ticker: dict[str, list] = field(default_factory=dict)
    anomaly_audit: pd.DataFrame = field(default_factory=pd.DataFrame)
    verification_evidence: pd.DataFrame = field(default_factory=pd.DataFrame)
    data_run_id: str = field(default_factory=lambda: uuid4().hex)
    snapshot_id: str | None = None
    fetched_at: datetime | None = None
    published_at: datetime | None = None
    committed_at: datetime | None = None
    retrieval_source: str | None = None
    age_seconds: float | None = None
    retrieval_seconds: float | None = None
    shared_fetch: bool = False
    lookup_status: str | None = None

    @property
    def freshness(self):
        if self.cache_status in ('STALE_FALLBACK', 'DISK_STALE_FALLBACK'):
            return 'STALE_FALLBACK'
        if self.age_seconds is None or not np.isfinite(self.age_seconds):
            return 'UNKNOWN'
        return 'FRESH' if self.age_seconds < self.ttl_seconds else 'EXPIRED'

    @property
    def latest_observation(self):
        return self.clean.index[self.clean.notna().any(axis=1)].max()


class PipelineStageError(RuntimeError):
    def __init__(self, stage, cause):
        self.stage = stage
        self.cause = cause
        super().__init__(str(cause))


def unique_symbols(tickers):
    return tuple(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))


def normalize_close(downloaded: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """Extract adjusted Close, while preserving NaNs, duplicate rows and duplicate columns.

    Formatting/shape errors fail closed; never silently manufacture a missing ticker.
    """
    if downloaded is None or downloaded.empty:
        raise ValueError('API returned an empty dataset')
    raw = pd.DataFrame(downloaded, copy=True)
    if isinstance(raw.columns, pd.MultiIndex):
        if 'Close' in raw.columns.get_level_values(0):
            frame = raw['Close'].copy()
        elif 'Close' in raw.columns.get_level_values(-1):
            frame = raw.xs('Close', axis=1, level=-1).copy()
        else:
            raise ValueError('The API response lacks a Close field')
    else:
        if 'Close' not in raw.columns:
            raise ValueError('The API response lacks a Close field')
        if len(tickers) != 1:
            raise ValueError('Multi-ticker response has no ticker columns')
        frame = raw[['Close']].rename(columns={'Close': tickers[0]})
    if isinstance(frame, pd.Series):
        frame = frame.to_frame(name=tickers[0])
    frame.columns = [str(c).upper() for c in frame.columns]
    try:
        frame.index = pd.to_datetime(frame.index, errors='raise', utc=True).tz_convert(None).normalize()
    except Exception as exc:
        raise ValueError(f'Invalid timestamps: {exc}') from exc
    return frame.sort_index(kind='stable')


def validate_prices(frame: pd.DataFrame, tickers: tuple[str, ...], anomaly_threshold=0.35,
                    *, sessions_by_ticker=None, log=True, structural_only=False, source_counts=None):
    """Return cleaned daily prices, evidence-bearing audit rows, counters.

    Ambiguous duplicates are never resolved arbitrarily. Calendar-aware anomaly
    screening is a separate stage. Legacy callers retain their structural issue labels.
    """
    # Preserve source-shaped table as supplied for reproducibility.
    raw = frame.copy(deep=True)
    if source_counts is None:
        source_counts = frame.attrs.get('source_counts', {})
    frame = pd.DataFrame(frame, copy=False)
    logs = []
    clean = pd.DataFrame(index=pd.Index(sorted(frame.index.unique()), name='Date'), columns=tickers, dtype=float)
    totals = {'raw_rows': len(raw), 'raw_cells': len(raw)*len(frame.columns),
              'missing': 0, 'invalid': 0, 'duplicates': 0, 'anomalies': 0,
              'repaired': 0, 'excluded': 0, 'retained': 0}

    # Pre-group dates once to avoid full index scans for every cell.
    row_groups = frame.groupby(level=0, sort=False).indices
    # Work per cell/duplicate group; missing symbols are explicit missing observations.
    for ticker in tickers:
        matching = [i for i, col in enumerate(frame.columns) if col == ticker]
        if not matching:
            logs.append(dict(Date='', Ticker=ticker, Raw='(column absent)', Clean=np.nan,
                             Issue='MISSING_TICKER', Action='RETRY', Reason='API omitted ticker',
                             Evidence='Not verified', Formula='BLOCK'))
            totals['missing'] += 1
            continue
        sub = frame.iloc[:, matching].to_numpy(copy=False)
        for date in clean.index:
            positions = row_groups[date]
            if len(matching) == 1 and (ticker, date) in source_counts:
                positions = positions[:source_counts[ticker, date]]
            vals = sub[positions].ravel().tolist()
            nonmissing = [v for v in vals if pd.notna(v)]
            if not nonmissing:
                totals['missing'] += 1
                logs.append(dict(Date=date, Ticker=ticker, Raw='NaN', Clean=np.nan,
                                 Issue='MISSING_PRICE', Action='RETRY', Reason='No close price',
                                 Evidence='Not verified', Formula='BLOCK'))
                continue
            numeric = pd.to_numeric(pd.Series(nonmissing, dtype='object'), errors='coerce')
            nonfinite = np.isinf(numeric.to_numpy(dtype=float)).any()
            bad_format = numeric.isna().any() or nonfinite or any(isinstance(value, (bool, np.bool_))
                                                                  for value in nonmissing)
            if bad_format:
                totals['invalid'] += 1
                logs.append(dict(Date=date, Ticker=ticker, Raw=vals[0] if structural_only and len(vals) == 1 else str(vals), Clean=np.nan,
                                 Issue='NON_FINITE_PRICE' if structural_only and nonfinite else 'INVALID_FORMAT',
                                 Action='EXCLUDE', Reason='Price not safely numeric',
                                 Evidence='Failed numeric parse', Formula='BLOCK'))
                continue
            if (numeric <= 0).any():
                totals['invalid'] += 1
                logs.append(dict(Date=date, Ticker=ticker, Raw=vals[0] if structural_only and len(vals) == 1 else str(vals), Clean=np.nan,
                                 Issue='NON_POSITIVE_PRICE' if structural_only else 'NONPOSITIVE_PRICE', Action='EXCLUDE', Reason='Close must exceed zero',
                                 Evidence='Deterministic validation', Formula='BLOCK'))
                continue
            if len(vals) > 1:
                totals['duplicates'] += len(vals)-1
                if len(numeric) != len(vals) or not np.allclose(numeric.to_numpy(dtype=float), numeric.iloc[0], rtol=1e-10, atol=1e-10):
                    totals['excluded'] += 1
                    logs.append(dict(Date=date, Ticker=ticker, Raw=vals if structural_only else str(vals), Clean=np.nan,
                                     Issue='DUPLICATE_CONFLICTING' if structural_only else 'CONFLICTING_DUPLICATES', Action='FLAG',
                                     Reason='Conflicting source rows/columns, cannot pick automatically',
                                     Evidence='Not verified', Formula='BLOCK'))
                    continue
                logs.append(dict(Date=date, Ticker=ticker, Raw=str(vals), Clean=float(numeric.iloc[0]),
                                 Issue='DUPLICATE_IDENTICAL' if structural_only else 'IDENTICAL_DUPLICATES', Action='REPAIR',
                                 Reason='All repeated prices identical', Evidence='Within numeric tolerance',
                                 Formula='ALLOW'))
                totals['repaired'] += 1
            if any(isinstance(v, str) for v in nonmissing):
                logs.append(dict(Date=date, Ticker=ticker, Raw=str(vals), Clean=float(numeric.iloc[0]),
                                 Issue='NUMERIC_STRING', Action='REPAIR',
                                 Reason='Unambiguous numeric string converted', Evidence='pd.to_numeric',
                                 Formula='ALLOW'))
                totals['repaired'] += 1
            clean.at[date, ticker] = float(numeric.iloc[0])

    totals['retained'] = int(clean.notna().sum().sum())
    audit = pd.DataFrame(logs, columns=['Date','Ticker','Raw','Clean','Issue','Action','Reason','Evidence','Formula'])
    if not log:
        return raw, clean, audit, totals
    LOG.info('[SUMMARY] raw_rows=%d raw_cells=%d usable=%d missing=%d invalid=%d duplicates=%d flagged=%d',
             totals['raw_rows'], totals['raw_cells'], totals['retained'], totals['missing'], totals['invalid'],
             totals['duplicates'], totals['anomalies'])
    for item in logs[:30]:
        LOG.warning('[AUDIT] %s %s | %s | %s | raw=%s -> clean=%s | formula=%s',
                    item['Ticker'], str(item['Date'])[:10], item['Issue'],item['Action'],item['Raw'],item['Clean'],item['Formula'])
    if len(logs)>30:
        LOG.info('[AUDIT] %d more rows hidden from terminal; view or export full audit in dashboard',len(logs)-30)
    return raw, clean, audit, totals


def safe_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """No fill, no bridging over a missing previous observed session."""
    r = prices.pct_change(fill_method=None)
    r = r.where(prices.notna() & prices.shift(1).notna())
    safe = r.replace([np.inf,-np.inf],np.nan)
    LOG.info('[FORMULA] valid daily-return cells=%d unavailable=%d; no filling or bridging',
             int(safe.notna().sum().sum()), int(safe.isna().sum().sum()))
    return safe


def safe_session_returns(prices: pd.DataFrame, sessions_by_ticker: dict[str, list]) -> pd.DataFrame:
    """Compute returns only between adjacent verified sessions for each ticker."""
    result = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns, dtype=float)
    for ticker in prices.columns:
        sessions = sorted(pd.Timestamp(day).normalize() for day in sessions_by_ticker.get(ticker, []))
        for previous_day, current_day in zip(sessions, sessions[1:]):
            if previous_day not in prices.index or current_day not in prices.index:
                continue
            previous = prices.at[previous_day, ticker]
            current = prices.at[current_day, ticker]
            if pd.notna(previous) and pd.notna(current) and np.isfinite(previous) and np.isfinite(current) and min(previous, current) > 0:
                result.at[current_day, ticker] = current / previous - 1
    LOG.info('[FORMULA] verified-session return cells=%d blocked=%d',
             int(result.notna().sum().sum()), int(result.isna().sum().sum()))
    return result


def safe_cumulative_returns(returns: pd.Series, sessions: list) -> tuple[pd.Series, bool]:
    """Stop a cumulative curve at the first missing expected return session."""
    ordered = sorted(pd.Timestamp(day).normalize() for day in sessions)
    expected_return_days = ordered[1:]
    safe = returns.reindex(pd.DatetimeIndex(expected_return_days))
    gaps = safe.isna()
    safe = safe.mask(gaps.cummax())
    cumulative = (1 + safe).cumprod()
    return cumulative, bool(len(safe) and not gaps.any())


def safe_session_momentum(prices: pd.Series, sessions: list, periods: int) -> pd.Series:
    """Compute momentum only when all prices across adjacent verified sessions exist."""
    session_index = pd.DatetimeIndex(sorted(pd.Timestamp(day).normalize() for day in sessions))
    session_prices = prices.reindex(session_index)
    values = np.full(len(session_index), np.nan, dtype=float)
    for position in range(periods, len(session_index)):
        window = session_prices.iloc[position-periods:position+1]
        if window.notna().all() and np.isfinite(window.to_numpy(dtype=float)).all() and window.iloc[0] > 0:
            values[position] = window.iloc[-1] / window.iloc[0] - 1
    result = pd.Series(values, index=session_index, name=prices.name)
    LOG.info('[FORMULA] session momentum periods=%d eligible=%d blocked=%d',
             periods, int(result.notna().sum()), int(result.isna().sum()))
    return result


def perform_download(tickers, start, fetcher=None, anomaly_threshold=0.35, source_name='Yahoo Finance',
                     *, calendar_validation_pending=False):
    names = unique_symbols(tickers)
    if not names:
        raise PipelineStageError('VALIDATION_FAILED', ValueError('At least one ticker is required'))
    started = time.perf_counter()
    LOG.info('[API] BATCH_REQUEST tickers=%s start=%s', ','.join(names), start)
    fetch_started = time.perf_counter()
    try:
        if fetcher is None:
            import yfinance as yf
            fetcher = yf.download
        response = fetcher(list(names), start=str(start), auto_adjust=True,
                           progress=False, threads=False)
    except Exception as exc:
        fetch_duration = time.perf_counter()-fetch_started
        LOG.error('[FETCH] FAILED status=FETCH_FAILED duration=%.3fs reason=%s',
                  fetch_duration, type(exc).__name__)
        raise PipelineStageError('FETCH_FAILED', exc) from exc
    fetch_duration = time.perf_counter()-fetch_started
    fetched_at = datetime.now(timezone.utc)
    LOG.info('[FETCH] SUCCESS duration=%.3fs', fetch_duration)

    validation_started = time.perf_counter()
    try:
        raw, clean, audit, summary = validate_prices(normalize_close(response, names), names,
                                                      anomaly_threshold=anomaly_threshold,
                                                      log=not calendar_validation_pending,
                                                      structural_only=calendar_validation_pending,
                                                      source_counts=response.attrs.get('source_counts'))
        if clean.empty or not clean.notna().any().any():
            raise ValueError('Batch has no validated price observations')
    except Exception as exc:
        validation_duration = time.perf_counter()-validation_started
        LOG.error('[VALIDATION] FAILED status=VALIDATION_FAILED duration=%.3fs reason=%s',
                  validation_duration, type(exc).__name__)
        raise PipelineStageError('VALIDATION_FAILED', exc) from exc
    validation_duration = time.perf_counter()-validation_started
    summary.update(initial_fetch_seconds=fetch_duration, initial_validation_seconds=validation_duration,
                   initial_provider_calls=response.attrs.get('provider_adapter_calls'),
                   initial_fetcher_calls=1)
    LOG.info('[VALIDATION] SUCCESS usable_prices=%d duration=%.3fs',
             summary['retained'], validation_duration)
    elapsed = time.perf_counter()-started
    ttl = adaptive_ttl(elapsed)
    timestamp = datetime.now(timezone.utc)
    LOG.info('[PIPELINE] TOTAL duration=%.3fs; adaptive TTL=%dmin', elapsed, ttl//60)
    raw.attrs.update({name: response.attrs[name] for name in ('bar_evidence', 'asset_metadata', 'source_counts')
                      if name in response.attrs})
    return DataResult(raw, clean, audit, summary, timestamp, elapsed, ttl,
                      source=source_name, fetched_at=fetched_at)

@dataclass
class _CacheEntry:
    result: DataResult
    anchored_at: float
    age_at_anchor: float

    @classmethod
    def create(cls, result):
        age = (datetime.now(timezone.utc) - result.loaded_at).total_seconds()
        return cls(result, time.monotonic(), age if age >= 0 else float('inf'))

    def age(self):
        wall_age = (datetime.now(timezone.utc) - self.result.loaded_at).total_seconds()
        current = time.monotonic()
        self.age_at_anchor = max(wall_age, self.age_at_anchor + max(0., current - self.anchored_at))
        self.anchored_at = current
        return self.age_at_anchor


def _isolated_result(result, **overrides):
    """Copy mutable caller data without copying immutable scalar values."""
    values = {}
    for item in fields(result):
        value = getattr(result, item.name)
        if isinstance(value, pd.DataFrame):
            copied = value.copy()
            copied.index = value.index.copy(deep=True)
            copied.columns = value.columns.copy(deep=True)
            for position, dtype in enumerate(value.dtypes):
                if dtype == object:
                    column = value.iloc[:, position]
                    copied.isetitem(position, np.fromiter(
                        (deepcopy(cell) for cell in column), dtype=object, count=len(column)))
            values[item.name] = copied
        elif isinstance(value, dict):
            values[item.name] = deepcopy(value)
    return replace(result, **(values | overrides))


class DataCache:
    """One shared generation per request scope and instance, with independent caller data."""

    def __init__(self, store=None, calendar_manager=None, *, waiter_timeout=None,
                 initial_deadline=None, max_entries=None, initial_clock=time.monotonic):
        self.store = store
        self.calendar_manager = calendar_manager
        self.waiter_timeout = waiter_timeout
        self.initial_deadline, self.max_entries = resolve_cache_controls(initial_deadline, max_entries)
        self.initial_clock = initial_clock
        self._entries = OrderedDict()
        self._busy_keys = set()
        self._flights = {}
        self._lock = threading.Lock()
        self._counts = Counter()

    def _count(self, event, amount=1):
        with self._lock:
            self._counts[event] += amount

    def metrics(self):
        with self._lock:
            counts = dict(self._counts)
            eligible = counts.get('cache_lookups', 0) - counts.get('forced_refreshes', 0)
            counts['fresh_hit_rate'] = counts.get('fresh_cache_hits', 0) / eligible if eligible else None
            counts['current_cache_entries'] = len(self._entries)
            counts['active_generations'] = len(self._flights)
            counts['active_initial_workers_this_cache'] = len(self._busy_keys)
            counts['pending_initial_workers'] = 0
            return counts

    def _await(self, flight):
        if self.waiter_timeout is not None:
            # Legacy explicit library opt-out can stop this caller earlier, never extend the generation.
            if not wait((flight.outcome,), timeout=self.waiter_timeout).done:
                self._count('single_flight_timeouts')
                raise PipelineStageError('WAIT_TIMEOUT', TimeoutError('Shared market data load still running'))
        else:
            flight.ready.wait()
            if flight.deadline is not None:
                wait((flight.candidate,), timeout=max(0., flight.deadline-flight.clock()))
                # The leader owns fallback selection and any authorized local commit.
        return flight.outcome.result()

    def _remember(self, key, entry):
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            if len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._counts['lru_evictions'] += 1

    def _initial(self, key, flight, download):
        with self._lock:
            if key in self._busy_keys or not SLOTS.acquire(blocking=False):
                self._counts['initial_admission_rejected'] += 1
                raise PipelineStageError('INITIAL_BUSY', RuntimeError('Initial fetch capacity unavailable'))
            self._busy_keys.add(key)
        finished = threading.Event()
        flight.admit(self.initial_deadline, self.initial_clock)

        def release():
            with self._lock:
                self._busy_keys.remove(key)
                SLOTS.release()
            finished.set()

        def work():
            started = time.perf_counter()
            try:
                self._count('logical_batch_fetches')
                if flight.clock() >= flight.deadline:
                    raise InitialExpired('Initial data generation expired')
                candidate = download()
            except BaseException as exc:
                flight.resolve(error=exc)
            else:
                if not flight.resolve(value=candidate):
                    self._count('late_initial_results_discarded')
            finally:
                self._count('initial_worker_seconds_total', time.perf_counter() - started)
                release()

        try:
            threading.Thread(target=work, name='market-initial-fetch', daemon=True).start()
        except Exception as exc:
            release()
            flight.resolve(error=exc)
            raise PipelineStageError('INITIAL_START_FAILED', exc) from exc
        self._count('initial_admitted')
        waiting = time.perf_counter()
        try:
            candidate = flight.await_candidate()
        except InitialExpired as exc:
            self._count('initial_deadline_expired')
            raise PipelineStageError('INITIAL_TIMEOUT', exc) from exc
        except BaseException:
            finished.wait()
            raise
        finally:
            self._count('initial_caller_wait_seconds_total', time.perf_counter() - waiting)
        finished.wait()
        return candidate

    def get(self, tickers, start, refresh=False, fetcher=None, anomaly_threshold=0.35,
            source_id='yahoo_legacy', source_name='Yahoo Finance', retry_fetcher=None,
            retry_sleeper=time.sleep, retry_monotonic=time.monotonic,
            retry_budget_seconds=SELECTIVE_DEADLINE, verification_fetcher=None):
        started = time.perf_counter()
        names = unique_symbols(tickers)
        start = str(pd.Timestamp(start).date())
        key = (tuple(sorted(names)), start, float(anomaly_threshold), source_id)
        token = (key, bool(refresh))
        hit = None
        with self._lock:
            self._counts['cache_lookups'] += 1
            if refresh:
                self._counts['forced_refreshes'] += 1
            forced = self._flights.get((key, True))
            normal = self._flights.get((key, False))
            flight = forced or (normal if not refresh else None)
            old = self._entries.get(key)
            age = old.age() if old and not refresh and flight is None else None
            if flight is not None:
                self._counts['single_flight_waiters'] += 1
                lookup = 'SHARED_FETCH'
            elif age is not None and self._can_serve_fresh(old.result, age):
                self._counts['fresh_cache_hits'] += 1
                lookup = 'CACHE_HIT'
                self._entries.move_to_end(key)
                hit = old.result
            else:
                if refresh:
                    lookup = 'FORCED_REFRESH'
                elif age is not None and age >= old.result.ttl_seconds:
                    self._counts['expired_lookups'] += 1
                    lookup = 'CACHE_EXPIRED'
                else:
                    self._counts['cache_misses'] += 1
                    lookup = 'CACHE_MISS'
                self._counts['single_flight_leaders'] += 1
                self._flights[token] = Generation()
                leader = self._flights[token]

        try:
            if hit is not None:
                result = _isolated_result(hit, cache_status='HIT', retrieval_source='RAM_CACHE',
                                          age_seconds=age)
            elif flight is not None:
                shared = self._await(flight)
                result = _isolated_result(shared, shared_fetch=True)
            else:
                try:
                    if refresh and normal is not None:
                        # Reserve the next generation before waiting, so concurrent refreshes join it.
                        if not wait((normal.outcome,), timeout=self.waiter_timeout).done:
                            self._count('single_flight_timeouts')
                            raise PipelineStageError('WAIT_TIMEOUT', TimeoutError('Previous load still running'))
                    result = self._load(key, leader, names, refresh, fetcher, source_name, retry_fetcher,
                                        retry_sleeper, retry_monotonic, retry_budget_seconds,
                                        verification_fetcher)
                except BaseException as exc:
                    with self._lock:
                        leader.outcome.set_exception(exc)
                        leader.ready.set()
                        del self._flights[token]
                    raise
                else:
                    with self._lock:
                        leader.outcome.set_result(result)
                        leader.ready.set()
                        del self._flights[token]
                    result = _isolated_result(result)
            result.retrieval_seconds = time.perf_counter() - started
            result.lookup_status = lookup
            return result
        except Exception:
            self._count('unavailable_requests')
            raise

    def _can_serve_fresh(self, result, age):
        return (age < result.ttl_seconds
                and (self.calendar_manager is None or
                     (result.sessions_by_ticker and 'anomaly_candidates' in result.summary)))

    def _restore(self, key):
        if self.store is None:
            return None
        names, start, threshold, source_id = key
        self._count('snapshot_restore_attempts')
        keys = [self.store.key(names, start, threshold, source_id=source_id, schema=schema)
                for schema in (4, 3, 2, 1)]
        try:
            snapshot = self.store.load_latest(
                keys, tickers=names, start=start, now=datetime.now(timezone.utc),
                on_reject=lambda *_: self._count('snapshot_rejections'),
            )
        except Exception as exc:
            self._count('snapshot_read_failures')
            LOG.warning('[STORE] READ_FAILED reason=%s', type(exc).__name__)
            return None
        if snapshot is not None:
            self._count('snapshot_restore_successes')
            return _CacheEntry.create(snapshot)
        return None

    def _load(self, key, flight, names, refresh, fetcher, source_name, retry_fetcher,
              retry_sleeper, retry_monotonic, retry_budget_seconds, verification_fetcher):
        _, start, anomaly_threshold, source_id = key
        with self._lock:
            old = self._entries.get(key)
        checked_disk = old is None
        from_disk = False
        if checked_disk:
            old = self._restore(key)
            if old is not None:
                from_disk = True
                self._remember(key, old)
                age = old.age()
                if not refresh and self._can_serve_fresh(old.result, age):
                    return replace(old.result, age_seconds=age, retrieval_source='SNAPSHOT')

        try:
            result = self._initial(
                key, flight, lambda: self._download(
                    names, start, fetcher, anomaly_threshold, source_name, old, retry_fetcher,
                    retry_sleeper, retry_monotonic, retry_budget_seconds, verification_fetcher))
        except PipelineStageError as exc:
            self._count(exc.stage.lower().replace('_failed', '_failures'))
            disk = None if checked_disk else self._restore(key)
            if disk is not None and (old is None or disk.result.loaded_at > old.result.loaded_at):
                old = disk
                from_disk = True
                self._remember(key, old)
            if old is None:
                raise
            self._count('stale_fallbacks')
            LOG.warning('[CACHE] STALE_FALLBACK failure_stage=%s candidate=%s',
                        exc.stage, 'SNAPSHOT' if from_disk else 'RAM_CACHE')
            return replace(old.result, cache_status='DISK_STALE_FALLBACK' if from_disk else 'STALE_FALLBACK',
                           failure_stage=exc.stage, age_seconds=old.age(),
                           retrieval_source='SNAPSHOT' if from_disk else 'RAM_CACHE')

        entry = _CacheEntry.create(result)
        if self.store is not None:
            try:
                disk_key = self.store.key(names, start, anomaly_threshold, source_id=source_id)
                result.snapshot_id = self.store.save(result, disk_key)
                result.persistence_status = 'COMMITTED'
            except Exception as exc:
                self._count('storage_failures')
                result.persistence_status = 'FAILED'
                result.failure_stage = 'STORAGE_FAILED'
                LOG.error('[STORE] FAILED status=STORAGE_FAILED reason=%s', type(exc).__name__)
                LOG.warning('[AVAILABILITY] Serving validated data from RAM')

        result.published_at = datetime.now(timezone.utc)
        LOG.info('[CACHE] READY persistence=%s ttl=%dmin', result.persistence_status, result.ttl_seconds//60)
        self._remember(key, entry)
        return replace(result, cache_status='REFRESHED' if refresh else result.cache_status,
                       retrieval_source='MARKET_LOADER', age_seconds=entry.age())


    def _download(self, names, start, fetcher, anomaly_threshold, source_name, old,
                  retry_fetcher, retry_sleeper, retry_monotonic, retry_budget_seconds,
                  verification_fetcher):
        result = perform_download(names, start, fetcher, anomaly_threshold, source_name=source_name,
                                  calendar_validation_pending=self.calendar_manager is not None)
        adapters = result.summary.get('initial_provider_calls')
        if adapters is not None:
            self._count('provider_adapter_calls_reported', adapters)
        if self.calendar_manager is not None:
            from calendar_quality import apply_calendar_quality
            try:
                result = apply_calendar_quality(
                    result, names, start, self.calendar_manager, retry_fetcher,
                    sleeper=retry_sleeper, monotonic=retry_monotonic,
                    retry_budget_seconds=retry_budget_seconds, anomaly_threshold=anomaly_threshold,
                    verification_fetcher=verification_fetcher,
                )
                if result.clean.empty or not result.clean.notna().any().any():
                    raise ValueError('Calendar pipeline returned no validated prices')
            except Exception as exc:
                raise PipelineStageError('VALIDATION_FAILED', exc) from exc
            self._count('calendar_fetch_attempts_reported',
                        result.summary.get('calendar_api_calls', 0)
                        + result.summary.get('vix_calendar_fetch_attempts', 0))
            self._count('selective_retry_requests_reported', result.summary.get('retry_provider_calls', 0))
            self._count('verification_requests_reported', result.summary.get('verification_requests', 0))
            if (old is not None and any(old.result.sessions_by_ticker.values())
                    and result.summary.get('equity_calendar_status') == 'CALENDAR_UNKNOWN'):
                raise PipelineStageError('CALENDAR_UNAVAILABLE', ValueError('Equity calendar unavailable'))
        return result
