"""Calendar-aware missing classification, bounded retry, and formula eligibility."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import time
from email.utils import parsedate_to_datetime
from numbers import Real
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from cache_configuration import SELECTIVE_DEADLINE, adaptive_ttl
from anomaly_quality import resolve_anomalies
from data_pipeline import DataResult, LOG, normalize_close, safe_session_returns, validate_prices
from retry_transport import RetryTransportBusy, fetch_before_deadline as _fetch_before_deadline
from trading_calendar import (
    EQUITY_CALENDAR_ID,
    VIX_CALENDAR_ID,
    TradingCalendarManager,
    classify_ticker_observations,
    expected_equity_sessions,
)

NEW_YORK = ZoneInfo('America/New_York')
VIX_SYMBOL = '^VIX'
MAX_RETRY_ATTEMPTS = 2
RETRY_DELAYS_SECONDS = (1.0, 2.0)
RETRY_BUDGET_SECONDS = SELECTIVE_DEADLINE


def _contiguous_ranges(missing_dates: list[date], ordered_sessions: list[date]) -> list[tuple[date, date]]:
    positions = {session: position for position, session in enumerate(ordered_sessions)}
    ordered = sorted(set(missing_dates), key=lambda day: positions.get(day, -1))
    groups: list[list[date]] = []
    for day in ordered:
        if not groups or positions.get(day, -2) != positions.get(groups[-1][-1], -1) + 1:
            groups.append([day])
        else:
            groups[-1].append(day)
    return [(group[0], group[-1]) for group in groups]


def _retry_after_seconds(exc, now: datetime) -> float:
    response = getattr(exc, 'response', None)
    headers = getattr(response, 'headers', None) or getattr(exc, 'headers', None) or {}
    value = headers.get('Retry-After') or headers.get('retry-after')
    try:
        return max(0.0, float(value)) if value is not None else 0.0
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(value)
            return max(0.0, (retry_at - now).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 0.0


def _insert_retry_observation(frame: pd.DataFrame, ticker: str, day: date, value) -> pd.DataFrame:
    result = frame.copy(deep=True)
    stamp = pd.Timestamp(day)
    if ticker not in result.columns:
        result[ticker] = np.nan
    column_position = next(position for position, column in enumerate(result.columns) if column == ticker)
    matching = np.flatnonzero(result.index == stamp)
    if len(matching):
        if not isinstance(value, Real):
            result.isetitem(column_position, result.iloc[:, column_position].astype(object))
        result.iat[matching[0], column_position] = value
    else:
        values = [np.nan] * len(result.columns)
        values[column_position] = value
        new_row = pd.DataFrame([values], index=[stamp], columns=result.columns)
        result = pd.concat([result, new_row]).sort_index(kind='stable')
    return result


def _formula_audit(clean: pd.DataFrame, sessions_by_ticker: dict[str, list[date]],
                   calendar_status_by_ticker: dict[str, str], equity_status: dict[date, str],
                   vix_status: dict[date, str]) -> pd.DataFrame:
    returns = safe_session_returns(clean, sessions_by_ticker)
    records = []
    for ticker in clean.columns:
        eligible_dates = set(sessions_by_ticker.get(ticker, []))
        ticker_calendar_status = calendar_status_by_ticker.get(ticker, 'CALENDAR_UNKNOWN')
        ordered_sessions = sessions_by_ticker.get(ticker, [])
        previous_by_day = {ordered_sessions[index]: ordered_sessions[index - 1]
                           for index in range(1, len(ordered_sessions))}
        for stamp, price in clean[ticker].items():
            day = stamp.date()
            price_eligible = day in eligible_dates and pd.notna(price)
            return_value = returns.at[stamp, ticker] if stamp in returns.index else np.nan
            return_eligible = pd.notna(return_value)
            if ticker == VIX_SYMBOL and day not in eligible_dates:
                reason = vix_status.get(day, 'CALENDAR_UNKNOWN')
            elif ticker_calendar_status == 'CALENDAR_UNKNOWN':
                reason = 'CALENDAR_UNKNOWN'
            elif day not in eligible_dates:
                reason = equity_status.get(day, 'NOT_EXPECTED_SESSION')
            elif not price_eligible:
                reason = 'PRICE_MISSING_OR_INVALID'
            elif day not in previous_by_day:
                reason = 'NO_PREVIOUS_EXPECTED_SESSION'
            elif pd.isna(clean.at[pd.Timestamp(previous_by_day[day]), ticker]):
                reason = 'PREVIOUS_SESSION_MISSING'
            else:
                reason = ''
            records.append({
                'Ticker': ticker, 'Date': day, 'Clean': price,
                'Price_Eligible': bool(price_eligible),
                'Return': return_value,
                'Return_Eligible': bool(return_eligible),
                'Formula_Block_Reason': reason,
            })
    return pd.DataFrame(records, columns=['Ticker', 'Date', 'Clean', 'Price_Eligible',
                                          'Return', 'Return_Eligible', 'Formula_Block_Reason'])


def _vix_audit(raw, snapshot, end_day):
    raw_rows = classify_ticker_observations(
        VIX_SYMBOL, raw, [], calendar_status='CALENDAR_UNKNOWN', session_status=[])
    by_day = {row['Date']: row for row in raw_rows}
    published = set(snapshot.published_dates)
    records = []
    for day in sorted(set(by_day) | published | {end_day}):
        row = by_day.get(day, {'Ticker': VIX_SYMBOL, 'Date': day, 'Raw_Present': False,
                               'Raw': np.nan, 'Observed_Price': False})
        if day in published:
            status = 'EXPECTED_SESSION' if row['Observed_Price'] else 'UNRESOLVED_VIX_MISSING'
            evidence = 'Historical close date published by Cboe'
            action = 'NO_RETRY' if row['Observed_Price'] else 'BLOCK_FORMULA'
            expected = True
        elif snapshot.status != 'CALENDAR_UNKNOWN' and snapshot.coverage_start <= day <= snapshot.coverage_end:
            status = 'NO_CBOE_CLOSE_ENTRY'
            evidence = 'No published close entry in Cboe reference'
            action = 'REVIEW_KEEP_RAW' if row['Observed_Price'] else 'NO_RETRY'
            expected = False
        else:
            status = 'CALENDAR_UNKNOWN'
            evidence = ('Current Yahoo daily-bar finalization unverified' if day == end_day
                        else 'Date outside verified Cboe historical coverage')
            action = 'BLOCK_PENDING_CALENDAR'
            expected = None
        row.update(Session_Status=status, Expected_Observation=expected, Issue=status,
                   Evidence=evidence, Action=action, Calendar_ID=VIX_CALENDAR_ID,
                   Calendar_Source=snapshot.source, Source='Yahoo Finance')
        records.append(row)
    return records


def apply_calendar_quality(result: DataResult, tickers: tuple[str, ...], start,
                           calendar_manager: TradingCalendarManager,
                           retry_fetcher: Callable | None = None, *,
                           now: Callable[[], datetime] | None = None,
                           sleeper: Callable[[float], None] = time.sleep,
                           monotonic: Callable[[], float] = time.monotonic,
                           retry_budget_seconds: float = RETRY_BUDGET_SECONDS,
                           anomaly_threshold: float = 0.35,
                           verification_fetcher: Callable | None = None) -> DataResult:
    pipeline_started = time.perf_counter()
    now_value = (now or (lambda: datetime.now(timezone.utc)))()
    start_day = pd.Timestamp(start).date()
    end_day = now_value.astimezone(NEW_YORK).date()
    equities = tuple(ticker for ticker in tickers if ticker != VIX_SYMBOL)
    equity_snapshot = None
    if equities:
        equity_snapshot = calendar_manager.get_equity_calendar(start_day, end_day)
    vix_snapshot = calendar_manager.get_vix_calendar(start_day, end_day) if VIX_SYMBOL in tickers else None

    if equity_snapshot is not None:
        equity_expected, session_rows = expected_equity_sessions(equity_snapshot, now=now_value)
    else:
        equity_expected, session_rows = [], []
    session_status = {row['Date']: row['Session_Status'] for row in session_rows}
    sessions_by_ticker = {ticker: list(equity_expected) for ticker in equities}
    calendar_status_by_ticker = {ticker: (equity_snapshot.status if equity_snapshot else 'CALENDAR_UNKNOWN')
                                 for ticker in equities}
    if VIX_SYMBOL in tickers:
        sessions_by_ticker[VIX_SYMBOL] = list(vix_snapshot.published_dates)
        calendar_status_by_ticker[VIX_SYMBOL] = vix_snapshot.status

    detection_started = time.perf_counter()
    vix_records = _vix_audit(result.raw, vix_snapshot, end_day) if vix_snapshot else []
    calendar_records = list(vix_records)
    retry_candidates: dict[str, list[date]] = {}
    for ticker in equities:
        ticker_records = classify_ticker_observations(
            ticker, result.raw, equity_expected,
            calendar_status=equity_snapshot.status if equity_snapshot else 'CALENDAR_UNKNOWN',
            session_status=session_rows,
        )
        for row in ticker_records:
            row.update({'Calendar_ID': EQUITY_CALENDAR_ID,
                        'Calendar_Source': equity_snapshot.source if equity_snapshot else 'UNKNOWN',
                        'Source': 'Alpaca'})
        calendar_records.extend(ticker_records)
        retry_candidates[ticker] = [row['Date'] for row in ticker_records
                                    if row['Session_Status'] == 'MISSING_PRICE']

    initial_missing = sum(row['Session_Status'] == 'MISSING_PRICE' for row in calendar_records)
    unknown_missing = sum(row['Session_Status'] == 'UNKNOWN_MISSING' for row in calendar_records)

    detection_seconds = time.perf_counter() - detection_started
    retry_records = []
    working = pd.DataFrame(result.raw, copy=True)
    source_counts = result.raw.attrs.get('source_counts', {})
    retry_started = monotonic()
    retry_budget_seconds = min(retry_budget_seconds, RETRY_BUDGET_SECONDS)
    deadline = retry_started + retry_budget_seconds
    next_request_at = retry_started
    request_count = observations_requested = 0
    retry_busy = False
    validation_seconds = 0.0
    recovered_dates = set()
    bar_evidence = dict(result.raw.attrs.get('bar_evidence', {}))
    recovery_bars = {}
    verified_sessions = {ticker: sessions_by_ticker[ticker] for ticker in equities
                         if calendar_status_by_ticker[ticker] == 'VERIFIED'}

    def validate(frame, *, log=False):
        nonlocal validation_seconds
        started = time.perf_counter()
        try:
            return validate_prices(frame, tickers, anomaly_threshold,
                                   sessions_by_ticker=verified_sessions, log=log, structural_only=True,
                                   source_counts=source_counts)
        finally:
            validation_seconds += time.perf_counter() - started

    if retry_fetcher is not None and verified_sessions:
        for attempt, delay in enumerate(RETRY_DELAYS_SECONDS[:MAX_RETRY_ATTEMPTS], start=1):
            ranges_to_tickers = {}
            for ticker, days in retry_candidates.items():
                pending = [day for day in days if (ticker, day) not in recovered_dates]
                for batch_start, batch_end in _contiguous_ranges(pending, equity_expected):
                    ranges_to_tickers.setdefault((batch_start, batch_end), []).append(ticker)
            if not ranges_to_tickers:
                break
            next_request_at = max(next_request_at, monotonic() + delay)
            for (batch_start, batch_end), batch_tickers in ranges_to_tickers.items():
                current_time = monotonic()
                if max(next_request_at, current_time) >= deadline:
                    break
                if current_time < next_request_at:
                    sleeper(next_request_at - current_time)
                call_started = monotonic()
                if call_started >= deadline:
                    break
                keys = [(ticker, day) for ticker in batch_tickers for day in retry_candidates[ticker]
                        if batch_start <= day <= batch_end and (ticker, day) not in recovered_dates]
                retry_after = 0.0
                proposed = {}
                try:
                    args = (tuple(batch_tickers), batch_start, batch_end + timedelta(days=1))
                    response = _fetch_before_deadline(retry_fetcher, args, deadline, monotonic)
                    normalized = (normalize_close(response, tuple(batch_tickers))
                                  if response is not None and not response.empty else pd.DataFrame())
                    for ticker, day in keys:
                        values = normalized.loc[normalized.index == pd.Timestamp(day),
                                                normalized.columns == ticker].to_numpy().ravel()
                        count = response.attrs.get('source_counts', {}).get((ticker, pd.Timestamp(day))) if response is not None else None
                        if count is not None:
                            values = values[:count]
                        if len(values) > 1:
                            proposed[(ticker, day)] = ('DUPLICATE_RESPONSE', values.tolist())
                        elif len(values) and pd.notna(values[0]):
                            proposed[(ticker, day)] = ('RESPONSE_RECEIVED', values[0])
                            recovery_bars[(ticker, day)] = response.attrs.get('bar_evidence', {}).get((ticker, day))
                except RetryTransportBusy:
                    retry_busy = True
                    status = 'SKIPPED_TRANSPORT_BUSY'
                except Exception as exc:
                    retry_after = _retry_after_seconds(exc, (now or (lambda: datetime.now(timezone.utc)))())
                    next_request_at = monotonic() + retry_after
                    status = f'REQUEST_FAILED:{type(exc).__name__}'
                else:
                    status = 'NO_OBSERVATION'
                if not retry_busy:
                    request_count += 1
                    observations_requested += len(keys)
                elapsed_call = monotonic() - call_started

                candidates = {key: value for key, (state, value) in proposed.items()
                              if state == 'RESPONSE_RECEIVED'}
                rejection_reasons = {}
                # Validate in context, then remove rejected observations before checking any
                # remaining candidates again. Rejected prices cannot become anomaly baselines.
                while candidates and monotonic() < deadline:
                    trial = working
                    for (ticker, day), value in candidates.items():
                        trial = _insert_retry_observation(trial, ticker, day, value)
                    _, trial_clean, trial_audit, _ = validate(trial)
                    accepted = {key: value for key, value in candidates.items()
                                if pd.notna(trial_clean.at[pd.Timestamp(key[1]), key[0]])}
                    for row in trial_audit.itertuples(index=False):
                        key = (row.Ticker, pd.Timestamp(row.Date).date()) if row.Date != '' else None
                        if key in candidates and key not in accepted:
                            rejection_reasons[key] = row.Issue
                    if len(accepted) == len(candidates):
                        if monotonic() < deadline:
                            working = trial
                            recovered_dates.update(accepted)
                        break
                    candidates = accepted

                for ticker, day in keys:
                    key = (ticker, day)
                    state, value = proposed.get(key, (status, np.nan))
                    if state == 'RESPONSE_RECEIVED':
                        if key in recovered_dates:
                            state = 'RECOVERED'
                        elif monotonic() >= deadline:
                            state = 'BUDGET_EXHAUSTED'
                        else:
                            state = 'REJECTED_BY_VALIDATION'
                    retry_records.append({
                        'Ticker': ticker, 'Date': day, 'Source': 'Alpaca', 'Attempt': 0 if retry_busy else attempt,
                        'Result': state, 'Retry_Value': value, 'Duration_Seconds': elapsed_call,
                        'Retry_After_Seconds': retry_after,
                        'Validation_Issue': rejection_reasons.get(key),
                    })
                if retry_busy:
                    break
            if retry_busy:
                break
    retry_elapsed = monotonic() - retry_started

    _, clean, audit, summary = validate(working)
    while recovered_dates:
        rejected = {key for key in recovered_dates if pd.isna(clean.at[pd.Timestamp(key[1]), key[0]])}
        if not rejected:
            break
        # Rebuild the overlay so a rejected recovery cannot affect a later raw close.
        recovered_dates.difference_update(rejected)
        accepted = {(ticker, day): working.at[pd.Timestamp(day), ticker]
                    for ticker, day in recovered_dates}
        working = pd.DataFrame(result.raw, copy=True)
        for (ticker, day), value in accepted.items():
            working = _insert_retry_observation(working, ticker, day, value)
        _, clean, audit, summary = validate(working)
    if clean.empty or not clean.notna().any().any():
        raise ValueError('Calendar-aware validation produced no usable prices')
    expected_dates = set(equity_expected) | set(sessions_by_ticker.get(VIX_SYMBOL, ()))
    clean = clean.reindex(clean.index.union(pd.DatetimeIndex(sorted(expected_dates))))
    bar_evidence.update({key: recovery_bars[key] for key in recovered_dates if recovery_bars.get(key)})
    clean, anomaly_audit, verification_evidence, hybrid_summary = resolve_anomalies(
        result.raw, clean, sessions_by_ticker, bar_evidence, audit, verification_fetcher,
        deadline=deadline, clock=monotonic, sleeper=sleeper,
        next_request_at=next_request_at,
        retry_after=lambda exc: _retry_after_seconds(exc, (now or (lambda: datetime.now(timezone.utc)))()),
        prior_retries=retry_records, metadata=result.raw.attrs.get('asset_metadata'),
    )
    summary['retained'] = int(clean.notna().sum().sum())
    summary['anomalies'] = hybrid_summary['anomaly_candidates']
    summary['structural_errors'] = summary['invalid'] + summary['excluded'] + int(
        anomaly_audit.get('OHLC_Status', pd.Series(dtype=object)).eq('OHLC_INCONSISTENT').sum())
    recovered_dates = {key for key in recovered_dates
                       if pd.notna(clean.at[pd.Timestamp(key[1]), key[0]])}
    for record in retry_records:
        if record['Result'] == 'RECOVERED' and (record['Ticker'], record['Date']) not in recovered_dates:
            record['Result'] = 'REJECTED_BY_FINAL_VALIDATION'
    for row in calendar_records:
        if row['Session_Status'] == 'MISSING_PRICE' and (row['Ticker'], row['Date']) in recovered_dates:
            row['Session_Status'] = 'RECOVERED'
            row['Issue'] = 'RECOVERED'
            row['Action'] = 'RETRY_VALIDATED'
            row['Evidence'] = 'Retry response passed final shared validation'
        elif row['Session_Status'] == 'MISSING_PRICE':
            row['Session_Status'] = 'UNRESOLVED_MISSING'
            row['Issue'] = 'UNRESOLVED_MISSING'
            row['Action'] = 'BLOCK_FORMULA'
            row['Evidence'] = 'Expected completed session; no retry value passed validation'

    retry_keys = {(row['Ticker'], row['Date']) for row in retry_records}
    for row in calendar_records:
        key = (row['Ticker'], row['Date'])
        if row['Session_Status'] == 'UNRESOLVED_MISSING' and key not in retry_keys:
            retry_records.append({
                'Ticker': key[0], 'Date': key[1], 'Source': 'Alpaca', 'Attempt': 0,
                'Result': ('SKIPPED_TRANSPORT_BUSY' if retry_busy
                               else 'RETRY_NOT_STARTED_OR_BUDGET_EXHAUSTED'),
                    'Retry_Value': np.nan,
                'Duration_Seconds': 0.0, 'Retry_After_Seconds': 0.0,
            })

    formula = _formula_audit(clean, sessions_by_ticker, calendar_status_by_ticker, session_status,
                             {row['Date']: row['Session_Status'] for row in vix_records})
    vix_formula = formula.loc[formula['Ticker'] == VIX_SYMBOL]
    if not anomaly_audit.empty:
        eligibility = formula[['Ticker', 'Date', 'Price_Eligible', 'Return_Eligible', 'Formula_Block_Reason']]
        anomaly_audit = anomaly_audit.merge(eligibility, how='left',
                                            left_on=['Ticker', 'Session_Date'], right_on=['Ticker', 'Date']).drop(columns='Date')
    result.anomaly_audit = anomaly_audit
    result.verification_evidence = verification_evidence
    result.clean = clean
    result.audit = audit
    result.summary = {**result.summary, **summary, **hybrid_summary,
                      'raw_rows': len(result.raw),
                      'raw_cells': result.raw.size,
                      'validation_input_cells': working.size,
                      'retry_requests': request_count,
                      'retry_skipped_busy_observations': sum(
                          row['Result'] == 'SKIPPED_TRANSPORT_BUSY' for row in retry_records),
                      'retry_observations_requested': observations_requested,
                      'retry_recovered': len(recovered_dates),
                      'retry_unresolved': max(0, sum(1 for row in calendar_records
                                                     if row['Session_Status'] == 'UNRESOLVED_MISSING')),
                      'retry_elapsed_seconds': retry_elapsed,
                      'calendar_expected_sessions': len(equity_expected),
                      'equity_calendar_status': equity_snapshot.status if equity_snapshot else 'NOT_REQUESTED',
                      'equity_calendar_diagnostics': list(getattr(equity_snapshot, 'diagnostics', ())),
                      'vix_calendar_status': calendar_status_by_ticker.get(VIX_SYMBOL, 'NOT_REQUESTED'),
                      'vix_calendar_fetch_attempts': vix_snapshot.fetch_attempts if vix_snapshot else 0,
                      'vix_expected_sessions': len(sessions_by_ticker.get(VIX_SYMBOL, ())),
                      'vix_raw_prices': sum(row['Observed_Price'] for row in vix_records),
                      'vix_clean_prices': int(vix_formula['Clean'].count()),
                      'vix_price_eligible': int(vix_formula['Price_Eligible'].sum()),
                      'vix_return_eligible': int(vix_formula['Return_Eligible'].sum()),
                      'calendar_expected_observations': len(equity_expected) * len(equities),
                      'calendar_observed_expected': sum(row['Ticker'] != VIX_SYMBOL
                                                        and bool(row.get('Expected_Observation'))
                                                        and bool(row.get('Observed_Price'))
                                                        for row in calendar_records),
                      'calendar_initial_missing': initial_missing,
                      'calendar_unknown_missing': unknown_missing,
                      'calendar_non_trading_absent': sum(row['Session_Status'] in ('NON_TRADING_DAY', 'MARKET_HOLIDAY')
                                                        and not row.get('Observed_Price', False)
                                                        for row in calendar_records),
                      'calendar_unknown_tickers': sum(status == 'CALENDAR_UNKNOWN'
                                                      for status in calendar_status_by_ticker.values()),
                      'calendar_lookup_seconds': equity_snapshot.lookup_seconds if equity_snapshot else 0.0,
                      'calendar_api_calls': equity_snapshot.fetch_attempts if equity_snapshot else 0,
                      'retry_provider_calls': request_count,
                      'missing_detection_seconds': detection_seconds,
                      'calendar_validation_seconds': validation_seconds,
                      'formula_audit_cells': len(formula),
                      'formula_eligible_returns': int(formula['Return_Eligible'].sum()),
                      'eligible_prices': int(formula['Price_Eligible'].sum()),
                      'formula_blocked_returns': int((~formula['Return_Eligible']).sum())}
    result.retry_evidence = pd.DataFrame(retry_records, columns=[
        'Ticker', 'Date', 'Source', 'Attempt', 'Result', 'Retry_Value',
        'Duration_Seconds', 'Retry_After_Seconds', 'Validation_Issue',
    ])
    result.calendar_audit = pd.DataFrame(calendar_records)
    if 'Raw' in result.calendar_audit:
        result.calendar_audit['Raw'] = result.calendar_audit['Raw'].astype(object)
    result.formula_eligibility = formula
    result.sessions_by_ticker = sessions_by_ticker
    calendar_pipeline_seconds = time.perf_counter() - pipeline_started
    result.load_seconds += calendar_pipeline_seconds
    result.ttl_seconds = adaptive_ttl(result.load_seconds)
    result.loaded_at = datetime.now(timezone.utc)
    missing_counts = result.calendar_audit['Session_Status'].value_counts().to_dict() if not result.calendar_audit.empty else {}
    LOG.info('[CALENDAR] source=%s coverage=%s..%s cache=%s lookup=%.3fs',
             equity_snapshot.source if equity_snapshot else 'UNKNOWN', start_day, end_day,
             equity_snapshot.cache_status if equity_snapshot else 'MISS',
             equity_snapshot.lookup_seconds if equity_snapshot else 0.0)
    for ticker in tickers:
        ticker_sessions = len(sessions_by_ticker.get(ticker, []))
        LOG.info('[CALENDAR] ticker=%s expected_sessions=%d calendar=%s', ticker,
                 ticker_sessions, calendar_status_by_ticker.get(ticker, 'CALENDAR_UNKNOWN'))
    LOG.info('[QUALITY] expected_observations=%d observed_expected=%d retry_candidates=%d unresolved=%d unknown_missing=%d',
             result.summary['calendar_expected_observations'],
             result.summary['calendar_observed_expected'], initial_missing,
             result.summary['retry_unresolved'], unknown_missing)
    LOG.info('[QUALITY] non_trading=%d incomplete=%d unknown=%d',
             missing_counts.get('NON_TRADING_DAY', 0), missing_counts.get('SESSION_INCOMPLETE', 0),
             missing_counts.get('CALENDAR_UNKNOWN', 0))
    LOG.info('[SUMMARY] raw_cells=%d validation_input_cells=%d retained=%d invalid=%d duplicate=%d anomaly=%d',
             result.raw.size, working.size, summary['retained'], summary['invalid'],
             summary['duplicates'], summary['anomalies'])
    LOG.info('[RETRY] recovered=%d unresolved=%d calls=%d observations_requested=%d busy_skipped=%d elapsed=%.3fs budget=%.1fs',
             result.summary['retry_recovered'], result.summary['retry_unresolved'], request_count,
             observations_requested, result.summary['retry_skipped_busy_observations'],
             retry_elapsed, retry_budget_seconds)
    LOG.info('[ANOMALY] candidates=%d verified=%d corrected=%d unresolved=%d verification_calls=%d',
             hybrid_summary['anomaly_candidates'], hybrid_summary['verified_extremes'],
             hybrid_summary['corrected_errors'], hybrid_summary['unresolved_anomalies'],
             hybrid_summary['verification_requests'])
    LOG.info('[ANOMALY] structural=%.3fs classify=%.3fs threshold=%.3fs mad=%.3fs verification=%.3fs caller_wait=%.3fs',
             validation_seconds, hybrid_summary['asset_classification_seconds'],
             hybrid_summary['threshold_seconds'], hybrid_summary['mad_seconds'],
             hybrid_summary['verification_seconds'], hybrid_summary['caller_wait_seconds'])
    LOG.info('[FORMULA] eligible_returns=%d blocked_returns=%d audited_cells=%d',
             result.summary['formula_eligible_returns'], result.summary['formula_blocked_returns'], len(formula))
    detail_statuses = {'SESSION_INCOMPLETE', 'CALENDAR_UNKNOWN',
                       'UNKNOWN_MISSING', 'MISSING_PRICE', 'RECOVERED',
                       'UNRESOLVED_MISSING', 'CALENDAR_SOURCE_MISMATCH',
                       'UNRESOLVED_VIX_MISSING', 'NO_CBOE_CLOSE_ENTRY'}
    details = result.calendar_audit.loc[result.calendar_audit['Session_Status'].isin(detail_statuses)]
    for row in details.head(30).itertuples(index=False):
        LOG.info('[DETAIL] ticker=%s date=%s status=%s raw_present=%s action=%s',
                 row.Ticker, row.Date, row.Session_Status, row.Raw_Present, row.Action)
    LOG.info('[DETAIL] shown=%d total=%d; full calendar, retry and formula tables available as CSV',
             min(30, len(details)), len(details))
    for row in audit.loc[audit['Issue'] != 'MISSING_PRICE'].head(30).itertuples(index=False):
        LOG.info('[DETAIL] ticker=%s date=%s quality=%s action=%s',
                 row.Ticker, row.Date, row.Issue, row.Action)
    LOG.info('[PIPELINE] missing_detection=%.3fs calendar_validation=%.3fs total_before_storage=%.3fs',
             detection_seconds, validation_seconds, result.load_seconds)
    return result
