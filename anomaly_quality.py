"""Calendar-ordered anomaly screening and same-provider verification."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite, log, log1p, sqrt
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from data_pipeline import normalize_close
from retry_transport import RetryTransportBusy, fetch_before_deadline

THRESHOLDS = {'STOCK': .25, 'ETF': .15, 'VIX': .50, 'UNKNOWN': .35}
MAD_WINDOW = 60
MAD_MIN_OBSERVATIONS = 20
MAD_Z_THRESHOLD = 3.5
MAD_MIN_SCALE = 1e-10
# Reviewed symbol metadata, not pattern matching. Alpaca US_EQUITY alone cannot distinguish ETFs.
ASSETS = dict.fromkeys(('AAPL', 'MSFT', 'NVDA'), ('STOCK', 'Issuer common-stock listing'))
ASSETS.update(dict.fromkeys(('SPY', 'QQQ', 'IWM'), ('ETF', 'SEC fund listing')))
ASSETS['^VIX'] = ('VIX', 'Cboe spot index identity')
LEVERAGE = {'TQQQ': 3., 'SQQQ': -3.}
ASSETS.update(dict.fromkeys(LEVERAGE, ('ETF', 'ProShares issuer prospectus')))


@dataclass(frozen=True)
class BarEvidence:
    source: str
    basis: str
    feed: str
    open: object = None
    high: object = None
    low: object = None
    volume: object = None
    ohlc_basis: str | None = None
    timeframe: str = '1Day'
    timezone: str = 'America/New_York'

    @property
    def context(self):
        return self.source, self.basis, self.feed, self.timeframe, self.timezone


def number(value):
    try:
        if isinstance(value, (bool, np.bool_)):
            return None
        value = float(value)
        return value if isfinite(value) and value > 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def ohlc_status(bar, close):
    if bar is None or all(value is None or pd.isna(value) for value in (bar.open, bar.high, bar.low)):
        return 'NOT_AVAILABLE'
    if bar.ohlc_basis != bar.basis:
        return 'ADJUSTMENT_BASIS_MISMATCH'
    op, high, low, last = map(number, (bar.open, bar.high, bar.low, close))
    if None in (op, high, low, last) or not (low <= min(op, last) <= max(op, last) <= high):
        return 'OHLC_INCONSISTENT'
    return 'OHLC_CONSISTENT'


def rolling_mad(reference, observed):
    values = np.asarray(reference, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MAD_MIN_OBSERVATIONS or not np.isfinite(observed):
        return len(values), np.nan, np.nan, np.nan, 'MAD_UNAVAILABLE'
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad <= MAD_MIN_SCALE:
        return len(values), median, mad, np.nan, 'MAD_DEGENERATE'
    return len(values), median, mad, .6745 * (observed - median) / mad, 'MAD_AVAILABLE'


def _beyond(value, threshold):
    return abs(value) >= threshold or (np.isfinite(value) and np.isclose(abs(value), threshold, rtol=0, atol=1e-12))


def _agrees(a, b):
    return number(a) is not None and number(b) is not None and np.isclose(
        float(a), float(b), rtol=1e-8, atol=1e-8)


def _gap_screen(value, previous, horizon, threshold):
    """Threshold in directional log space, scaled by verified session transitions."""
    move = log(value) - log(previous)
    boundary = (log1p(threshold) if move >= 0 else -log1p(-threshold)) * sqrt(horizon)
    return _beyond(move, boundary), boundary


def _decision(raw, original, verification, previous, reference, threshold, asset, gap_horizon=None):
    value, bar, event, status = verification
    if status != 'RECEIVED':
        return np.nan, status, 'UNRESOLVED_ANOMALY', (), event
    source = 'Yahoo Finance' if asset == 'VIX' else 'Alpaca'
    if asset == 'VIX' or not event or event.get('source') != 'Alpaca' or not event.get('id'):
        event = None
    if (original is None or bar is None or original.context != bar.context
            or bar.source != source or bar.basis not in ('all', 'raw', 'split', 'dividend', 'yahoo_unadjusted')):
        return np.nan, 'CONTEXT_NOT_CONFIRMED', 'UNRESOLVED_ANOMALY', ('INSUFFICIENT_EVIDENCE',), event
    match = _agrees(raw, value)
    evidence = ['SOURCE_REPEATED_MATCH' if match else 'SOURCE_REPEATED_CONFLICT', 'ADJUSTMENT_CONFIRMED']
    status = ohlc_status(bar, value)
    evidence.append(status)
    if number(value) is None or status in ('OHLC_INCONSISTENT', 'ADJUSTMENT_BASIS_MISMATCH'):
        return np.nan, 'INVALID_VERIFICATION', 'UNRESOLVED_ANOMALY', tuple(evidence), event
    if status == 'NOT_AVAILABLE':
        return np.nan, 'INSUFFICIENT_EVIDENCE', 'UNRESOLVED_ANOMALY', tuple(evidence), event
    same_ohl = all(_agrees(getattr(original, field), getattr(bar, field)) for field in ('open', 'high', 'low'))
    event_kind = event.get('kind') if event else None
    if event_kind:
        evidence.append('CORPORATE_ACTION_CONFIRMED')
    adjusted_event = ((event_kind in ('forward_split', 'reverse_split') and bar.basis in ('all', 'split'))
                      or (event_kind in ('cash_dividend', 'stock_dividend') and bar.basis in ('all', 'dividend')))
    if match and same_ohl and ohlc_status(original, raw) == 'OHLC_CONSISTENT':
        if adjusted_event:
            return float(raw), 'SUFFICIENT_PROVIDER_EVIDENCE', 'CORPORATE_ACTION', tuple(evidence), event
        if not event_kind and number(previous) is not None:
            opening_move = float(bar.open) / previous - 1
            closing_move = float(value) / previous - 1
            if opening_move * closing_move > 0 and abs(opening_move) >= abs(closing_move) / 2:
                evidence.append('OPEN_CORROBORATES_DIRECTION_AND_MAGNITUDE')
                return float(raw), 'SUFFICIENT_PROVIDER_EVIDENCE', 'VERIFIED_EXTREME', tuple(evidence), event
    if (not match and same_ohl and original.ohlc_basis == original.basis
            and ohlc_status(original, raw) == 'OHLC_INCONSISTENT' and number(previous) is not None):
        replacement_return = float(value) / previous - 1
        if gap_horizon is None:
            *_, replacement_z, _ = rolling_mad(reference, replacement_return)
            blocked = _beyond(replacement_return, threshold) or _beyond(replacement_z, MAD_Z_THRESHOLD)
            screening_evidence = 'REPLACEMENT_PASSES_RETURN_SCREEN'
        else:
            blocked, _ = _gap_screen(float(value), previous, gap_horizon, threshold)
            screening_evidence = 'REPLACEMENT_PASSES_GAP_SCREEN'
        if not blocked:
            evidence += ['RAW_OUTSIDE_SAME_BASIS_OHLC', screening_evidence]
            return float(value), 'SUFFICIENT_PROVIDER_EVIDENCE', 'CORRECTED_ERROR', tuple(evidence), event
    return np.nan, 'INSUFFICIENT_EVIDENCE', 'UNRESOLVED_ANOMALY', tuple(evidence), event


def _scan(clean, sessions, bars, structural, replies, assets, run_id, timings, raw_prices):
    final = clean.copy()
    audit = {}
    for ticker, dates in sessions.items():
        asset, classification, leverage = assets[ticker]
        threshold = THRESHOLDS[asset]
        index = pd.DatetimeIndex(dates)
        series = clean[ticker].reindex(index).to_numpy()
        accepted = np.full(len(index), np.nan)
        returns = np.full(len(index), np.nan)
        last = None
        previous_status = 'NO_PREVIOUS_EXPECTED_SESSION'
        last_bar = None
        dates_by_position = tuple(index.date)
        for pos, (stamp, value) in enumerate(zip(index, series)):
            key = ticker, dates_by_position[pos]
            previous = accepted[pos-1] if pos else np.nan
            reference = returns[max(0, pos-MAD_WINDOW):pos]
            observed = value / previous - 1 if np.isfinite(value) and np.isfinite(previous) else np.nan
            raw = structural[key]['Raw'] if key in structural else raw_prices.get(key, np.nan)
            screened = raw if key in structural or key in raw_prices else value
            bar = bars.get(key)
            previous_bar = bars.get((ticker, index[pos-1].date())) if pos else None
            changed_context = bar is not None and previous_bar is not None and bar.context != previous_bar.context
            basis_status = ohlc_status(bar, screened)
            started = perf_counter()
            reasons = ['ASSET_THRESHOLD'] if _beyond(observed, threshold) else []
            timings['threshold_seconds'] += perf_counter() - started
            gap_horizon = pos - last if last is not None and not np.isfinite(previous) else None
            gap_reference_status, gap_change, gap_limit = None, None, None
            gap_previous = None
            if gap_horizon is not None:
                gap_started = perf_counter()
                compatible = (bar is None and last_bar is None
                              or bar is not None and last_bar is not None and bar.context == last_bar.context)
                gap_reference_status = 'COMPATIBLE' if compatible else 'REFERENCE_CONTEXT_NOT_CONFIRMED'
                if compatible:
                    gap_previous = accepted[last]
                    if np.isfinite(value):
                        gap_change = float(value) / gap_previous - 1
                        flagged, gap_limit = _gap_screen(float(value), gap_previous, gap_horizon, threshold)
                        if flagged:
                            reasons.append('GAP_ASSET_THRESHOLD')
                timings['gap_screening_seconds'] += perf_counter() - gap_started
            started = perf_counter()
            count, median, mad, z, mad_status = rolling_mad(reference, observed)
            if _beyond(z, MAD_Z_THRESHOLD):
                reasons.append('ROLLING_MAD')
            timings['mad_seconds'] += perf_counter() - started
            if basis_status in ('OHLC_INCONSISTENT', 'ADJUSTMENT_BASIS_MISMATCH'):
                reasons.append('INVALID_OHLC' if basis_status == 'OHLC_INCONSISTENT' else basis_status)
            if changed_context:
                reasons.append('ADJUSTMENT_BASIS_MISMATCH')
            if key in structural:
                reasons.append(structural[key]['Issue'])

            status = 'VALID' if np.isfinite(value) else 'MISSING_PRICE'
            verification_status, evidence, event = 'NOT_REQUIRED', (), None
            resolved = value
            if reasons:
                resolved, status = np.nan, 'UNRESOLVED_ANOMALY'
                verification_status = 'INSUFFICIENT_EVIDENCE'
                if changed_context:
                    verification_status = 'CONTEXT_NOT_CONFIRMED'
                elif key in replies:
                    resolved, verification_status, status, evidence, event = _decision(
                        screened, bar, replies[key],
                        gap_previous if gap_previous is not None else previous,
                        reference, threshold, asset, gap_horizon if gap_previous is not None else None)
                if (key in structural or basis_status in ('OHLC_INCONSISTENT', 'ADJUSTMENT_BASIS_MISMATCH')) and not np.isfinite(resolved):
                    status = 'INVALID_DATA'
            accepted[pos] = resolved
            if np.isfinite(previous) and np.isfinite(resolved):
                returns[pos] = resolved / previous - 1
            final.at[stamp, ticker] = resolved
            action = ('CORRECT' if status == 'CORRECTED_ERROR' else 'BLOCK' if status == 'INVALID_DATA'
                      else 'QUARANTINE' if reasons and not np.isfinite(resolved)
                      else 'RETAIN' if np.isfinite(resolved) else 'BLOCK')
            # Retain diagnostics for observed prices, including cases without enough history.
            if np.isfinite(value) or reasons:
                audit[key] = dict(
                    Run_ID=run_id, Ticker=ticker, Session_Date=stamp.date(), Asset_Type=asset,
                    Asset_Classification_Reason=classification, Leverage=leverage,
                    Price_Source='Yahoo Finance' if ticker == '^VIX' else 'Alpaca',
                    Calendar_ID='VIX_CBOE_DAILY' if ticker == '^VIX' else 'US_EQUITY_ALPACA',
                    Raw_Price=raw, Raw_Type=type(raw).__name__, Screened_Price=screened,
                    Previous_Expected_Session=dates_by_position[pos-1] if pos else None,
                    Previous_Expected_Price_Status=previous_status,
                    Previous_Eligible_Price=previous, Observed_Return=observed, Asset_Threshold=threshold,
                    Rolling_Window=MAD_WINDOW, Reference_Observation_Count=count,
                    Rolling_Median=median, MAD=mad, Modified_Z_Score=z, MAD_Status=mad_status,
                    OHLC_Status=basis_status, Open=bar.open if bar else None,
                    High=bar.high if bar else None, Low=bar.low if bar else None,
                    Volume=bar.volume if bar else None, Feed=bar.feed if bar else None,
                    Timeframe=bar.timeframe if bar else None, Session_Timezone=bar.timezone if bar else None,
                    Detection_Reasons=tuple(dict.fromkeys(reasons)),
                    Detection_Status='SUSPECTED_ANOMALY' if reasons else 'VALID',
                    Verification_Status=verification_status, Verification_Evidence=evidence,
                    Corporate_Action=event, Adjustment_Basis=bar.basis if bar else None,
                    Resolution_Status=status, Resolution_Action=action, Clean_Price=resolved,
                )
                if not np.isfinite(previous):
                    audit[key].update(
                        Gap_Calendar_Status='VERIFIED_SESSIONS',
                        Gap_Reference_Status=(gap_reference_status or 'REFERENCE_UNAVAILABLE'),
                        Last_Eligible_Reference_Date=dates_by_position[last] if gap_previous is not None else None,
                        Last_Eligible_Reference_Price=gap_previous,
                        Missing_Expected_Observation_Count=gap_horizon-1 if gap_horizon is not None else None,
                        Gap_Horizon=gap_horizon, Gap_Change=gap_change,
                        Screening_Method='GAP_LOG_SQRT' if gap_limit is not None else 'NOT_EXECUTED',
                        Screening_Threshold=gap_limit,
                    )
            if np.isfinite(resolved):
                last, last_bar = pos, bar
            previous_status = status
    return final, audit


def resolve_anomalies(raw, clean, sessions, bars, structural_audit, fetcher, *,
                      deadline, clock, sleeper, next_request_at, retry_after, prior_retries=(), metadata=None):
    timings = dict(threshold_seconds=0., mad_seconds=0., verification_seconds=0., caller_wait_seconds=0.,
                   gap_screening_seconds=0.)
    started = perf_counter()
    metadata = metadata or {}
    assets = {}
    for ticker in clean.columns:
        hint = metadata.get(ticker)
        if ticker != '^VIX' and hint and hint.get('type') in ('STOCK', 'ETF') and hint.get('source'):
            assets[ticker] = hint['type'], hint['source'], hint.get('leverage')
        else:
            asset, reason = ASSETS.get(ticker, ('UNKNOWN', 'No trusted instrument subtype'))
            assets[ticker] = asset, reason, LEVERAGE.get(ticker)
    timings['asset_classification_seconds'] = perf_counter() - started
    structural = {(row['Ticker'], pd.Timestamp(row['Date']).date()): row
                  for row in structural_audit.to_dict('records')
                  if row['Issue'] in ('INVALID_FORMAT', 'NON_POSITIVE_PRICE', 'NON_FINITE_PRICE', 'DUPLICATE_CONFLICTING')}
    raw_prices = {}
    for ticker, values in zip(raw.columns, raw.to_numpy(copy=False).T):
        for stamp, value in zip(raw.index, values):
            if isinstance(value, (str, int, float, np.number)) and not pd.isna(value):
                raw_prices.setdefault((ticker, stamp.date()), value)
    attempts = Counter((row['Ticker'], row['Date']) for row in prior_retries if row['Attempt'] > 0)
    prior_evidence = defaultdict(list)
    for row in prior_retries:
        prior_evidence[(row['Ticker'], row['Date'])].append((row['Attempt'], row['Result'], row['Retry_Value']))
    verification_log = []
    replies = {}
    requests = 0
    run_id = uuid4().hex
    candidates_seen = set()
    while True:
        final, rows = _scan(clean, sessions, bars, structural, replies, assets, run_id, timings, raw_prices)
        scanned_replies = len(replies)
        candidates = {key for key, row in rows.items() if row['Detection_Reasons']}
        candidates_seen.update(candidates)
        pending = [key for key in sorted(candidates) if key not in replies and attempts[key] < 2]
        if not pending or fetcher is None or clock() >= deadline:
            break
        # A second wave can expose downstream changes after an earlier price is corrected.
        # Group matching contiguous calendar ranges, keeping Yahoo and Alpaca requests distinct.
        grouped = defaultdict(list)
        for ticker, day in pending:
            grouped[ticker].append(day)
        batches = defaultdict(list)
        for ticker, days in grouped.items():
            positions = {day: i for i, day in enumerate(sessions[ticker])}
            groups = [[days[0]]]
            for day in days[1:]:
                if positions[day] == positions[groups[-1][-1]] + 1:
                    groups[-1].append(day)
                else:
                    groups.append([day])
            for group in groups:
                batches[(ticker == '^VIX', group[0], group[-1])].extend((ticker, day) for day in group)
        for (_, start, end), keys in batches.items():
            if clock() >= deadline:
                break
            delay = max(0., next_request_at - clock())
            if clock() + delay >= deadline:
                break
            waited = perf_counter()
            if delay:
                sleeper(delay)
            timings['caller_wait_seconds'] += perf_counter() - waited
            if clock() >= deadline:
                break
            names = tuple(dict.fromkeys(ticker for ticker, _ in keys))
            call_started = perf_counter()
            fetched = None
            try:
                fetched = fetch_before_deadline(fetcher, (names, start, end + timedelta(days=1)), deadline, clock)
                frame = normalize_close(fetched, names) if fetched is not None and not fetched.empty else pd.DataFrame()
                status = 'RECEIVED'
            except RetryTransportBusy:
                status = 'VERIFICATION_WORKER_BUSY'
            except TimeoutError:
                status = 'VERIFICATION_TIMEOUT'
            except Exception as exc:
                next_request_at = clock() + retry_after(exc)
                status = 'VERIFICATION_REQUEST_FAILED'
            elapsed = perf_counter() - call_started
            timings['verification_seconds'] += elapsed
            timings['caller_wait_seconds'] += elapsed
            if status != 'VERIFICATION_WORKER_BUSY':
                requests += 1
            for key in keys:
                ticker, day = key
                attempt = 0
                if status != 'VERIFICATION_WORKER_BUSY':
                    attempts[key] += 1
                    attempt = attempts[key]
                value, bar, event = np.nan, None, None
                state = status
                if status == 'RECEIVED':
                    values = frame.loc[frame.index == pd.Timestamp(day),
                                       frame.columns == ticker].to_numpy().ravel()
                    count = fetched.attrs.get('source_counts', {}).get((ticker, pd.Timestamp(day)))
                    if count is not None:
                        values = values[:count]
                    state = 'RECEIVED' if len(values) == 1 else 'VERIFICATION_DUPLICATE' if len(values) else 'NO_OBSERVATION'
                    if len(values) == 1:
                        value = values[0]
                        bar = fetched.attrs.get('bar_evidence', {}).get(key)
                        event = fetched.attrs.get('corporate_actions', {}).get(key) if ticker != '^VIX' else None
                verification_log.append(dict(Ticker=ticker, Session_Date=day, Attempt=attempt,
                                             Run_ID=run_id,
                                             Verification_Value=value, Status=state, Duration_Seconds=elapsed,
                                             Verification_Open=bar.open if bar else None,
                                             Verification_High=bar.high if bar else None,
                                             Verification_Low=bar.low if bar else None,
                                             Verification_Basis=bar.basis if bar else None,
                                             Corporate_Action=event,
                                             Corporate_Action_Lookup=(fetched.attrs.get('corporate_action_status', 'NOT_AVAILABLE')
                                                                      if fetched is not None and ticker != '^VIX' else 'NOT_APPLICABLE' if ticker == '^VIX' else 'NOT_AVAILABLE')))
                # A successful response is evidence, even when insufficient. Repeat only transport/missing failures.
                if state not in ('VERIFICATION_REQUEST_FAILED', 'NO_OBSERVATION', 'VERIFICATION_TIMEOUT') or attempts[key] >= 2:
                    replies[key] = value, bar, event, state
            if status == 'VERIFICATION_WORKER_BUSY':
                for key in pending:
                    replies.setdefault(key, (np.nan, None, None, status))
                break
        else:
            continue
        if clock() >= deadline or (pending and max(clock(), next_request_at) >= deadline):
            break
    # Re-evaluate once with all responses received before the deadline.
    if clock() >= deadline:
        for key in candidates_seen:
            replies.setdefault(key, (np.nan, None, None, 'VERIFICATION_TIMEOUT'))
    if len(replies) != scanned_replies:
        final, rows = _scan(clean, sessions, bars, structural, replies, assets, run_id, timings, raw_prices)
    verified = {ticker: set(days) for ticker, days in sessions.items()}
    for (ticker, day), raw_value in (raw_prices | {key: row['Raw'] for key, row in structural.items()}).items():
        if ticker not in assets or day in verified.get(ticker, ()):
            continue
        key = ticker, day
        bar = bars.get(key)
        status = ohlc_status(bar, raw_value)
        reasons = []
        if status in ('OHLC_INCONSISTENT', 'ADJUSTMENT_BASIS_MISMATCH'):
            reasons.append('INVALID_OHLC' if status == 'OHLC_INCONSISTENT' else status)
        if key in structural:
            reasons.append(structural[key]['Issue'])
        if reasons:
            final.at[pd.Timestamp(day), ticker] = np.nan
            candidates_seen.add(key)
        asset, classification, leverage = assets[ticker]
        rows[key] = dict(
            Run_ID=run_id, Ticker=ticker, Session_Date=day, Asset_Type=asset,
            Asset_Classification_Reason=classification, Leverage=leverage,
            Price_Source='Yahoo Finance' if ticker == '^VIX' else 'Alpaca',
            Calendar_ID='VIX_CBOE_DAILY' if ticker == '^VIX' else 'US_EQUITY_ALPACA',
            Raw_Price=raw_value, Raw_Type=type(raw_value).__name__, Asset_Threshold=THRESHOLDS[asset],
            Rolling_Window=MAD_WINDOW, Reference_Observation_Count=0,
            MAD_Status='MAD_UNAVAILABLE', Gap_Calendar_Status='GAP_LENGTH_UNKNOWN',
            Gap_Reference_Status='REFERENCE_UNAVAILABLE', Screening_Method='NOT_EXECUTED', OHLC_Status=status, Detection_Reasons=tuple(reasons),
            Detection_Status='SUSPECTED_ANOMALY' if reasons else 'CALENDAR_NOT_VERIFIED',
            Verification_Status='CALENDAR_NOT_VERIFIED', Verification_Evidence=(),
            Corporate_Action=None, Adjustment_Basis=bar.basis if bar else None,
            Resolution_Status='INVALID_DATA' if reasons else 'CALENDAR_NOT_VERIFIED',
            Resolution_Action='BLOCK', Clean_Price=final.at[pd.Timestamp(day), ticker],
        )
    for row in rows.values():
        key = row['Ticker'], row['Session_Date']
        value, bar, _, state = replies.get(key, (None, None, None, 'NOT_AVAILABLE'))
        row.update(Verification_Attempts=attempts[key], Verification_Value=value,
                   Verification_Source=bar.source if bar else None, Prior_Retry_Evidence=prior_evidence.get(key, ()))
        if row['Detection_Reasons'] and key not in replies and row['Verification_Status'] == 'INSUFFICIENT_EVIDENCE':
            row['Verification_Status'] = ('ATTEMPTS_EXHAUSTED' if attempts[key] >= 2
                                          else 'VERIFICATION_NOT_CONFIGURED' if fetcher is None else 'VERIFICATION_BUDGET_EXHAUSTED')
    return final, pd.DataFrame(rows.values()), pd.DataFrame(verification_log), {
        **timings, 'anomaly_candidates': len(candidates_seen), 'verification_requests': requests,
        'verified_extremes': sum(row['Resolution_Status'] == 'VERIFIED_EXTREME' for row in rows.values()),
        'corporate_actions': sum(row['Resolution_Status'] == 'CORPORATE_ACTION' for row in rows.values()),
        'corrected_errors': sum(row['Resolution_Status'] == 'CORRECTED_ERROR' for row in rows.values()),
        'unresolved_anomalies': sum(row['Resolution_Status'] == 'UNRESOLVED_ANOMALY' for row in rows.values()),
        'quarantined_observations': sum(row['Resolution_Action'] == 'QUARANTINE' for row in rows.values()),
    }
