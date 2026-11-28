"""Summarize stored eligibility and calendar coverage without requesting a calendar."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

MARKET_ZONE = ZoneInfo('America/New_York')


def session_freshness(batch, *, start=None, end=None, rolling=False, now=None):
    """Count only completed expected sessions documented in the batch."""
    audit, eligibility = batch.calendar_audit, batch.formula_eligibility
    begin = pd.Timestamp(start).date() if start is not None else None
    final = pd.Timestamp(end).date() if end is not None else None
    today = (now or datetime.now(timezone.utc)).astimezone(MARKET_ZONE).date()
    mode = 'FIXED' if final is not None else 'ROLLING' if rolling else 'RANGE_MODE_UNKNOWN'
    rows = []
    for ticker in batch.clean:
        latest, covered, missing = None, None, None
        known = False
        if {'Date', 'Ticker', 'Session_Status', 'Expected_Observation'} <= set(audit):
            calendar = audit.loc[audit.Ticker.eq(ticker)]
            days = pd.to_datetime(calendar.Date, errors='coerce').dt.date
            inside = days.notna()
            if begin is not None:
                inside &= days.ge(begin)
            inside &= days.le(final if final is not None else today)
            calendar, days = calendar.loc[inside], days.loc[inside]
            unknown_status = calendar.Session_Status.isin(
                ['CALENDAR_UNKNOWN', 'UNKNOWN_MISSING', 'SESSION_INCOMPLETE', 'CALENDAR_MISMATCH'])
            known = (bool(len(days)) and not unknown_status.any() and mode != 'RANGE_MODE_UNKNOWN'
                     and (begin is None or days.min() <= begin)
                     and days.max() >= (final if final is not None else today))
            expected = set(days[calendar.Expected_Observation.eq(True) & ~unknown_status])
            if {'Date', 'Ticker', 'Price_Eligible'} <= set(eligibility):
                good = eligibility.loc[eligibility.Ticker.eq(ticker) &
                                       eligibility.Price_Eligible.eq(True), 'Date']
                eligible = set(pd.to_datetime(good, errors='coerce').dropna().dt.date) & expected
                latest = str(max(eligible)) if eligible else None
                if known:
                    covered, missing = len(expected), len(expected - eligible)
            else:
                known = False
        rows.append({'Ticker': ticker, 'Range': mode, 'Session freshness':
                     ('MISSING_EXPECTED' if missing else 'COVERED') if known else 'UNKNOWN',
                     'Latest eligible observation': latest,
                     'Verified completed sessions': covered if known else 'UNKNOWN',
                     'Missing expected sessions': missing if known else 'UNKNOWN'})
    return rows
