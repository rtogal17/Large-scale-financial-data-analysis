"""Dates of published Cboe VIX closes, used exclusively as calendar evidence."""
import csv
from datetime import date, datetime
from io import StringIO
from math import isfinite
from pathlib import Path
from urllib.request import urlopen

CBOE_VIX_HISTORY = 'https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'
CBOE_VIX_SOURCE = 'CBOE_VIX_HISTORICAL_CLOSE_DATES'
VIX_SEED = Path(__file__).resolve().parent / 'data' / 'vix_cboe_sessions.csv'
_MAX_BYTES = 2_000_000


def parse_cboe_close_dates(text: str) -> tuple[date, ...]:
    """Check the snapshot structure and discard the price columns."""
    reader = csv.DictReader(StringIO(text))
    if not {'DATE', 'CLOSE'}.issubset(reader.fieldnames or ()):
        raise ValueError('Unexpected Cboe VIX reference header')
    days = []
    for row in reader:
        day = datetime.strptime(row['DATE'], '%m/%d/%Y').date()
        close = float(row['CLOSE'])
        if not isfinite(close) or close <= 0 or day.weekday() >= 5 or (days and day <= days[-1]):
            raise ValueError('Invalid Cboe VIX close reference row')
        days.append(day)
    if not days:
        raise ValueError('Empty Cboe VIX reference')
    return tuple(days)


def fetch_cboe_close_dates() -> tuple[date, ...]:
    with urlopen(CBOE_VIX_HISTORY, timeout=10) as response:
        body = response.read(_MAX_BYTES + 1)
    if len(body) > _MAX_BYTES:
        raise ValueError('Cboe VIX reference exceeds size limit')
    return parse_cboe_close_dates(body.decode('utf-8-sig'))


def read_seed_dates(path: Path = VIX_SEED) -> tuple[date, ...]:
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['session_date']:
            raise ValueError('Unexpected VIX calendar seed header')
        days = tuple(date.fromisoformat(row['session_date']) for row in reader)
    if not days or any(day.weekday() >= 5 for day in days) or tuple(sorted(set(days))) != days:
        raise ValueError('Invalid VIX calendar seed')
    return days
