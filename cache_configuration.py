"""Production cache values. Only initial deadline and resident entries are user-configurable."""
import math
import os
from threading import TIMEOUT_MAX

INITIAL_WORKERS = 2
SELECTIVE_WORKERS = 1
SELECTIVE_DEADLINE = 15.
FAST_TTL = 900
SLOW_TTL = 1800
ADAPTIVE_THRESHOLD = 60.
MAX_STALE_AGE = None


def _positive(value, name, convert):
    try:
        if isinstance(value, bool):
            raise ValueError
        if convert is int and not isinstance(value, (str, int)):
            raise ValueError
        parsed = convert(value)
        if not math.isfinite(parsed) or parsed <= 0 or (convert is float and parsed > TIMEOUT_MAX):
            raise ValueError
        return parsed
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{name} must be a positive finite {convert.__name__}') from None


def resolve_cache_controls(initial_deadline=None, max_entries=None):
    return (
        _positive(os.getenv('PORTFOLIO_INITIAL_DEADLINE_SECONDS', '120')
                  if initial_deadline is None else initial_deadline,
                  'PORTFOLIO_INITIAL_DEADLINE_SECONDS', float),
        _positive(os.getenv('PORTFOLIO_MAX_RESIDENT_ENTRIES', '16')
                  if max_entries is None else max_entries,
                  'PORTFOLIO_MAX_RESIDENT_ENTRIES', int),
    )


def adaptive_ttl(seconds):
    return FAST_TTL if seconds < ADAPTIVE_THRESHOLD else SLOW_TTL
