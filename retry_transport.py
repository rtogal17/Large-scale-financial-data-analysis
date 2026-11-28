"""Process-wide admission control and per-HTTP deadlines for selective retry."""
from concurrent.futures import Future
from contextvars import ContextVar
from threading import BoundedSemaphore, Thread

from cache_configuration import SELECTIVE_WORKERS

_RETRY_SLOT = BoundedSemaphore(SELECTIVE_WORKERS)
_ACTIVE_DEADLINE = ContextVar('market_retry_deadline', default=None)
_MAX_HTTP_SECONDS = 5.0


class RetryTransportBusy(RuntimeError):
    """The previous selective retry still owns the transport slot."""


def fetch_before_deadline(fetcher, args, deadline, monotonic):
    """Await the fetch within budget and keep ownership until the transport exits."""
    if monotonic() >= deadline:
        raise TimeoutError('Retry deadline expired')
    if not _RETRY_SLOT.acquire(blocking=False):
        raise RetryTransportBusy('Selective retry transport still active')
    future = Future()

    def call():
        token = _ACTIVE_DEADLINE.set((deadline, monotonic))
        try:
            if monotonic() >= deadline:
                raise TimeoutError('Retry deadline expired')
            response = fetcher(*args)
        except BaseException as exc:
            error = exc
        else:
            error = None
        finally:
            _ACTIVE_DEADLINE.reset(token)
            _RETRY_SLOT.release()
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(response)

    try:
        Thread(target=call, daemon=True, name='market-data-retry').start()
    except BaseException:
        _RETRY_SLOT.release()
        raise
    response = future.result(timeout=max(0.0, deadline - monotonic()))
    if monotonic() >= deadline:
        raise TimeoutError('Retry response arrived after the deadline')
    return response


def send_retry_request(send, *args, **kwargs):
    """Guard each Requests send, including later SDK pages and redirects."""
    active = _ACTIVE_DEADLINE.get()
    timeout = _MAX_HTTP_SECONDS
    if active is not None:
        deadline, monotonic = active
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError('Retry deadline expired before HTTP send')
        timeout = min(timeout, remaining)
    kwargs['timeout'] = timeout
    return send(*args, **kwargs)
