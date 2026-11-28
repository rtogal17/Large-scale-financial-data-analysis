"""Admission and single-generation authorization for initial data loading."""
from concurrent.futures import Future, wait
from threading import BoundedSemaphore, Event, Lock
import time

from cache_configuration import INITIAL_WORKERS


SLOTS = BoundedSemaphore(INITIAL_WORKERS)


class InitialExpired(TimeoutError):
    pass


class Generation:
    def __init__(self):
        self.outcome = Future()
        self.candidate = Future()
        self.ready = Event()
        self.lock = Lock()
        self.deadline = None
        self.clock = time.monotonic

    def admit(self, seconds, clock):
        self.clock = clock
        self.deadline = clock() + seconds
        self.ready.set()

    def resolve(self, value=None, error=None):
        with self.lock:
            if self.candidate.done():
                return False
            if self.clock() >= self.deadline:
                error = InitialExpired('Initial data generation expired')
            if error is not None:
                self.candidate.set_exception(error)
                return False
            else:
                self.candidate.set_result(value)
                return True

    def await_candidate(self):
        while not self.candidate.done():
            remaining = self.deadline - self.clock()
            if remaining > 0:
                wait((self.candidate,), timeout=remaining)
                continue
            # Recheck the clock after each wake, then expire under the handoff lock.
            self.resolve(error=InitialExpired('Initial data generation expired'))
        return self.candidate.result()
