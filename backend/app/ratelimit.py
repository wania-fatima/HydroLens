"""Failed-attempt limiter, used to stop password guessing on /auth/login.

After `max_failures` failures for the same key within `window_s` seconds, the key is locked for
`lockout_s` seconds. Login uses two keys: the account (email/username) and the client IP.

State is kept in memory, which fits this deployment (one backend process, LI-8). With several
backend processes it would move to the database or Redis.
"""
import threading
import time
from collections import defaultdict, deque


class FailureLimiter:
    def __init__(self, max_failures: int, window_s: float, lockout_s: float, clock=time.monotonic):
        self.max_failures, self.window_s, self.lockout_s, self.clock = max_failures, window_s, lockout_s, clock
        self._failures: dict[str, deque] = defaultdict(deque)
        self._locked_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def retry_after(self, key: str) -> int:
        """Seconds until `key` may try again; 0 if allowed now."""
        with self._lock:
            until = self._locked_until.get(key, 0.0)
            remaining = until - self.clock()
            if remaining <= 0:
                self._locked_until.pop(key, None)
                return 0
            return int(remaining) + 1

    def fail(self, key: str) -> None:
        with self._lock:
            now = self.clock()
            q = self._failures[key]
            q.append(now)
            while q and q[0] <= now - self.window_s:
                q.popleft()
            if len(q) >= self.max_failures:
                self._locked_until[key] = now + self.lockout_s
                q.clear()

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._failures.clear()
            self._locked_until.clear()
