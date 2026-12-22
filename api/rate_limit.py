"""Small in-memory request limit, so one client cannot overload the free-tier server.

State lives in the process, which suits the single-worker deployment. With several workers or
servers, each one counts separately; use a shared store or a gateway limit there instead.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from math import ceil


class RateLimiter:
    """Allows ``limit`` requests per client in any ``window`` seconds."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = limit
        self.window = window
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._last_cleanup = clock()

    def retry_after(self, client: str) -> int:
        """Records a request. Returns 0 if allowed, otherwise the seconds to wait."""
        now = self._clock()
        if now - self._last_cleanup > self.window:
            self._hits = {c: h for c, h in self._hits.items() if h and now - h[-1] < self.window}
            self._last_cleanup = now

        hits = self._hits.setdefault(client, deque())
        while hits and now - hits[0] >= self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return max(1, ceil(self.window - (now - hits[0])))
        hits.append(now)
        return 0
