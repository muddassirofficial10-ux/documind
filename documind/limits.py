"""Simple rate limiting, so one visitor can't use up the free AI quota."""
import time
from collections import defaultdict, deque
from threading import Lock


class RateLimiter:
    """Allow at most `limit` actions per `window` seconds for each key (for example an IP address)."""

    def __init__(self, limit: int, window: float):
        self.limit = limit
        self.window = window
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            recent = self.hits[key]
            while recent and now - recent[0] > self.window:  # forget actions older than the window
                recent.popleft()
            if len(recent) >= self.limit:
                return False
            recent.append(now)
            return True
