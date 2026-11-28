import time
from collections import OrderedDict, deque
from threading import RLock
from typing import Any, Optional


class TTLCache:
    """Thread-safe O(1) bounded LRU cache with TTL expiration and prefix invalidation."""

    def __init__(self, maxsize: int = 512, ttl_seconds: float = 600.0):
        self.maxsize = maxsize
        self.ttl = ttl_seconds
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = RLock()

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, value = item
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (now + self.ttl, value)
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def invalidate_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                self._store.pop(k, None)
            return len(keys)

    def invalidate_file(self, user_id: str, file_id: str) -> int:
        token = f"{user_id}:"
        with self._lock:
            keys = [k for k in self._store if k.startswith(token) and file_id in k]
            for k in keys:
                self._store.pop(k, None)
            return len(keys)

    def size(self) -> int:
        with self._lock:
            return len(self._store)


class SlidingWindowRateLimiter:
    """Rule #11: Defense-in-depth per-user sliding-window rate limiter inside ML service."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = RLock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            dq = self._hits.get(key)
            if dq is None:
                dq = deque()
                self._hits[key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(now)
            self._hits.move_to_end(key)
            while len(self._hits) > 2048:
                oldest_key, oldest_dq = next(iter(self._hits.items()))
                if not oldest_dq or oldest_dq[-1] <= cutoff:
                    self._hits.pop(oldest_key, None)
                else:
                    break
            return True


class RuntimeTelemetry:
    """Thread-safe operational counters and latency percentiles for /metrics."""

    def __init__(self, max_samples: int = 500):
        self._lock = RLock()
        self.total_ingests = 0
        self.total_queries = 0
        self.cache_hits = 0
        self.no_match_count = 0
        self.cards_requests = 0
        self.quiz_requests = 0
        self.summary_requests = 0
        self.feedback_helpful = 0
        self.feedback_unhelpful = 0
        self._latencies_ms: deque[float] = deque(maxlen=max_samples)

    def record_ingest(self) -> None:
        with self._lock:
            self.total_ingests += 1

    def record_query(self, latency_ms: float, cache_hit: bool = False, no_match: bool = False) -> None:
        with self._lock:
            self.total_queries += 1
            if cache_hit:
                self.cache_hits += 1
            if no_match:
                self.no_match_count += 1
            self._latencies_ms.append(round(latency_ms, 2))

    def record_feature(self, kind: str) -> None:
        with self._lock:
            if kind == "cards":
                self.cards_requests += 1
            elif kind == "quiz":
                self.quiz_requests += 1
            elif kind == "summary":
                self.summary_requests += 1

    def record_feedback(self, helpful: bool) -> None:
        with self._lock:
            if helpful:
                self.feedback_helpful += 1
            else:
                self.feedback_unhelpful += 1

    def snapshot(self, cache_entries: int = 0, vector_count: int = 0) -> dict[str, Any]:
        with self._lock:
            samples = sorted(self._latencies_ms)
            avg_ms = round(sum(samples) / len(samples), 2) if samples else 0.0
            p95_idx = min(len(samples) - 1, int(len(samples) * 0.95)) if samples else 0
            p95_ms = samples[p95_idx] if samples else 0.0
            fb_total = self.feedback_helpful + self.feedback_unhelpful
            return {
                "totalIngests": self.total_ingests,
                "totalQueries": self.total_queries,
                "cacheHits": self.cache_hits,
                "cacheHitRate": round(self.cache_hits / self.total_queries, 3) if self.total_queries else 0.0,
                "noMatchCount": self.no_match_count,
                "cardsRequests": self.cards_requests,
                "quizRequests": self.quiz_requests,
                "summaryRequests": self.summary_requests,
                "feedbackTotal": fb_total,
                "helpfulRate": round(self.feedback_helpful / fb_total, 3) if fb_total else None,
                "avgQueryLatencyMs": avg_ms,
                "p95QueryLatencyMs": p95_ms,
                "activeCacheEntries": cache_entries,
                "storedVectors": vector_count,
            }
