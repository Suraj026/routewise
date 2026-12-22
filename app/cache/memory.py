from collections import OrderedDict
from collections.abc import Callable
from time import time

from app.schemas import Generation


class MemoryCache:
    """A bounded, process-local cache with fixed expiry and least-recently-used eviction."""

    def __init__(self, *, clock: Callable[[], float] = time, max_entries: int = 1024):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._clock = clock
        self._max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, Generation]] = OrderedDict()

    def get(self, key: str) -> Generation | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, answer = entry
        if self._clock() >= expires_at:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return answer.model_copy(deep=True)

    def put(self, key: str, value: Generation, expires_at: float) -> None:
        if value.finish_reason != "stop" or expires_at <= self._clock():
            return
        self._entries[key] = (expires_at, value.model_copy(deep=True))
        self._entries.move_to_end(key)
        if len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)
