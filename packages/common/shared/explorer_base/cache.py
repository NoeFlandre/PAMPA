"""A cache for answers that many visitors ask for at once and that take time and memory to work out."""

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable


class Kept[T]:
    """``work``, with its last ``size`` answers kept.

    Unlike ``functools.lru_cache``, it works out one answer at a time. When fifty visitors ask for the same
    new map, it is made once and not fifty times, and two big answers never fill the memory together. An
    answer that is kept comes back at once, even while another is being worked out.
    """

    def __init__(self, work: Callable[..., T], size: int) -> None:
        self._work, self._size = work, size
        self._answers: OrderedDict[tuple[Hashable, ...], T] = OrderedDict()
        self._answers_lock, self._work_lock = threading.Lock(), threading.Lock()

    def _find(self, key: tuple[Hashable, ...]) -> list[T]:
        """The kept answer to ``key``, in a list, or an empty list."""
        with self._answers_lock:
            if key not in self._answers:
                return []
            self._answers.move_to_end(key)
            return [self._answers[key]]

    def __call__(self, *key: Hashable) -> T:
        """The answer to ``key``."""
        if found := self._find(key):
            return found[0]
        with self._work_lock:
            if found := self._find(key):  # another visitor asked for it first
                return found[0]
            answer = self._work(*key)
            with self._answers_lock:
                self._answers[key] = answer
                if len(self._answers) > self._size:
                    self._answers.popitem(last=False)
            return answer
