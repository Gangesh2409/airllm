"""Text-level stop-sequence detection for streamed output.

A stop string can straddle two decoded chunks ("</" + "s>"), and the stop string itself must
never reach the client. So we emit text eagerly but hold back the longest suffix that could
still turn out to be the beginning of a stop sequence.
"""

from __future__ import annotations

from typing import Iterable, List, Optional


class StopSequenceFilter:
    def __init__(self, stops: Iterable[str]) -> None:
        self.stops: List[str] = [s for s in stops if s]
        self._max_len = max((len(s) for s in self.stops), default=0)
        self._buffer = ""
        self.hit: Optional[str] = None

    @property
    def triggered(self) -> bool:
        return self.hit is not None

    def push(self, text: str) -> str:
        """Feed newly decoded text, return the portion safe to send to the client."""
        if not text or self.triggered:
            return ""
        if not self.stops:
            return text

        self._buffer += text

        earliest: Optional[int] = None
        matched: Optional[str] = None
        for stop in self.stops:
            idx = self._buffer.find(stop)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest, matched = idx, stop

        if earliest is not None:
            emit = self._buffer[:earliest]
            self._buffer = ""
            self.hit = matched
            return emit

        hold = self._held_suffix_len()
        if hold == 0:
            emit, self._buffer = self._buffer, ""
        else:
            split = len(self._buffer) - hold
            emit, self._buffer = self._buffer[:split], self._buffer[split:]
        return emit

    def flush(self) -> str:
        """Release whatever is still held back. Call only when generation ended without a hit."""
        if self.triggered:
            self._buffer = ""
            return ""
        emit, self._buffer = self._buffer, ""
        return emit

    def _held_suffix_len(self) -> int:
        # A suffix as long as a whole stop string would already have matched above, so the
        # longest ambiguous suffix is max_len - 1.
        upper = min(len(self._buffer), self._max_len - 1)
        for n in range(upper, 0, -1):
            suffix = self._buffer[-n:]
            if any(stop.startswith(suffix) for stop in self.stops):
                return n
        return 0
