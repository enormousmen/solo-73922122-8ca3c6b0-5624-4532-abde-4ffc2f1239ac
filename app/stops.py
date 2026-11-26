"""Stop markers and the pending-tail matching state machine.

The API accepts up to :data:`MAX_STOP_SEQUENCES` markers; every marker is
:data:`MIN_STOP_TOKENS`..:data:`MAX_STOP_TOKENS` in-vocabulary token ids.

Matching happens **only on the continuation** (never on the submitted prefix).
While tokens are sampled one per round, the longest suffix of the continuation
that is a *prefix* of some marker is kept back as the *pending tail*
(``Job.pending_tokens``) instead of being published as confirmed body.  When a
new token makes it clear the tail cannot become a marker, the tail is flushed
together with that round.  A suffix that fully equals one or more markers is a
hit; the longest matching marker wins and the marker tokens stay out of the
published body.

This module is deliberately free of threading / framework code so the exact
same classification runs in solo, batched, OOM-retry and resumed executions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

MAX_STOP_SEQUENCES = 4
MIN_STOP_TOKENS = 1
MAX_STOP_TOKENS = 8

# Canonical termination reasons exposed on job snapshots.
REASON_STOP = "stop"
REASON_LENGTH = "length"
REASON_ERROR = "error"


class StopSequenceError(ValueError):
    """Raised when a caller-supplied stop specification is invalid."""


def _is_int(value: Any) -> bool:
    # ``bool`` is a subclass of ``int`` but JSON true/false is not a token id.
    return isinstance(value, int) and not isinstance(value, bool)


def _is_int_sequence(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(_is_int(item) for item in value)
    )


def normalize_stops(raw: Any, vocab_size: int) -> tuple[tuple[int, ...], ...]:
    """Validate and normalize a stop payload into a tuple of token tuples.

    Accepted shapes:

    * ``None`` / ``[]``                 -> no markers
    * ``[1, 2, 3]``                     -> one marker (bare token sequence)
    * ``[[1, 2], [3]]``                 -> one or more markers

    Raises :class:`StopSequenceError` for any violation of the contract
    (more than 4 markers, marker length outside 1..8, non-integer / out of
    vocabulary token).
    """
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)):
        raise StopSequenceError(
            "stop must be a list of token-id sequences "
            "(e.g. [[14, 27]]), not a string"
        )
    if not isinstance(raw, (list, tuple)):
        raise StopSequenceError(
            "stop must be a list of token-id sequences, "
            f"got {type(raw).__name__}"
        )
    if len(raw) == 0:
        return ()

    if _is_int_sequence(raw):
        candidates: list[Any] = [tuple(int(t) for t in raw)]
    else:
        candidates = []
        for index, item in enumerate(raw):
            if _is_int_sequence(item):
                candidates.append(tuple(int(t) for t in item))
            elif isinstance(item, (list, tuple)) and len(item) == 0:
                raise StopSequenceError(
                    f"stop marker at index {index} is empty; "
                    f"a marker needs {MIN_STOP_TOKENS}..{MAX_STOP_TOKENS} tokens"
                )
            else:
                raise StopSequenceError(
                    f"stop marker at index {index} must be a non-empty list of "
                    "integer token ids"
                )

    if len(candidates) > MAX_STOP_SEQUENCES:
        raise StopSequenceError(
            f"at most {MAX_STOP_SEQUENCES} stop sequences are allowed, "
            f"got {len(candidates)}"
        )

    normalized: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for index, marker in enumerate(candidates):
        if not (MIN_STOP_TOKENS <= len(marker) <= MAX_STOP_TOKENS):
            raise StopSequenceError(
                f"stop marker at index {index} has length {len(marker)}; "
                f"expected {MIN_STOP_TOKENS}..{MAX_STOP_TOKENS} tokens"
            )
        for token in marker:
            if not _is_int(token):
                raise StopSequenceError(
                    f"stop marker at index {index} contains a non-integer "
                    f"token: {token!r}"
                )
            if not (0 <= int(token) < vocab_size):
                raise StopSequenceError(
                    f"stop marker at index {index} contains token {token}; "
                    f"stop tokens must be in-vocabulary ids in [0, "
                    f"{vocab_size - 1}]"
                )
        if marker not in seen:
            seen.add(marker)
            normalized.append(marker)

    return tuple(normalized)


@dataclass(frozen=True)
class Classification:
    """Result of classifying a whole sampled continuation against markers."""

    # ``sampled[:body_len]`` is confirmed body text.
    body_len: int
    # Suffix that may still grow into a marker (already included in sampled).
    pending: tuple[int, ...]
    # Longest fully matched marker, if this step completes one.
    matched: Optional[tuple[int, ...]] = None
    matched_index: Optional[int] = None

    @property
    def hit(self) -> bool:
        return self.matched is not None


def classify_continuation(
    tokens: Sequence[int], stops: Sequence[tuple[int, ...]]
) -> Classification:
    """Classify ``tokens`` (the whole sampled continuation incl. pending tail).

    Precedence:

    1. If one or more markers are a suffix of ``tokens``, the longest such
       marker wins: ``body_len`` cuts before it and ``matched`` is that marker.
    2. Otherwise find the longest suffix that is a *proper prefix* of some
       marker; that suffix is the new pending tail.
    3. Otherwise every token is confirmed body.
    """
    n = len(tokens)
    if n == 0 or not stops:
        return Classification(body_len=n, pending=())

    # 1) Complete suffix matches; longest marker wins.  Two markers of equal
    #    length that both match the same suffix are necessarily identical, and
    #    normalize_stops de-duplicates them.
    best_len = 0
    best_marker: Optional[tuple[int, ...]] = None
    best_index: Optional[int] = None
    for index, marker in enumerate(stops):
        k = len(marker)
        if k <= n and tuple(tokens[n - k : n]) == marker and k > best_len:
            best_len = k
            best_marker = marker
            best_index = index
    if best_marker is not None:
        return Classification(
            body_len=n - best_len,
            pending=(),
            matched=best_marker,
            matched_index=best_index,
        )

    # 2) Longest suffix that is a proper prefix of at least one marker.
    pending_len = 0
    for marker in stops:
        upper = min(len(marker) - 1, n)
        for k in range(upper, pending_len, -1):
            if tuple(tokens[n - k : n]) == marker[:k]:
                pending_len = k
                break

    if pending_len:
        return Classification(
            body_len=n - pending_len,
            pending=tuple(tokens[n - pending_len : n]),
        )
    return Classification(body_len=n, pending=())
