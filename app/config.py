"""Runtime configuration (environment variables, no extra dependencies)."""
from __future__ import annotations

import os


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


# Tokenizer / model contract. Token ids are 0 .. VOCAB_SIZE-1.
VOCAB_SIZE = _int("VOCAB_SIZE", 32)
MAX_PREFIX_LEN = _int("MAX_PREFIX_LEN", 256)
MAX_CONTINUATION_LEN = _int("MAX_CONTINUATION_LEN", 512)

# Batching scheduler.
MAX_BATCH_SIZE = max(1, _int("MAX_BATCH_SIZE", 4))
# How often the background loop wakes to form / run a round.
TICK_SECONDS = _float("BATCH_TICK_SECONDS", 0.25)
# After the first queued request is seen, wait this long so concurrent
# submissions can coalesce into one batch.
LINGER_SECONDS = _float("BATCH_LINGER_SECONDS", 0.15)

# Per-token sampling temperature of the fixed model.
TEMPERATURE = _float("SAMPLING_TEMPERATURE", 1.0)

# How many structured events are retained for GET /v1/events.
EVENT_BUFFER_SIZE = _int("EVENT_BUFFER_SIZE", 500)
