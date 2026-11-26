"""Built-in fixed small autoregressive language model (NumPy only).

Determinism contract
--------------------
For a request ``(prefix, seed, length)``, the token sampled at continuation
position ``step`` (0-based) uses a PRNG seeded solely by ``(seed, step)`` via a
stable hash.  The forward pass is a plain per-request function of
``prefix + published_tokens``; there is no batch-level state and no RNG shared
between requests.  Therefore running a request alone, inside a full batch, or
retrying after a split/OOM recovery executes the same numerical operations and
draws the same random number for every step, yielding token-for-token identical
continuations.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from . import config

MODEL_VERSION = "fixed-small-numpy-v1"
# Fixed master seed -> identical weights on every machine / restart.
WEIGHTS_SEED = 0x5EED_1234


def step_seed(master_seed: int, step: int) -> int:
    """Stable uint64 seed for continuation position ``step`` of a request."""
    h = hashlib.blake2b(digest_size=8)
    h.update(b"continuation-step/v1")
    h.update(int(master_seed).to_bytes(16, "little", signed=True))
    h.update(int(step).to_bytes(8, "little", signed=False))
    return int.from_bytes(h.digest(), "little", signed=False)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


@dataclass(frozen=True)
class ModelInfo:
    version: str
    vocab_size: int
    context_len: int
    embed_dim: int
    hidden_dim: int
    param_count: int
    weights_sha256: str


class FixedSmallLM:
    """A tiny fixed-weight context-window MLP autoregressive model."""

    def __init__(
        self,
        vocab_size: int = config.VOCAB_SIZE,
        context_len: int = 8,
        embed_dim: int = 16,
        hidden_dim: int = 64,
    ) -> None:
        self.vocab_size = vocab_size
        self.context_len = context_len
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        # One extra embedding row used as left-padding id.
        self.pad_id = vocab_size

        rng = np.random.default_rng(WEIGHTS_SEED)
        v, d, w, h = vocab_size, embed_dim, context_len, hidden_dim
        self.emb = rng.normal(0.0, 0.25, size=(v + 1, d)).astype(np.float64)
        self.w1 = rng.normal(0.0, 1.0 / np.sqrt(w * d), size=(w * d, h)).astype(np.float64)
        self.b1 = np.zeros(h, dtype=np.float64)
        self.w2 = rng.normal(0.0, 1.0 / np.sqrt(h), size=(h, v)).astype(np.float64)
        self.b2 = np.zeros(v, dtype=np.float64)

        digest = hashlib.sha256()
        for arr in (self.emb, self.w1, self.b1, self.w2, self.b2):
            digest.update(arr.tobytes())
        self._fingerprint = digest.hexdigest()
        self.param_count = sum(a.size for a in (self.emb, self.w1, self.b1, self.w2, self.b2))

    # ------------------------------------------------------------------
    def info(self) -> ModelInfo:
        return ModelInfo(
            version=MODEL_VERSION,
            vocab_size=self.vocab_size,
            context_len=self.context_len,
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
            param_count=self.param_count,
            weights_sha256=self._fingerprint,
        )

    # ------------------------------------------------------------------
    def _row(self, token_id: int) -> int:
        """Embedding row for an arbitrary submitted token id.

        Ids inside the fixed vocab map directly; ids outside it map
        deterministically into the table so callers are not forced to know
        the tiny internal vocabulary.  Submitted prefix ids are still echoed
        back verbatim by the API.
        """
        tid = int(token_id)
        if 0 <= tid < self.vocab_size:
            return tid
        return tid % self.vocab_size

    def _context(self, token_history: list[int]) -> np.ndarray:
        """Last ``context_len`` tokens, left-padded with the pad id."""
        tail = list(token_history[-self.context_len :])
        rows = [self._row(t) for t in tail]
        pad = [self.pad_id] * (self.context_len - len(rows))
        ids = np.asarray(pad + rows, dtype=np.int64)
        return ids

    def logits(self, token_history: list[int]) -> np.ndarray:
        ids = self._context(token_history)
        # Exactly the same shaped arrays / ops for solo and batched callers.
        x = self.emb[ids].reshape(1, -1)
        hidden = np.maximum(0.0, x @ self.w1 + self.b1)
        out = hidden @ self.w2 + self.b2
        return out.reshape(-1)

    def next_token(
        self,
        token_history: list[int],
        master_seed: int,
        step: int,
        temperature: float = config.TEMPERATURE,
    ) -> int:
        """Compute logits from history and draw the step-deterministic token."""
        logits = self.logits(token_history)
        if temperature and temperature > 0:
            probs = _softmax(logits / temperature)
        else:  # pragma: no cover - temperature is fixed by config today
            probs = np.zeros_like(logits)
            probs[int(np.argmax(logits))] = 1.0

        rng = np.random.default_rng(step_seed(master_seed, step))
        u = float(rng.random())
        cdf = np.cumsum(probs)
        idx = int(np.searchsorted(cdf, u, side="right"))
        # Floating point guard for u astronomically close to 1.
        if idx >= self.vocab_size:
            idx = self.vocab_size - 1
        return idx
