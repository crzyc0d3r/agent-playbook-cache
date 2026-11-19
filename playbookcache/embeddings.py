"""A tiny, deterministic text embedder so the comparison runs offline.

Real deployments use a sentence-embedding model. For a demonstration of
*control flow* (when a cache hits, what it returns) a hashed bag-of-words
with light normalisation is enough: paraphrases such as "What's the status
of my refund?" and "Has my refund gone through yet?" share stems and land
close together, while "cancel my order" does not.

Swap :func:`embed` for a real model by implementing ``Embedder``.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

_STOP = {"the", "a", "an", "my", "of", "is", "it", "yet", "for", "to", "me", "please", "i", "has", "have", "did", "do"}
_SYNONYMS = {
    "gone": "status",
    "through": "status",
    "processed": "status",
    "arrived": "status",
    "where": "status",
    "when": "status",
    "update": "status",
    "money": "refund",
    "reimbursement": "refund",
    "refunded": "refund",
    "refunds": "refund",
    "whats": "what",
    "order": "order",
    "orders": "order",
    "purchase": "order",
}


class Embedder(Protocol):
    def __call__(self, text: str) -> Sequence[float]: ...


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    out = []
    for w in words:
        w = _SYNONYMS.get(w, w)
        if w in _STOP or w.isdigit():
            continue
        out.append(w)
    return out


def embed(text: str, dims: int = 64) -> list[float]:
    vec = [0.0] * dims
    for tok in tokens(text):
        h = int(hashlib.sha1(tok.encode()).hexdigest(), 16)
        vec[h % dims] += 1.0 if (h >> 8) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def extract_order_id(text: str) -> str | None:
    m = re.search(r"\b(\d{4,})\b", text)
    return m.group(1) if m else None
