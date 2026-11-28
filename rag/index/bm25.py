"""Okapi BM25 over the chunks, in memory: a few hundred chunks score in milliseconds, so a separate
lexical index service would be overhead. Same stemmer as for queries (text.tokenize)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable

from .text import tokenize


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lens) / max(len(self.lens), 1)
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            for t in q:
                if (f := tf.get(t)) is not None:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def top(self, query: str, k: int, allowed: Callable[[int], bool] = lambda i: True) -> list[tuple[int, float]]:
        ranked = sorted(((i, s) for i, s in enumerate(self.scores(query)) if s > 0 and allowed(i)),
                        key=lambda x: -x[1])
        return ranked[:k]
