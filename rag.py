"""Tiny dependency-free BM25 (translation memory). Tokenizer keeps Indic matras inside words."""
import math
import re
from collections import Counter

_TOK = re.compile(r"[\w\u0900-\u0DFF\u200c\u200d]+|[\u3040-\u30ff\u4e00-\u9fff]")


def tokens(text):
    return _TOK.findall(text.lower())


class BM25:
    def __init__(self):
        self.docs, self.items = [], []

    def add(self, text, item):
        self.docs.append(Counter(tokens(text)))
        self.items.append(item)

    def search(self, query, k=3):
        q, n = set(tokens(query)), len(self.docs)
        if not n or not q:
            return []
        avg = (sum(sum(d.values()) for d in self.docs) / n) or 1
        df = {t: sum(1 for d in self.docs if t in d) for t in q}
        scored = []
        for d, item in zip(self.docs, self.items):
            dl, s = sum(d.values()), 0.0
            for t in q:
                if t in d:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * d[t] * 2.2 / (d[t] + 1.2 * (0.25 + 0.75 * dl / avg))
            if s > 0:
                scored.append((s, item))
        return [i for _, i in sorted(scored, key=lambda x: -x[0])[:k]]