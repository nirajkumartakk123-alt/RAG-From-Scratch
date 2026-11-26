"""Small BM25 (lexical ranking) over a list of texts. No dependencies beyond numpy."""
import math
import re
from collections import Counter

import numpy as np


def tokenize(text):
    """Lowercase, keep letters/digits only. No stemming, no stopword removal."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]          # word counts per chunk
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = self.lens.mean()
        n = len(self.docs)
        df = Counter(w for d in self.docs for w in d)              # in how many chunks each word appears
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query):
        """One score per chunk, in the same order as the texts given to __init__."""
        out = np.zeros(len(self.docs))
        for w in set(tokenize(query)):
            if w not in self.idf:                                  # word is in no chunk: contributes nothing
                continue
            for i, d in enumerate(self.docs):
                tf = d.get(w, 0)
                if tf:
                    norm = 1 - self.b + self.b * self.lens[i] / self.avg_len
                    out[i] += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return out