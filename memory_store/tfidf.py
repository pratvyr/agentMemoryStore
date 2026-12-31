"""TF-IDF retrieval written from scratch (no sklearn).

Each document becomes a sparse vector {term: tf * idf}; a query is
scored against documents with cosine similarity. Small enough to
read in one sitting, which was the point.
"""
import math
import re
from collections import Counter

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for",
    "is", "are", "was", "were", "it", "this", "that", "with", "as",
    "at", "by", "be", "i", "you", "he", "she", "we", "they", "my",
}

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class TfidfIndex:
    def __init__(self, documents):
        """documents: list of raw strings."""
        self.doc_tokens = [tokenize(d) for d in documents]
        n = len(documents)
        doc_freq = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        # Smoothed idf, always >= ~1 so common terms still count a little.
        self.idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self.vectors = [self._vector(tokens) for tokens in self.doc_tokens]

    def _vector(self, tokens):
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {
            term: (count / len(tokens)) * self.idf.get(term, 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {term: v / norm for term, v in vec.items()}

    def query(self, text):
        """Cosine similarity of the query against every document."""
        qvec = self._vector(tokenize(text))
        if not qvec:
            return [0.0] * len(self.vectors)
        scores = []
        for vec in self.vectors:
            # Both vectors are unit length, so cosine = dot product.
            scores.append(sum(w * vec.get(term, 0.0) for term, w in qvec.items()))
        return scores
