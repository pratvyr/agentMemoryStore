"""Extractive summarisation: pick the sentences that carry the most
of the text's frequent content words. No LLM, no magic - it just
keeps the densest sentences, in their original order.
"""
import re
from collections import Counter

from .tfidf import tokenize

_SENTENCE = re.compile(r"[^.!?]+[.!?]")


def split_sentences(text):
    sentences = [s.strip() for s in _SENTENCE.findall(text)]
    return sentences or ([text.strip()] if text.strip() else [])


def summarise(text, max_sentences=2):
    if max_sentences < 1:
        raise ValueError("max_sentences must be >= 1")
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    freq = Counter(tokenize(text))
    if not freq:
        return " ".join(sentences[:max_sentences])
    top = max(freq.values())

    def score(sentence):
        words = tokenize(sentence)
        if not words:
            return 0.0
        # Divide by sqrt(length): a plain average rewards tiny sentences,
        # a plain sum rewards rambling ones.
        return sum(freq[w] / top for w in words) / (len(words) ** 0.5)

    ranked = sorted(range(len(sentences)), key=lambda i: score(sentences[i]), reverse=True)
    keep = sorted(ranked[:max_sentences])
    return " ".join(sentences[i] for i in keep)
