"""The memory store itself: add, recall, consolidate, persist."""
import json
import os
import time

from .models import Memory
from .summarise import summarise
from .tfidf import TfidfIndex

FORMAT_VERSION = 1


class MemoryStore:
    def __init__(self):
        self._memories = {}  # id -> Memory, insertion ordered

    def __len__(self):
        return len(self._memories)

    def add(self, text, kind="episodic", importance=0.5, tags=None, now=None):
        memory = Memory(text=text, kind=kind, importance=importance, tags=tags or [])
        if now is not None:
            memory.created_at = memory.last_accessed = now
        self._memories[memory.id] = memory
        return memory

    def get(self, memory_id):
        return self._memories.get(memory_id)

    def all(self, kind=None):
        memories = list(self._memories.values())
        if kind is not None:
            memories = [m for m in memories if m.kind == kind]
        return memories

    def search(self, query, top_k=5, kind=None, now=None):
        """Rank by mostly lexical relevance, partly current importance.

        Returns [(score, memory), ...] best first. Only memories that
        share at least one content word with the query are returned.
        Recalled memories get an access bump (that is what slows decay).
        """
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        candidates = self.all(kind=kind)
        if not candidates:
            return []
        similarities = TfidfIndex([m.text for m in candidates]).query(query)
        scored = []
        for memory, sim in zip(candidates, similarities):
            if sim <= 0:
                continue
            score = 0.8 * sim + 0.2 * memory.effective_importance(now)
            scored.append((score, memory))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        results = scored[:top_k]
        for _, memory in results:
            memory.touch(now)
        return results

    def consolidate(self, max_sentences=2, min_episodes=3):
        """Distil episodic memories into one semantic summary memory.

        Returns the new Memory, or None if there is not enough to
        summarise yet. Originals are kept; pruning is a separate step.
        """
        episodes = self.all(kind="episodic")
        if len(episodes) < min_episodes:
            return None
        joined = " ".join(
            m.text if m.text.endswith((".", "!", "?")) else m.text + "."
            for m in episodes
        )
        summary = summarise(joined, max_sentences=max_sentences)
        importance = max(m.effective_importance() for m in episodes)
        return self.add(summary, kind="semantic", importance=importance,
                        tags=["consolidated"])

    def prune(self, threshold=0.05, now=None):
        """Drop memories whose decayed importance fell below threshold.
        Semantic memories are never pruned. Returns how many went."""
        now = time.time() if now is None else now
        doomed = [
            m.id for m in self._memories.values()
            if m.kind == "episodic" and m.effective_importance(now) < threshold
        ]
        for memory_id in doomed:
            del self._memories[memory_id]
        return len(doomed)

    # -- persistence -------------------------------------------------
    def save(self, path):
        data = {
            "version": FORMAT_VERSION,
            "memories": [m.to_dict() for m in self._memories.values()],
        }
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)  # don't leave a half-written store behind

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or data.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported memory file format in {path}")
        store = cls()
        for record in data.get("memories", []):
            memory = Memory.from_dict(record)
            store._memories[memory.id] = memory
        return store
