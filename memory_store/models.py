"""One memory record.

Two kinds, borrowed from how agent frameworks talk about it:
  episodic - something that happened ("user asked about flights on Tuesday")
  semantic - a fact distilled from episodes ("user prefers window seats")
"""
import math
import time
import uuid
from dataclasses import dataclass, field

KINDS = ("episodic", "semantic")
# Importance halves roughly every month if a memory is never recalled.
DECAY_TAU_DAYS = 43.0  # exp(-30/43) ~= 0.5


@dataclass
class Memory:
    text: str
    kind: str = "episodic"
    importance: float = 0.5
    tags: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def __post_init__(self):
        if not self.text or not self.text.strip():
            raise ValueError("memory text must not be empty")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if not 0.0 <= self.importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")
        self.text = self.text.strip()
        self.tags = [str(t).lower() for t in self.tags]

    def effective_importance(self, now=None):
        """Importance after time decay, with a small boost for recalls."""
        now = time.time() if now is None else now
        age_days = max(0.0, (now - self.created_at) / 86400.0)
        decayed = self.importance * math.exp(-age_days / DECAY_TAU_DAYS)
        boost = min(0.2, 0.02 * self.access_count)
        return min(1.0, decayed + boost)

    def touch(self, now=None):
        self.access_count += 1
        self.last_accessed = time.time() if now is None else now

    def to_dict(self):
        return {
            "id": self.id,
            "text": self.text,
            "kind": self.kind,
            "importance": self.importance,
            "tags": self.tags,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
        }

    @classmethod
    def from_dict(cls, data):
        try:
            return cls(
                text=data["text"],
                kind=data.get("kind", "episodic"),
                importance=float(data.get("importance", 0.5)),
                tags=list(data.get("tags", [])),
                created_at=float(data["created_at"]),
                last_accessed=float(data.get("last_accessed", data["created_at"])),
                access_count=int(data.get("access_count", 0)),
                id=str(data["id"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"bad memory record: {data!r} ({exc})") from None
