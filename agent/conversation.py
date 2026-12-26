"""In-memory conversation history, so follow-up questions can see earlier results.

The store is bounded (least-recently-used eviction plus a time-to-live), and
each conversation keeps only its most recent turns. History lives in the
process, so the Kubernetes Deployment runs one agent replica (see
``docs/AI_AGENT.md``, limitations).
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Turn:
    """One user message and every message the agent produced for it."""

    user_message: str
    messages: list[dict[str, Any]]
    made_prediction: bool = False


@dataclass
class Conversation:
    id: str
    turns: list[Turn] = field(default_factory=list)
    updated_at: float = 0.0

    def history(self) -> list[dict[str, Any]]:
        return [message for turn in self.turns for message in turn.messages]

    def user_texts(self) -> list[str]:
        """Only what the user typed: tool results and assistant text are excluded."""
        return [turn.user_message for turn in self.turns]

    def has_prediction(self) -> bool:
        """True if an earlier turn returned a real prediction from /predict."""
        return any(turn.made_prediction for turn in self.turns)


class ConversationStore:
    """Thread-safe, bounded store of conversations."""

    def __init__(
        self,
        *,
        max_conversations: int = 500,
        ttl_seconds: float = 3600.0,
        max_turns: int = 10,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_conversations = max_conversations
        self._ttl = ttl_seconds
        self._max_turns = max_turns
        self._clock = clock
        self._items: OrderedDict[str, Conversation] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def get_or_create(self, conversation_id: str | None) -> Conversation:
        """Return a copy-safe snapshot of the conversation (new if unknown or expired)."""
        now = self._clock()
        with self._lock:
            self._expire(now)
            existing = self._items.get(conversation_id) if conversation_id else None
            if existing is not None:
                self._items.move_to_end(existing.id)
                return Conversation(existing.id, list(existing.turns), existing.updated_at)
            return Conversation(conversation_id or uuid.uuid4().hex, [], now)

    def save_turn(self, conversation: Conversation, turn: Turn) -> None:
        now = self._clock()
        with self._lock:
            stored = self._items.get(conversation.id)
            turns = list(stored.turns if stored else conversation.turns) + [turn]
            if self._max_turns:
                turns = turns[-self._max_turns:]
            else:
                turns = []
            self._items[conversation.id] = Conversation(conversation.id, turns, now)
            self._items.move_to_end(conversation.id)
            while len(self._items) > self._max_conversations:
                self._items.popitem(last=False)

    def _expire(self, now: float) -> None:
        expired = [cid for cid, conv in self._items.items() if now - conv.updated_at > self._ttl]
        for cid in expired:
            del self._items[cid]
