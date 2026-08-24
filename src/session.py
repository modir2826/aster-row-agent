"""
Multi-turn conversation state.

Two things live here:

1. Plain turn history (role, content) -- sent to the LLM so it has the
   actual conversation, which is enough for the model itself to resolve
   most pronoun/ellipsis follow-ups ("What about Canada?") *once it has
   the history in context*.

2. A retrieval-query rewriter. The LLM having history doesn't help the
   *retriever* by itself: BM25 scores the current message in isolation, and
   a message like "What about Canada, and how long does it take?" barely
   overlaps lexically with the shipping docs (see README bug diary, entry
   2). So short/elliptical follow-ups get the previous on-topic user
   message prepended before we hit the retriever. This is a heuristic, not
   a semantic coreference resolver -- documented as a known limitation.

3. Slot memory for the *tool* layer: last order ID mentioned, so "When will
   it arrive?" after "Where is ORD-1007?" doesn't require re-asking for the
   ID.

Each session is isolated by session_id so concurrent conversations never
bleed into each other.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

FOLLOWUP_MARKERS = [
    "what about", "and what about", "how about", "what if", "and if",
    "also", "and how long", "and when", "when will it", "when does it",
    "what's the", "whats the",
]


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class SessionState:
    session_id: str
    turns: list[Turn] = field(default_factory=list)
    last_order_id: Optional[str] = None
    last_retrieval_query: Optional[str] = None
    last_topic_message: Optional[str] = None  # last user msg that drove a real KB retrieval

    def add_user_turn(self, content: str) -> None:
        self.turns.append(Turn("user", content))

    def add_assistant_turn(self, content: str) -> None:
        self.turns.append(Turn("assistant", content))

    def history_as_messages(self, max_turns: int = 12) -> list[dict]:
        recent = self.turns[-max_turns:]
        return [{"role": t.role, "content": t.content} for t in recent]

    def looks_like_followup(self, message: str) -> bool:
        m = message.strip().lower()
        if len(m.split()) <= 6:
            return True
        return any(marker in m for marker in FOLLOWUP_MARKERS)

    def build_retrieval_query(self, message: str) -> str:
        """
        Combine the current message with the last on-topic user message when
        the current one looks like a short elliptical follow-up. Otherwise
        use the message as-is and update what "on-topic" means going
        forward.
        """
        if self.last_topic_message and self.looks_like_followup(message):
            query = f"{self.last_topic_message} {message}"
        else:
            query = message
        return query

    def note_topic_message(self, message: str) -> None:
        self.last_topic_message = message


class SessionStore:
    """In-memory session registry keyed by session_id."""

    def __init__(self):
        self._sessions: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return self._sessions[session_id]

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
