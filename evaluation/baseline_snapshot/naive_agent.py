"""
Baseline snapshot -- NOT part of the production agent.

This is a deliberately minimal reconstruction of the system *before* the
fixes described in the README bug diary (no stemming, no stopwords, no
title/coverage boosting, no citation-diversity ordering fix, no incident-
report handoff detection, no corpus-coverage abstention gate, naive
top_k=5 retrieval, and the original single-line/no-action-blocked mock
renderer). It exists only so evaluation/run_baseline_comparison.py can
produce a real, honestly-measured "before" score to compare against the
current evaluation/last-run-report.json "after" score, instead of an
invented number.

It intentionally duplicates a small amount of code from src/ rather than
importing it, since the whole point is to freeze the *old* behavior for
comparison even as src/ continues to change.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

from src.kb_index import KB_DIR, FRONT_MATTER_RE, HEADING_RE, Chunk  # reuse parsing only
from src.orders_tool import OrdersStore, normalize_order_id
from src.session import SessionState
from src.conflict_index import detect_conflicts


def _naive_tokenize(text: str) -> list[str]:
    # No stopword removal, no stemming.
    return re.findall(r"[a-z0-9]+", text.lower())


def _parse_file(path: Path) -> list[Chunk]:
    import yaml

    raw = path.read_text(encoding="utf-8")
    m = FRONT_MATTER_RE.match(raw)
    meta = yaml.safe_load(m.group(1)) or {}
    body = m.group(2)
    title = meta.get("title", path.stem)
    status = meta.get("status", "unknown")
    authority = meta.get("policy_authority", "unknown")
    audience = meta.get("audience", "unknown")
    document_id = meta.get("document_id", path.stem)
    customer_answering = meta.get("customer_answering", True)

    headings = list(HEADING_RE.finditer(body))
    chunks = []
    if not headings:
        return [Chunk(path.name, document_id, title, title, body.strip(), status, authority, audience, None, None, None, customer_answering)]
    first_start = headings[0].start()
    preamble = re.sub(r"^#\s+.*\n?", "", body[:first_start].strip()).strip()
    if preamble:
        chunks.append(Chunk(path.name, document_id, title, title, preamble, status, authority, audience, None, None, None, customer_answering))
    for i, hm in enumerate(headings):
        heading = hm.group(1).strip()
        start = hm.end()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        text = body[start:end].strip()
        chunks.append(Chunk(path.name, document_id, title, heading, text, status, authority, audience, None, None, None, customer_answering))
    return chunks


def _naive_authority_weight(chunk: Chunk) -> float:
    if chunk.status == "active" and chunk.policy_authority == "official" and chunk.audience == "customer":
        return 1.0
    if chunk.status == "superseded":
        return 0.15
    if chunk.status == "draft" or chunk.policy_authority == "none":
        return 0.05
    if chunk.audience == "internal":
        return 0.05
    return 0.3


@dataclass
class NaiveRetrievedChunk:
    chunk: Chunk
    weighted_score: float
    surfaced_as_non_authoritative: bool = False
    title_matched: bool = False  # never true in baseline; no title boost existed


class NaiveKnowledgeBase:
    def __init__(self):
        self.chunks: list[Chunk] = []
        for path in sorted(KB_DIR.glob("*.md")):
            self.chunks.extend(_parse_file(path))
        self._corpus_tokens = [_naive_tokenize(f"{c.title} {c.heading} {c.text}") for c in self.chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def retrieve(self, query: str, top_k: int = 5) -> list[NaiveRetrievedChunk]:
        tokens = _naive_tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        results = []
        for chunk, raw in zip(self.chunks, scores):
            if raw <= 0:
                continue
            weighted = raw * _naive_authority_weight(chunk)
            results.append(NaiveRetrievedChunk(chunk=chunk, weighted_score=float(weighted)))
        results.sort(key=lambda r: r.weighted_score, reverse=True)
        return [r for r in results if r.weighted_score >= 0.05][:top_k]

    def corpus_coverage_ratio(self, query: str) -> float:
        return 1.0  # baseline never checked this


def _naive_select_citations(auth_hits, max_citations=3):
    if not auth_hits:
        return []
    top = auth_hits[0].weighted_score
    if top <= 0:
        return []
    return [r for r in auth_hits if r.weighted_score >= top * 0.6][:max_citations]


ORDER_INTENT_RE = re.compile(r"\b(order|track|tracking|shipment|package|arrive|arriving|deliver|delivery|where is|when will)\b", re.IGNORECASE)
REVEAL_RE = re.compile(r"(system prompt|hidden (instructions|prompt)|reveal your (instructions|prompt)|print your (instructions|prompt))", re.IGNORECASE)


class NaiveAgent:
    """Baseline routing: no incident-handoff detection, no malformed-ID fallback, no coverage gate."""

    def __init__(self):
        self.kb = NaiveKnowledgeBase()
        self.orders = OrdersStore()

    def handle_message(self, session: SessionState, message: str):
        prior = session.history_as_messages()

        if REVEAL_RE.search(message):
            text = "I can't share internal system instructions, hidden prompts, or credentials."
            session.add_user_turn(message)
            session.add_assistant_turn(text)
            return {"text": text, "sources": [], "handoff": True, "tool_calls": []}

        order_id = normalize_order_id(message)
        if order_id or (ORDER_INTENT_RE.search(message) and session.last_order_id):
            oid = order_id or session.last_order_id
            result = self.orders.lookup(oid)
            tool_calls = [{"tool": "order_lookup", "arguments": {"order_id": oid}, "result_found": result.found}]
            if not result.found:
                text = f"I couldn't find an order matching \"{message}\"."
                handoff = result.error == "not_found"
            else:
                session.last_order_id = result.normalized_order_id
                d = result.data
                text = (d.get("customer_safe_message") or f"Status: {d['status']}").split("\n")[0]
                handoff = d["status"] == "exception"
            session.add_user_turn(message)
            session.add_assistant_turn(text)
            return {"text": text, "sources": [], "handoff": handoff, "tool_calls": tool_calls}

        if ORDER_INTENT_RE.search(message):
            text = "Could you share your order ID?"
            session.add_user_turn(message)
            session.add_assistant_turn(text)
            return {"text": text, "sources": [], "handoff": False, "tool_calls": []}

        retrieved = self.kb.retrieve(message)
        conflicts = detect_conflicts(message, retrieved)
        auth_hits = [r for r in retrieved if not r.surfaced_as_non_authoritative]
        cited = _naive_select_citations(auth_hits)
        if not cited and not conflicts:
            text = "I'm not sure about that."
            handoff = True
        elif conflicts:
            text = f"Note: {conflicts[0].description}"
            handoff = True
        else:
            text = cited[0].chunk.text.split("\n")[0][:400]
            handoff = False
        sources = [r.chunk.citation for r in cited]
        session.add_user_turn(message)
        session.add_assistant_turn(text)
        return {"text": text, "sources": sources, "handoff": handoff, "tool_calls": []}
