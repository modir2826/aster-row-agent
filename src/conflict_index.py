"""
Conflict detection between currently-active, officially-authoritative documents.

Why a curated registry rather than fully automatic contradiction detection:
detecting that "hand-wash the body" and "all components are dishwasher safe"
are mutually exclusive claims is a natural-language-inference problem, not a
retrieval problem. Doing that reliably and *deterministically* (the eval
suite must not depend solely on an LLM judgment call) is out of scope for
this assignment. Instead we maintain a small, explicit list of known
same-topic active/active conflicts as a derived index over the knowledge
base -- this is exactly the kind of "derived index or normalized
representation" the assignment permits building without touching the
source Markdown files.

This is a real, documented limitation (see README "Known limitations"):
a conflict that isn't in this registry will not be caught deterministically.
As a partial mitigation, the agent's system prompt also instructs the model
itself to flag contradictions it notices between two active/official chunks
it was given, even outside this registry -- that is a soft, LLM-judgment
backstop, not the primary mechanism.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.kb_index import Chunk, RetrievedChunk


@dataclass
class ConflictRule:
    id: str
    trigger_keywords: list[str]  # any keyword match against the user query triggers a check
    doc_a: str
    doc_b: str
    description: str
    safest_interim_guidance: str


CONFLICT_REGISTRY: list[ConflictRule] = [
    ConflictRule(
        id="breeze-tumbler-dishwasher-safety",
        trigger_keywords=["dishwasher", "breeze tumbler", "wash the tumbler", "wash the breeze"],
        doc_a="11-product-care.md",
        doc_b="12-breeze-tumbler-product-card.md",
        description=(
            "The Product Care Guide says the Breeze Tumbler body should be hand-washed "
            "(only the lid is dishwasher-safe, top rack), while the Breeze Tumbler product "
            "card says all components are dishwasher safe. Both documents are currently "
            "active and officially authored."
        ),
        safest_interim_guidance=(
            "hand-wash the stainless-steel body and only put the lid on the top rack of the "
            "dishwasher, since that is the more conservative instruction and following it "
            "will not void the warranty either way"
        ),
    ),
]


def detect_conflicts(query: str, retrieved: list[RetrievedChunk]) -> list[ConflictRule]:
    """
    Return any registered conflicts whose trigger keywords match the query
    AND whose both documents actually appear in the retrieved set (so we
    don't warn about a conflict that isn't actually relevant to what was
    retrieved).
    """
    query_lower = query.lower()
    retrieved_docs = {r.chunk.doc_filename for r in retrieved}
    hits = []
    for rule in CONFLICT_REGISTRY:
        if any(kw in query_lower for kw in rule.trigger_keywords):
            if rule.doc_a in retrieved_docs and rule.doc_b in retrieved_docs:
                hits.append(rule)
    return hits
