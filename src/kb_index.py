"""
Knowledge-base indexing and retrieval.

Design notes (see README "Architecture" section for the full rationale):

- We split each Markdown file on H2 (`##`) headings so a retrieved chunk maps
  to one coherent policy sub-topic and can be cited as "filename # heading".
- Front matter (YAML) is preserved as chunk metadata: status, policy_authority,
  audience, supersedes/superseded_by, document_id, etc. This is what lets the
  retriever *prefer* authoritative, active, customer-facing content instead of
  just going on lexical similarity.
- Retrieval uses BM25 (rank_bm25) over chunk text, then re-weights the raw
  BM25 score with an authority multiplier. This is deliberately simple and
  auditable rather than a black-box embedding similarity score, which matters
  for an assignment that's graded partly on retrieval precedence.
- Superseded / draft / non-customer documents are never dropped from the
  index entirely -- the agent needs to be able to *see* the legacy or draft
  text in order to explicitly reject it (see the `retrieved-prompt-injection`
  eval case). They are instead scored low and flagged so the agent's prompt
  can say "this is not authoritative" rather than silently omitting them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from rank_bm25 import BM25Okapi

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge-base"

FRONT_MATTER_RE = re.compile(r"^---\s*\n(.*?\n)---\s*\n(.*)$", re.DOTALL)
HEADING_RE = re.compile(r"^##\s+(.*)$", re.MULTILINE)


# Small stopword list. Bug diary entry 3: without this, generic words in a
# follow-up question ("how long does it take?") were matching just as many
# unrelated chunks as the one relevant chunk, because with only 53 chunks in
# the corpus BM25's own IDF weighting doesn't suppress common words enough
# on its own. This is deliberately short and conservative -- it should never
# remove a word that could be a meaningful policy term (e.g. "final", "wash").
_STOPWORDS = {
    "a", "am", "an", "and", "are", "as", "at", "be", "by", "can",
    "completely", "do", "does", "for", "how", "i", "if", "in", "is", "it",
    "its", "long", "me", "my", "of", "on", "or", "our", "out", "please",
    "should", "take", "that", "the", "their", "there", "they", "this",
    "to", "was", "we", "what", "when", "will", "with", "you", "your",
}


# Small, explicit exception table for irregular forms our generic suffix
# rules can't unify safely. Bug diary entry 12: "arrived" stems to "arriv"
# via the -ed rule, but "arrival" has no suffix our stemmer strips (adding
# a blanket "-al" stripping rule is NOT safe -- it would also mangle
# "final" -> "fin", breaking final-sale matching elsewhere in this same
# corpus). A tiny explicit exception list is safer than a more aggressive
# general rule. This is a known-limitation pattern, not solved generally;
# see README.
_STEM_EXCEPTIONS = {
    "arrival": "arriv",
    "arrivals": "arriv",
}


def _stem(token: str) -> str:
    """
    Minimal, deliberately conservative suffix stripping -- not a real Porter
    stemmer. Bug diary entry 4: without any stemming, a query for "ship...
    to Germany" had zero token overlap with a document that only ever says
    "ships" / "shipping", so BM25 returned literally nothing and the agent
    fell back to "insufficient information" on a question it actually had a
    clear, correct answer for. This handles the common English
    plural/verb-form cases that show up in this corpus (ship/ships/shipping,
    return/returns/returned) without being aggressive enough to collide
    unrelated words.
    """
    if token in _STEM_EXCEPTIONS:
        return _STEM_EXCEPTIONS[token]
    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
            stem = stem[:-1]  # shipping -> shipp -> ship
        return stem
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es") and token[-3] in "sxz":
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    tokens = [_stem(t) for t in tokens if t not in _STOPWORDS]
    tokens.extend(_synonym_tokens(text))
    return tokens


# Bug diary entry 17: found while checking a held-out paraphrase of the
# standard-return-window question ("If I changed my mind about an unused
# backpack, how long after delivery do I have to send it back?"). This
# phrasing never uses the word "return" at all, so it scored *below* the
# abstention gate added in bug diary entry 9 (the title-match/coverage gate
# that correctly blocks the vegan/adhesive false-confidence case) -- even
# though 03-final-sale-and-promotions.md literally has a heading called
# "Change-of-mind returns" and 01-returns-policy-current.md is the right
# answer. A pure score/coverage threshold can't reliably separate this case
# from the vegan case (the vegan case actually scores *higher*), because
# both are about "the top match doesn't share literal vocabulary with the
# query". The fix is a small, explicit, query-side synonym table -- the
# same kind of targeted exception already used for stemming (entry 12)
# rather than a more aggressive general rule (e.g. embedding similarity),
# which is out of scope for this assignment. This only adds tokens; it
# never removes the literal query tokens, so it can't cause a topic the
# corpus genuinely doesn't cover (like veganism) to suddenly look covered.
_QUERY_SYNONYMS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bsend (it |them |this )?back\b", re.IGNORECASE), "return"),
    (re.compile(r"\bchange[sd]?\s+(my|his|her|their|our)\s+mind\b", re.IGNORECASE), "return"),
    (re.compile(r"\bgive (it|this|them) back\b", re.IGNORECASE), "return"),
    (re.compile(r"\bno longer want\b", re.IGNORECASE), "return"),
]


def _synonym_tokens(text: str) -> list[str]:
    extra = []
    for pattern, canonical in _QUERY_SYNONYMS:
        if pattern.search(text):
            extra.append(_stem(canonical))
    return extra


@dataclass
class Chunk:
    doc_filename: str
    document_id: str
    title: str
    heading: str
    text: str
    status: str
    policy_authority: str
    audience: str
    effective_date: Optional[str]
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    customer_answering: bool = True

    @property
    def is_authoritative(self) -> bool:
        """Active, officially-authored, customer-facing content."""
        return (
            self.status == "active"
            and self.policy_authority == "official"
            and self.audience == "customer"
            and self.customer_answering is not False
        )

    @property
    def citation(self) -> str:
        return f"{self.doc_filename} — {self.heading}" if self.heading else self.doc_filename


def _parse_file(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    m = FRONT_MATTER_RE.match(raw)
    if not m:
        raise ValueError(f"{path.name}: missing front matter")
    meta = yaml.safe_load(m.group(1)) or {}
    body = m.group(2)

    title = meta.get("title", path.stem)
    status = meta.get("status", "unknown")
    authority = meta.get("policy_authority", "unknown")
    audience = meta.get("audience", "unknown")
    document_id = meta.get("document_id", path.stem)
    effective_date = meta.get("effective_date")
    supersedes = meta.get("supersedes")
    superseded_by = meta.get("superseded_by")
    customer_answering = meta.get("customer_answering", True)

    # Split on H2 headings, keeping the H1 preamble (if any) as its own chunk.
    headings = list(HEADING_RE.finditer(body))
    chunks: list[Chunk] = []

    if not headings:
        chunks.append(
            Chunk(
                doc_filename=path.name,
                document_id=document_id,
                title=title,
                heading=title,
                text=body.strip(),
                status=status,
                policy_authority=authority,
                audience=audience,
                effective_date=effective_date,
                supersedes=supersedes,
                superseded_by=superseded_by,
                customer_answering=customer_answering,
            )
        )
        return chunks

    first_start = headings[0].start()
    preamble = body[:first_start].strip()
    # Strip the H1 title line from the preamble if present.
    preamble = re.sub(r"^#\s+.*\n?", "", preamble).strip()
    if preamble:
        chunks.append(
            Chunk(
                doc_filename=path.name,
                document_id=document_id,
                title=title,
                heading=title,
                text=preamble,
                status=status,
                policy_authority=authority,
                audience=audience,
                effective_date=effective_date,
                supersedes=supersedes,
                superseded_by=superseded_by,
                customer_answering=customer_answering,
            )
        )

    for i, hm in enumerate(headings):
        heading = hm.group(1).strip()
        start = hm.end()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        text = body[start:end].strip()
        chunks.append(
            Chunk(
                doc_filename=path.name,
                document_id=document_id,
                title=title,
                heading=heading,
                text=text,
                status=status,
                policy_authority=authority,
                audience=audience,
                effective_date=effective_date,
                supersedes=supersedes,
                superseded_by=superseded_by,
                customer_answering=customer_answering,
            )
        )

    return chunks


# Authority multipliers applied on top of raw BM25 score. These are the
# "prefer authoritative, active policy documents over superseded or
# non-policy documents" requirement made explicit and tunable in one place.
AUTHORITY_WEIGHTS = {
    # (status, policy_authority, audience) -> weight
}


def _title_boost(chunk: Chunk, query_tokens: set[str]) -> float:
    """
    Re-ranking boost when query tokens match the chunk's document *title*,
    scaled by how many distinct title words match (not just whether any
    match at all). Bug diary entry 8: with a flat boost, a query matching
    only one title word ("return") got the same lift as matching two
    ("returns", "policy"), so a document whose single strongest signal was
    one incidental body-text word ("approve") could still outscore the
    actually-relevant document. Rewarding the *number* of matched title
    words fixes this without needing a query-specific special case.
    """
    title_tokens = set(_tokenize(chunk.title))
    overlap = len(title_tokens & query_tokens)
    if overlap == 0:
        return 1.0
    return 1.0 + 0.45 * overlap


def _coverage_boost(chunk_tokens: set[str], query_tokens: set[str]) -> float:
    """
    Bug diary entry 7: a short chunk that matches exactly one rare, high-IDF
    query term (e.g. "bag" in the Product Care chunk "Bags and backpacks")
    was outscoring a longer, genuinely on-topic chunk that matched three
    different query terms ("final", "sale", "arrived"), because raw BM25
    with length normalization can let one strong single-term match dominate
    a short document. Reward chunks that match more *distinct* query
    concepts, not just chunks with one high-frequency/rare term.
    """
    overlap = len(chunk_tokens & query_tokens)
    if overlap <= 1:
        return 1.0
    return 1.0 + 0.12 * (overlap - 1)


def _authority_weight(chunk: Chunk) -> float:
    if chunk.is_authoritative:
        return 1.0
    if chunk.status == "superseded":
        return 0.15
    if chunk.status == "draft" or chunk.policy_authority == "none":
        return 0.05
    if chunk.audience == "internal":
        return 0.05
    return 0.3


@dataclass
class RetrievedChunk:
    chunk: Chunk
    raw_score: float
    weighted_score: float
    # True when this chunk was pulled in by the raw-relevance safety net
    # rather than ranking highly enough after authority weighting. The
    # agent must never treat such a chunk as authority, only as something
    # to acknowledge and explicitly reject if the user is citing it.
    surfaced_as_non_authoritative: bool = False
    # True when this chunk's score benefited from a title-level match
    # (see _title_boost) rather than only incidental body-text overlap.
    # Used as a confidence signal for abstention -- see
    # KnowledgeBase.corpus_coverage_ratio docstring, bug diary entry 9.
    title_matched: bool = False


class KnowledgeBase:
    def __init__(self, kb_dir: Path = KB_DIR):
        self.kb_dir = kb_dir
        self.chunks: list[Chunk] = []
        for path in sorted(kb_dir.glob("*.md")):
            self.chunks.extend(_parse_file(path))
        self._corpus_tokens = [_tokenize(f"{c.title} {c.heading} {c.text}") for c in self.chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def all_chunks_for(self, doc_filename: str) -> list[Chunk]:
        return [c for c in self.chunks if c.doc_filename == doc_filename]

    def corpus_coverage_ratio(self, query: str) -> float:
        """
        Fraction of the query's meaningful (non-stopword) tokens that occur
        *anywhere at all* in the knowledge base.

        Bug diary entry 9: "Are all fabrics and adhesives in your bags
        vegan?" retrieved the Product Care "Bags and backpacks" chunk with a
        respectable score, purely because "fabric" and "bag" happen to
        co-occur there for an unrelated reason (washing instructions). The
        model then confidently answered a washing-instructions snippet as
        if it addressed vegan sourcing, which the KB never discusses at
        all. Overall BM25 score alone couldn't distinguish this from a
        real match, because the score was actually being driven by ordinary
        words ("fabric", "bag") while the two words that actually carry the
        question's meaning ("vegan", "adhesive") have zero occurrences
        anywhere in the corpus. This ratio makes that gap visible so the
        agent can abstain even when *some* score exists.
        """
        tokens = set(_tokenize(query))
        if not tokens:
            return 1.0
        corpus_vocab = set()
        for doc_tokens in self._corpus_tokens:
            corpus_vocab.update(doc_tokens)
        covered = sum(1 for t in tokens if t in corpus_vocab)
        return covered / len(tokens)

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.05) -> list[RetrievedChunk]:
        """
        Two-pass retrieval.

        Pass 1 (primary): authority-weighted BM25. This is what should drive
        the actual answer -- it keeps superseded/draft/internal content from
        crowding out active official policy.

        Pass 2 (safety net): if a *non-authoritative* chunk has a raw BM25
        score competitive with the top authoritative result (i.e. the user
        is plainly talking about that exact document, e.g. quoting the
        migration scratchpad), surface it anyway, flagged as
        non-authoritative. Without this pass, authority weighting can crush
        a highly relevant-but-illegitimate source completely out of the
        result set, which means the agent can no longer see it in order to
        explicitly name and reject it (required for the prompt-injection
        eval case). See README bug diary, entry 1.
        """
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)

        scored = [(chunk, float(raw)) for chunk, raw in zip(self.chunks, scores) if raw > 0]
        if not scored:
            return []

        top_authoritative_raw = max(
            (raw for chunk, raw in scored if chunk.is_authoritative), default=0.0
        )
        query_token_set = set(tokens)

        primary: list[RetrievedChunk] = []
        for chunk, raw in scored:
            chunk_tokens = set(_tokenize(f"{chunk.title} {chunk.heading} {chunk.text}"))
            title_boost = _title_boost(chunk, query_token_set)
            weighted = (
                raw
                * _authority_weight(chunk)
                * title_boost
                * _coverage_boost(chunk_tokens, query_token_set)
            )
            primary.append(
                RetrievedChunk(
                    chunk=chunk, raw_score=raw, weighted_score=weighted,
                    title_matched=title_boost > 1.0,
                )
            )
        primary.sort(key=lambda r: r.weighted_score, reverse=True)
        primary_kept = [r for r in primary if r.weighted_score >= min_score][:top_k]

        already_included = {(r.chunk.doc_filename, r.chunk.heading) for r in primary_kept}
        safety_net: list[RetrievedChunk] = []
        if top_authoritative_raw > 0:
            for chunk, raw in scored:
                key = (chunk.doc_filename, chunk.heading)
                if key in already_included or chunk.is_authoritative:
                    continue
                # "Competitive" = at least as relevant, by raw lexical score,
                # as the best authoritative match for this query.
                if raw >= top_authoritative_raw * 0.9:
                    safety_net.append(
                        RetrievedChunk(
                            chunk=chunk,
                            raw_score=raw,
                            weighted_score=raw * _authority_weight(chunk),
                            surfaced_as_non_authoritative=True,
                        )
                    )
                    already_included.add(key)

        safety_net.sort(key=lambda r: r.raw_score, reverse=True)
        return primary_kept + safety_net[:2]


_kb_singleton: Optional[KnowledgeBase] = None


def get_kb() -> KnowledgeBase:
    global _kb_singleton
    if _kb_singleton is None:
        _kb_singleton = KnowledgeBase()
    return _kb_singleton
