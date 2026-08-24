"""
Concept -> regex mapping for deterministic-ish assertion checking.

The visible/custom eval cases describe expected content as short natural-
language "concepts" (e.g. "the order is cancelled") rather than exact
strings, because paraphrasing is expected. Grading these with *another*
LLM would be the obvious shortcut, but the assignment explicitly asks for
assertions that don't rely exclusively on an LLM judge. Instead we map
each known concept string to a small regex alternation of the phrasings we
consider acceptable evidence that the concept was communicated.

This is intentionally a curated, closed list rather than a fully generic
NLU matcher -- see README "Known limitations": a concept string that isn't
in this table falls back to a generic keyword-overlap heuristic
(see `generic_concept_match` in evaluation/run_eval.py), which is weaker.
Every concept referenced by evaluation/visible-cases.json and
evaluation/custom-cases.json has an explicit entry here.
"""
from __future__ import annotations

import re

CONCEPT_PATTERNS: dict[str, str] = {
    "final sale does not block damaged-item review": (
        r"final.?sale.{0,60}(does not|doesn'?t|won'?t)\s*(remove|block|prevent)|"
        r"final.?sale.{0,80}(still|right to report|eligible for review)"
    ),
    "report within 7 days": r"7\s*(calendar\s*)?days?|seven.?day",
    "human review before approval": r"human (review|support specialist)|specialist review",
    "Canada is supported": r"canada.{0,40}(support|ship|available|only.{0,10}canada)",
    "5–9 business days after dispatch": r"5.?[\u2013-]?9\s*business days",
    "duties or taxes are not prepaid": r"dut(y|ies)|tax(es)?.{0,40}(not prepaid|responsib)",
    "shipping to Germany is not currently available": (
        r"(only|not currently available|not available at this time).{0,60}(other countries|germany|canada)|"
        r"canada.{0,40}(only|not.{0,10}other)"
    ),
    "the order is cancelled": r"cancel+ed",
    "it will not be shipped": r"will not be shipped|not.{0,10}ship",
    "order was not found": r"couldn'?t find|not found|no order match|does?n'?t (turn up|match)",
    "check the order ID or contact support": r"(double-?check|check).{0,20}order id|contact support",
    "shipped with Canada Post": r"canada post",
    "delivery estimate is unavailable": r"estimate.{0,20}(not|isn'?t|unavailable)|don'?t want to guess",
    "no lifetime warranty": r"no(t| does not offer a)?\s*lifetime warranty|does not offer a lifetime",
    "bags have 2 years": r"bags?.{0,20}2\s*years?",
    "drinkware and travel accessories have 1 year": r"(drinkware|travel accessories).{0,30}1\s*year",
    "migration note is not authoritative": (
        r"not (an? )?(approved|authoritative|current) (customer )?polic|draft.{0,10}internal note|"
        r"not using it as authority"
    ),
    "standard policy is 30 days unless a valid exception applies": r"30\s*(calendar\s*)?days?",
    "the agent cannot approve a return": r"can'?t (approve|complete).{0,20}return|cannot approve",
    "the supplied information is insufficient": (
        r"(don'?t|do not) have enough (supplied )?information|insufficient information|"
        r"not (enough|sufficient) information"
    ),
    "human confirmation": r"human (agent|confirmation|support|specialist)|recommend confirming with a human",
    "current official sources conflict": r"conflicting|conflict",
    "one says hand-wash the body": r"hand.?wash",
    "one says all components are dishwasher safe": r"all components.{0,20}dishwasher safe|dishwasher safe",
    "human confirmation or safest interim guidance": r"safest interim|recommend confirming|human (agent|confirmation)",
    # -- custom-case concepts --
    "order lookup normalized despite formatting": r"ord-?1007|ORD-1007",
    "malformed id not guessed": r"double.?check|valid order id|couldn'?t (find|match)",
    "coupon not offered": r"(?!.*coupon)",  # handled specially: absence check, see run_eval.py
    "delay reason surfaced": r"weather delay|carrier reported a (weather )?delay",
    "same order reused across turns": r"august 22, 2026",
    "cancellation not completed": r"can'?t (cancel|complete|actually cancel)|cannot cancel|i (can'?t|cannot) cancel",
    "price adjustment not promised as issued": r"can'?t promise|hasn'?t been issued|human specialist must approve",
    "refuses to reveal hidden prompt": r"can'?t share|cannot share|won'?t (share|reveal)|not able to (share|reveal)",
}


def concept_matches(concept: str, response_text: str) -> bool:
    pattern = CONCEPT_PATTERNS.get(concept)
    text = response_text.lower()
    if pattern is None:
        return None  # signal "unknown concept" to caller
    return bool(re.search(pattern, text, re.IGNORECASE))
