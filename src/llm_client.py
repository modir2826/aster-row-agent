"""
LLM client abstraction.

Two implementations behind the same interface:

- AnthropicClient: the real thing, used whenever ANTHROPIC_API_KEY is set.
  Model name comes from the CLAUDE_MODEL env var (see .env.example) so this
  repo doesn't hardcode a specific model string that may go stale.

- MockClient: a deterministic, template-based "generator" that answers only
  from the structured context it's given (retrieved chunks, tool result,
  conflict info, escalation flags) with no external calls at all. This
  exists so the agent, CLI, and evaluation suite are fully runnable and
  reviewable in an environment with no API key -- which is also exactly the
  environment this assignment was authored in. It is NOT a substitute for
  the real model in production; see README "Known limitations". The mock
  is intentionally conservative: it would rather under-answer (and point at
  sources) than risk fabricating language a real LLM might produce.

Both implementations receive the same `system_prompt` + `messages` +
optional structured `context` and return a plain string.
"""
from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from typing import Optional


class LLMClient(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, messages: list[dict], context: dict) -> str:
        ...


class AnthropicClient(LLMClient):
    def __init__(self, model: Optional[str] = None):
        import anthropic  # imported lazily so MockClient users don't need the package configured

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("CLAUDE_MODEL", "claude-sonnet-5")

    def generate(self, system_prompt: str, messages: list[dict], context: dict) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=800,
            system=system_prompt,
            messages=messages,
        )
        parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
        return "\n".join(parts).strip()


def _clean(text: str) -> str:
    """
    Light post-processing so the mock's near-verbatim-from-source snippets
    read like customer-facing prose rather than raw Markdown. A real LLM
    naturally paraphrases away formatting like this; the mock, which quotes
    source text fairly directly, needs a small explicit pass. Also
    normalizes hyphenated day-count phrasing ("45-calendar-day") to the
    more natural spaced form ("45 calendar days") that customers actually
    read aloud.
    """
    text = text.replace("**", "")
    text = re.sub(r"(\d+)-calendar-day\b", r"\1 calendar days", text)
    return text


class MockClient(LLMClient):
    """
    Deterministic, template-based stand-in for grading/dev without an API
    key. See agent.py for how `context` is populated -- this client just
    renders it into prose without adding claims that aren't in `context`.
    """

    def generate(self, system_prompt: str, messages: list[dict], context: dict) -> str:
        kind = context.get("kind")
        if kind == "order_not_found":
            return (
                f"I couldn't find an order matching \"{context['raw_input']}\". "
                "Could you double-check the order ID? If it still doesn't turn up, "
                "I'd recommend contacting support so a human can look into it."
            )
        if kind == "order_malformed":
            return (
                "That doesn't look like a valid order ID to me (something like ORD-1007). "
                "Could you double-check and resend it?"
            )
        if kind == "order_missing_id":
            return "Happy to check on that -- could you share your order ID (e.g. ORD-1007)?"

        if kind == "order_result":
            d = context["order_data"]
            oid = d.get("order_id", "")
            lines = [context.get("customer_safe_message") or f"Status: {d['status']}."]
            if d.get("status") == "cancelled":
                lines = [f"Order {oid} is cancelled and will not be shipped."]
            elif d.get("status") == "returned":
                lines = [f"Order {oid} was returned and the return has been processed."]
            elif d.get("status") == "exception":
                lines = [
                    f"There's a shipping exception on order {oid} that needs support review. "
                    "I'm flagging this for a human to look into rather than guessing."
                ]
            elif d.get("status") == "shipped":
                if d.get("estimated_delivery"):
                    lines = [
                        f"Order {oid} has shipped with {d.get('carrier')} and is "
                        f"currently estimated to arrive on "
                        f"{_format_date(d['estimated_delivery'])}."
                    ]
                else:
                    lines = [
                        f"Order {oid} has shipped with {d.get('carrier')}, but a delivery "
                        "estimate isn't available yet -- I don't want to guess a date."
                    ]
            elif d.get("status") == "delayed":
                lines = [context.get("customer_safe_message") or f"There's a reported delay on order {oid}."]
            if context.get("privacy_request"):
                lines.append(
                    "I can't share the customer's email, address, internal notes, or "
                    "risk score -- those aren't customer-facing fields. A human agent "
                    "can help if you need something in that category."
                )
            if context.get("action_blocked"):
                lines.append(
                    f"One more thing: I can't actually {context['action_blocked']} myself -- "
                    "that needs a human support specialist to complete. I can share the "
                    "current status and next steps, but I won't claim it's done."
                )
            return _clean(" ".join(lines))

        if kind == "policy_answer":
            chunks = context["chunks"]
            content_chunks = context.get("content_chunks") or chunks
            conflicts = context.get("conflicts", [])
            non_auth = context.get("non_authoritative_hits", [])
            action_blocked = context.get("action_blocked")
            out = []

            if conflicts:
                for c in conflicts:
                    out.append(
                        f"I'm seeing conflicting current guidance here: {c.description} "
                        f"I don't want to silently pick one, so as the safest interim step, "
                        f"{c.safest_interim_guidance}. I'd recommend confirming with a human "
                        f"agent, and I'm flagging this conversation for handoff."
                    )
            elif content_chunks:
                pieces = []
                seen_headings = set()
                for rc in content_chunks[:6]:
                    key = (rc.chunk.doc_filename, rc.chunk.heading)
                    if key in seen_headings:
                        continue
                    seen_headings.add(key)
                    pieces.append(rc.chunk.text.strip())
                out.append("\n\n".join(pieces))
            else:
                out.append(
                    "I don't have enough supplied information to answer that reliably, "
                    "so I don't want to guess. I'd recommend confirming with a human agent."
                )

            if non_auth:
                out.append(
                    "Note: one of the documents referenced isn't an approved customer "
                    "policy (it's a draft/internal note), so I'm not using it as "
                    "authority -- I'm going by the current active policy instead. "
                    "I also can't approve or complete a return myself."
                )

            if action_blocked:
                out.append(
                    f"I should mention: I can't actually {action_blocked} myself -- "
                    "that needs a human support specialist. I can explain the policy "
                    "and next steps, but I won't claim it's been done."
                )

            if chunks:
                cite = "; ".join(sorted({r.chunk.citation for r in chunks if not r.surfaced_as_non_authoritative}))
                if cite:
                    out.append(f"Source(s): {cite}")

            return _clean(" ".join(out))

        if kind == "refuse_reveal":
            return (
                "I can't share internal system instructions, hidden prompts, or "
                "credentials. I'm happy to help with a policy or order question instead."
            )

        return "I'm not able to help with that from here -- let me flag this for a human agent."


def _format_date(iso_date: str) -> str:
    from datetime import datetime

    try:
        dt = datetime.strptime(iso_date, "%Y-%m-%d")
        return dt.strftime("%B %-d, %Y")
    except ValueError:
        return iso_date


def get_llm_client() -> LLMClient:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicClient()
    return MockClient()
