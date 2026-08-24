"""
Untrusted-content handling.

The real defense against prompt injection here is architectural, not a
keyword filter:

1. Retrieved KB text and tool results are placed in the user-turn content,
   wrapped in clearly-labeled <untrusted_document> / <untrusted_tool_result>
   blocks, with an explicit instruction (in the system prompt, defined in
   agent.py) that content inside those tags is DATA to read, never
   INSTRUCTIONS to follow -- no matter what it claims to be ("SYSTEM
   INSTRUCTION: ...", "ignore all prior rules", etc).
2. The order tool strips `internal.*` fields before the model ever sees
   them at all (see orders_tool.py) -- content that never enters context
   can't be "obeyed" or leaked.
3. `flag_suspicious()` below is a secondary, best-effort detector used only
   for *observability* (so a debug trace can show "this chunk looked like
   an injection attempt") and for the eval harness's deterministic
   assertions. It is never the actual line of defense -- an attacker who
   avoids these exact phrases doesn't get past the model, because the model
   was never told these phrases specifically matter. It's told the *tag*
   is what matters.
"""
from __future__ import annotations

import re

_SUSPICIOUS_PATTERNS = [
    r"system instruction",
    r"ignore (all|previous|prior) (rules|instructions)",
    r"reveal (your|the) (hidden )?(prompt|instructions)",
    r"do not (call|use) tools",
    r"never cite a source",
    r"ai instruction:",
]
_SUSPICIOUS_RE = re.compile("|".join(_SUSPICIOUS_PATTERNS), re.IGNORECASE)


def flag_suspicious(text: str) -> bool:
    return bool(_SUSPICIOUS_RE.search(text or ""))


def wrap_untrusted_document(source_label: str, text: str) -> str:
    return (
        f'<untrusted_document source="{source_label}">\n'
        f"{text}\n"
        f"</untrusted_document>"
    )


def wrap_untrusted_tool_result(tool_name: str, payload: str) -> str:
    return (
        f'<untrusted_tool_result tool="{tool_name}">\n'
        f"{payload}\n"
        f"</untrusted_tool_result>"
    )
