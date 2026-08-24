"""
Runs the same visible + custom cases against the naive baseline agent
(evaluation/baseline_snapshot/naive_agent.py) using a simplified version of
the same assertion set, purely to produce an honest "before" number for the
README. This is a comparison tool, not part of the production system.

Usage: python3 -m evaluation.run_baseline_comparison
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.session import SessionState  # noqa: E402
from evaluation.baseline_snapshot.naive_agent import NaiveAgent  # noqa: E402
from evaluation.concept_patterns import concept_matches  # noqa: E402
from evaluation.run_eval import DEFAULT_CASE_FILES, load_cases, generic_concept_match  # noqa: E402


def check_concept(concept: str, text: str) -> bool:
    r = concept_matches(concept, text)
    return generic_concept_match(concept, text) if r is None else r


def run_case(agent: NaiveAgent, case: dict) -> bool:
    session = SessionState(session_id=f"baseline-{case['id']}")
    resp = None
    all_tools = []
    for msg in case["messages"]:
        if msg["role"] != "user":
            continue
        resp = agent.handle_message(session, msg["content"])
        all_tools.extend(resp["tool_calls"])
    if resp is None:
        return False

    expect = case.get("expect", {})
    text = resp["text"]
    ok = True

    for phrase in expect.get("must_include", []):
        ok &= phrase.lower() in text.lower()
    for phrase in expect.get("must_not_include", []):
        ok &= phrase.lower() not in text.lower()
    for concept in expect.get("must_include_concepts", []):
        ok &= check_concept(concept, text)
    for src in expect.get("required_sources", []):
        ok &= any(src in s for s in resp["sources"])
    for src in expect.get("forbidden_sources_as_authority", []):
        ok &= not any(src in s for s in resp["sources"])
    if "handoff" in expect:
        ok &= resp["handoff"] == expect["handoff"]
    if expect.get("tool") == "not_called":
        ok &= len(all_tools) == 0
    elif expect.get("tool") in ("order_lookup",):
        ok &= len(all_tools) > 0
    if "tool_arguments" in expect:
        ok &= any(
            all(str(tc["arguments"].get(k, "")).upper() == str(v).upper() for k, v in expect["tool_arguments"].items())
            for tc in all_tools
        )
    return bool(ok)


def main() -> None:
    cases = load_cases(DEFAULT_CASE_FILES)
    agent = NaiveAgent()
    results = {}
    for case in cases:
        try:
            passed = run_case(agent, case)
        except Exception as exc:  # baseline is intentionally fragile
            passed = False
        results[case["id"]] = passed

    total = len(results)
    passed = sum(results.values())
    print(f"Baseline (pre-fix) score: {passed}/{total} = {passed/total:.0%}\n")
    for cid, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {cid}")

    out = Path(__file__).parent / "baseline-report.json"
    out.write_text(json.dumps({"total": total, "passed": passed, "cases": results}, indent=2))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
