"""
Minimal CLI interface.

Usage:
    python3 -m src.cli                 # interactive chat
    python3 -m src.cli --debug         # also print a trace after each reply
    python3 -m src.cli --log logs/session.jsonl   # append structured JSON trace lines

The CLI prints:
  - the answer
  - Sources: ... (when the answer cites KB documents)
  - [Recommending human handoff] (when the agent thinks this needs a person)

Type /reset to start a new session, /exit or Ctrl-D to quit.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

from src.agent import Agent, AgentResponse
from src.session import SessionStore

load_dotenv()


def print_response(resp: AgentResponse) -> None:
    print(f"\n{resp.text}")
    if resp.sources:
        print(f"\nSources: {'; '.join(resp.sources)}")
    if resp.handoff:
        print("\n[Recommending human handoff]")
    print()


def log_trace(log_path: Path, trace: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, default=str) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aster & Row support agent CLI")
    parser.add_argument("--debug", action="store_true", help="print a trace after each reply")
    parser.add_argument("--log", type=str, default=None, help="path to append structured JSON trace lines")
    args = parser.parse_args()

    agent = Agent()
    sessions = SessionStore()
    session_id = str(uuid.uuid4())
    session = sessions.get(session_id)

    print("Aster & Row support agent (mock mode)" if not _using_real_llm() else "Aster & Row support agent")
    print("Type your question, /reset to start over, or /exit to quit.\n")

    while True:
        try:
            message = input("you> ").strip()
        except EOFError:
            print()
            break
        if not message:
            continue
        if message in ("/exit", "/quit"):
            break
        if message == "/reset":
            session_id = str(uuid.uuid4())
            session = sessions.get(session_id)
            print("(session reset)\n")
            continue

        resp = agent.handle_message(session, message)
        print_response(resp)

        if args.debug:
            print("--- trace ---")
            print(json.dumps(resp.trace, indent=2, default=str))
            print("-------------\n")

        if args.log:
            log_trace(Path(args.log), resp.trace)


def _using_real_llm() -> bool:
    import os

    return bool(os.environ.get("ANTHROPIC_API_KEY"))


if __name__ == "__main__":
    main()
