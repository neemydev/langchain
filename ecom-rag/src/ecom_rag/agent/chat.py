"""Chat with the sales agent from the terminal.

Interactive:  PYTHONPATH=src uv run python -m ecom_rag.agent.chat
One-shot:     PYTHONPATH=src uv run python -m ecom_rag.agent.chat "warm waterproof boots under $150"
"""
from __future__ import annotations

import sys

from ecom_rag.agent.agent import build_agent

CONFIG = {"configurable": {"thread_id": "cli-session"}, "recursion_limit": 12}


def ask(agent, text: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config=CONFIG)
    return result["messages"][-1].content


def main() -> None:
    agent = build_agent()

    # one-shot mode (handy for testing)
    if len(sys.argv) > 1:
        print(ask(agent, " ".join(sys.argv[1:])))
        return

    print("🛍️  Sales agent ready. Type your question (Ctrl-C or 'quit' to exit).\n")
    while True:
        try:
            user = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye 👋")
            break
        if user.lower() in {"quit", "exit"}:
            print("bye 👋")
            break
        if not user:
            continue
        print(f"\nagent › {ask(agent, user)}\n")


if __name__ == "__main__":
    main()
