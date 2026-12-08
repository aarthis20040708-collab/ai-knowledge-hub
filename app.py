"""Standalone CLI chatbot entry point using Groq."""

import sys

from dotenv import load_dotenv

from ai_engine import stream_chat_response

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()


def run_cli() -> None:
    """Run an interactive multi-turn terminal chat session."""
    print("AI Knowledge Hub CLI (type 'exit' or 'quit' to stop)")
    history: list[dict] = []

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if user_text.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not user_text:
            continue

        history.append({"role": "user", "content": user_text})
        print("AI: ", end="", flush=True)
        chunks: list[str] = []
        for token in stream_chat_response(messages=history):
            print(token, end="", flush=True)
            chunks.append(token)
        print()
        history.append({"role": "assistant", "content": "".join(chunks)})


if __name__ == "__main__":
    run_cli()
