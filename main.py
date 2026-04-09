
import logging
import os
import sys
import uuid

logging.getLogger("google.adk").setLevel(logging.ERROR)

import google.genai.types as types
from dotenv import load_dotenv
from google.adk.runners import InMemoryRunner

# Load .env before importing the agent (agent reads GOOGLE_API_KEY at import time)
load_dotenv()

# Validate required env vars early
missing = [v for v in ("GOOGLE_API_KEY",) if not os.getenv(v)]
if missing:
    print(f"[ERROR] Missing required environment variables: {', '.join(missing)}")
    print("        Copy .env.example → .env and fill in your values.")
    sys.exit(1)

from agent.agent import text_to_sql_agent  # noqa: E402 (import after dotenv)


WELCOME = """
╔══════════════════════════════════════════════════════╗
║          Text-to-SQL Agent  (Google ADK)             ║
║  Database: PostgreSQL  │  Model: Gemini 2.5 Flash    ║
╚══════════════════════════════════════════════════════╝

Tables available: departments, employees, projects, assignments, sales

Try asking:
  • Show all employees in the Engineering department
  • Who are the top 5 highest paid employees?
  • How many employees are in each department?
  • Which projects are currently active?
  • What is the total sales amount per region?
  • Show employees with no project assignments

Type 'exit' or 'quit' to stop.
"""


def extract_text(event) -> str:
    """Pull the final text from an ADK Event."""
    if event.content and event.content.parts:
        return "".join(
            part.text for part in event.content.parts if part.text
        ).strip()
    return ""


def run():
    print(WELCOME)

    # InMemoryRunner manages sessions in memory — no external session store needed.
    runner = InMemoryRunner(agent=text_to_sql_agent)

    # One session per CLI run. Each message in this session builds on the last,
    # so the agent remembers context across turns.
    user_id = "cli_user"
    session_id = str(uuid.uuid4())

    # Create the session (async method called via asyncio internally by ADK)
    import asyncio
    asyncio.run(
        runner.session_service.create_session(
            app_name="InMemoryRunner",
            user_id=user_id,
            session_id=session_id,
        )
    )

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        # Wrap the user's text in the ADK Content/Part structure
        new_message = types.Content(
            role="user",
            parts=[types.Part(text=user_input)],
        )

        print("\nAgent: ", end="", flush=True)

        try:
            final_response = ""

            # runner.run() is a generator that yields Event objects.
            # We iterate all events and take the last final-response one.
            for event in runner.run(
                user_id=user_id,
                session_id=session_id,
                new_message=new_message,
            ):
                if event.is_final_response():
                    text = extract_text(event)
                    if text:
                        final_response = text

            if final_response:
                print(final_response)
            else:
                print("[No response received]")

        except Exception as e:
            print(f"\n[ERROR] {e}")
            print("Make sure PostgreSQL is running and your .env is configured correctly.")


if __name__ == "__main__":
    run()