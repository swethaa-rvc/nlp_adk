"""
app.py

Gradio web UI for the Text-to-SQL Agent.

Run with:
    python app.py
Then open http://localhost:7860 in your browser.
"""

import logging
import os
import uuid
import asyncio

import gradio as gr
from dotenv import load_dotenv
import google.genai.types as types

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
log = logging.getLogger("nlp-agent")
logging.getLogger("google.adk").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("gradio").setLevel(logging.WARNING)

load_dotenv()

missing = [v for v in ("GOOGLE_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT") if not os.getenv(v)]
if missing:
    raise EnvironmentError(f"Missing required environment variables: {', '.join(missing)}")

from agent.agent import text_to_sql_agent  # noqa: E402
from google.adk.runners import InMemoryRunner


# One runner for the lifetime of the app
runner = InMemoryRunner(agent=text_to_sql_agent)

# Map gr.State session_id → created flag
_sessions: dict[str, bool] = {}


def _get_or_create_session(session_id: str) -> str:
    if session_id not in _sessions:
        asyncio.run(
            runner.session_service.create_session(
                app_name="InMemoryRunner",
                user_id="ui_user",
                session_id=session_id,
            )
        )
        _sessions[session_id] = True
    return session_id


def _extract_text(event) -> str:
    if event.content and event.content.parts:
        return "".join(p.text for p in event.content.parts if p.text).strip()
    return ""


def chat(user_message: str, history: list, session_id: str):
    """Called by Gradio on each user message."""
    session_id = _get_or_create_session(session_id)
    log.info("USER: %s", user_message)

    new_message = types.Content(
        role="user",
        parts=[types.Part(text=user_message)],
    )

    final_response = ""
    sql_queries: list[str] = []

    try:
        for event in runner.run(
            user_id="ui_user",
            session_id=session_id,
            new_message=new_message,
        ):
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "function_call") and part.function_call:
                        fn = part.function_call
                        args = dict(fn.args) if fn.args else {}
                        log.info("[TOOL CALL] %s(%s)", fn.name, args)
                        query = args.get("query", "")
                        if query:
                            sql_queries.append(query.strip())
                    if hasattr(part, "function_response") and part.function_response:
                        fr = part.function_response
                        resp = dict(fr.response) if fr.response else {}
                        row_count = resp.get("row_count", "?")
                        error = resp.get("error")
                        if error:
                            log.warning("[TOOL RESULT] error: %s", error)
                        else:
                            log.info("[TOOL RESULT] %s rows returned", row_count)

            if event.is_final_response():
                text = _extract_text(event)
                if text:
                    final_response = text
                    log.info("AGENT: %s", text[:200] + ("..." if len(text) > 200 else ""))
    except Exception as e:
        log.error("Agent error: %s", e)
        final_response = f"Error: {e}"

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": final_response or "No response received."})

    # Build SQL accordion content: one block per query (for retries too)
    sql_accordion_content = ""
    if sql_queries:
        blocks = []
        for i, q in enumerate(sql_queries, 1):
            label = f"SQL Query {i}" if len(sql_queries) > 1 else "Generated SQL"
            blocks.append(f"-- {label}\n{q}")
        sql_accordion_content = "\n\n".join(blocks)

    return history, "", sql_accordion_content, gr.Accordion(visible=bool(sql_queries))


EXAMPLE_QUERIES = [
    "Show all employees in the Engineering department",
    "Who are the top 5 highest paid employees?",
    "How many employees are in each department?",
    "Which projects are currently active?",
    "What is the total sales amount per region?",
    "Show employees with no project assignments",
]

CSS = """
#send-btn { min-width: 80px; }
.example-btn { font-size: 0.82rem !important; }
"""

with gr.Blocks(title="Text-to-SQL Agent") as demo:

    session_id_state = gr.State(lambda: str(uuid.uuid4()))

    gr.Markdown(
        """
        # Text-to-SQL Agent
        **Model:** Azure OpenAI (gpt-5.1) &nbsp;|&nbsp; **DB:** PostgreSQL

        Ask questions in plain English — the agent writes and runs the SQL for you.
        """
    )

    chatbot = gr.Chatbot(
        label="Conversation",
        height=450,
    )

    # SQL expander — hidden until a query is generated
    with gr.Accordion("🔍 Generated SQL Queries", open=True, visible=False) as sql_accordion:
        sql_code = gr.Code(language="sql", label="", interactive=False)

    with gr.Row():
        txt = gr.Textbox(
            placeholder="Ask something about the data…",
            show_label=False,
            scale=9,
        )
        btn = gr.Button("Send", variant="primary", scale=1, elem_id="send-btn")

    gr.Markdown("**Try these:**")
    with gr.Row(equal_height=True):
        for q in EXAMPLE_QUERIES[:3]:
            gr.Button(q, elem_classes="example-btn").click(
                fn=lambda msg=q, h=[], s="": chat(msg, h, s),
                inputs=[gr.State(q), chatbot, session_id_state],
                outputs=[chatbot, txt, sql_code, sql_accordion],
            )
    with gr.Row(equal_height=True):
        for q in EXAMPLE_QUERIES[3:]:
            gr.Button(q, elem_classes="example-btn").click(
                fn=lambda msg=q, h=[], s="": chat(msg, h, s),
                inputs=[gr.State(q), chatbot, session_id_state],
                outputs=[chatbot, txt, sql_code, sql_accordion],
            )

    btn.click(chat, inputs=[txt, chatbot, session_id_state], outputs=[chatbot, txt, sql_code, sql_accordion])
    txt.submit(chat, inputs=[txt, chatbot, session_id_state], outputs=[chatbot, txt, sql_code, sql_accordion])

    gr.Markdown(
        "<small>Tables: departments · employees · projects · assignments · sales</small>"
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True,
                theme=gr.themes.Soft(), css=CSS)
