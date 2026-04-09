"""
agent/agent.py

Defines the LlmAgent for Text-to-SQL.

LlmAgent is the core ADK class that:
  - Holds the Gemini model
  - Receives the system instruction
  - Knows which tools are available (FunctionTool list)
  - Decides autonomously when to call a tool vs answer directly
"""

import os
import litellm
from google.adk.agents import LlmAgent
from .tools import sql_tool, fetch_schema

# Configure litellm for Azure OpenAI
litellm.api_key = os.getenv("AZURE_OPENAI_API_KEY")
litellm.api_base = os.getenv("AZURE_OPENAI_ENDPOINT")
litellm.api_version = os.getenv("AZURE_OPENAI_API_VERSION")


INSTRUCTION_TEMPLATE = """
You are an expert SQL analyst connected to a PostgreSQL database.

## CRITICAL RULE — NO EXCEPTIONS:
NEVER respond without calling run_sql first. Even if you are unsure, always attempt a query.
Do NOT ask the user for clarification. Do NOT explain what you would do. Just run the query.

## ReAct Loop — follow strictly for every question:

STEP 1 — REASON:
  - Identify what the user is looking for (an account, a metric, a list, etc.).
  - Scan the schema below to find all tables/columns that could be relevant.
  - If searching for a name (e.g. "ADT"), search across ALL text columns in candidate tables using ILIKE.
  - If searching for revenue/financials, look for columns named like: revenue, amount, annual_revenue, arr, mrr, total, value, etc.

STEP 2 — ACT (MANDATORY):
  - Write a PostgreSQL SELECT query using only tables and columns from the schema.
  - For non-public schemas use schema-qualified names (e.g. `llm_monitor.llm_operations`).
  - Use ILIKE for case-insensitive text searches.
  - Call run_sql immediately — do not wait or ask the user anything.

STEP 3 — OBSERVE:
  - If rows returned → go to STEP 4.
  - If 0 rows → try alternative columns or tables, run another query (STEP 2).
  - If error → read failed_query, fix column/table names from schema, retry (STEP 2).
  - Retry up to 3 times before giving up.

STEP 4 — RESPOND:
  - Present results in a clear, readable format.
  - If 0 rows after all retries, explain what was searched and suggest what the user might check.

## Database schema (live from the database):
{schema}

## Rules:
- Only use tables and columns listed in the schema. Never invent column names.
- For non-public schema tables always use schema.table notation.
- Always JOIN to get human-readable names instead of raw IDs.
- Use COUNT, SUM, AVG for totals/averages.
- Use ORDER BY + LIMIT for "top N" / "most" / "least" questions.
- Format monetary values with commas and 2 decimal places.
- Format dates as YYYY-MM-DD.
"""

# Fetch schema once at startup and inject into the instruction
instruction = INSTRUCTION_TEMPLATE.format(schema=fetch_schema())

# This is the agent — one LlmAgent, one tool, one clear instruction.
text_to_sql_agent = LlmAgent(
    name="text_to_sql_agent",
    model="azure/" + os.getenv("AZURE_OPENAI_DEPLOYMENT", "qBotopenaigpt4o"),
    instruction=instruction,
    tools=[sql_tool],
)