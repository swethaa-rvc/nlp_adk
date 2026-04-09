"""
agent/tools.py

Defines run_sql() — the single tool the agent uses.
Google ADK wraps this as a FunctionTool and passes it to Gemini,
which decides when to call it based on the function's docstring and type hints.
"""

import logging
import os
import psycopg2
import psycopg2.extras
from google.adk.tools import FunctionTool

log = logging.getLogger("nlp-agent")


def _get_connection():
    """Create and return a psycopg2 connection using env vars."""
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5432)),
        dbname=os.getenv("DB_NAME", "company_db"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", ""),
    )


def fetch_schema() -> str:
    """
    Query information_schema to build a human-readable schema description
    of all user tables and their columns. Returns a formatted string.
    """
    query = """
        SELECT
            c.table_schema,
            c.table_name,
            c.column_name,
            c.data_type,
            c.is_nullable,
            tc.constraint_type
        FROM information_schema.columns c
        LEFT JOIN information_schema.key_column_usage kcu
            ON c.table_name = kcu.table_name
            AND c.column_name = kcu.column_name
            AND c.table_schema = kcu.table_schema
        LEFT JOIN information_schema.table_constraints tc
            ON kcu.constraint_name = tc.constraint_name
            AND kcu.table_schema = tc.table_schema
            AND tc.constraint_type = 'PRIMARY KEY'
        WHERE c.table_schema NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY c.table_schema, c.table_name, c.ordinal_position;
    """
    conn = _get_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute(query)
    rows = cur.fetchall()
    cur.close()
    conn.close()

    # Group columns by schema.table
    tables: dict[str, list[str]] = {}
    for row in rows:
        schema = row["table_schema"]
        table = row["table_name"]
        col = row["column_name"]
        dtype = row["data_type"]
        pk = " PK" if row["constraint_type"] == "PRIMARY KEY" else ""
        nullable = "" if row["is_nullable"] == "YES" else " NOT NULL"
        key = f"{schema}.{table}" if schema != "public" else table
        tables.setdefault(key, []).append(f"{col} ({dtype}{pk}{nullable})")

    lines = []
    for table, cols in tables.items():
        lines.append(f"- {table}({', '.join(cols)})")

    return "\n".join(lines)


def run_sql(query: str) -> dict:
    """
    Execute a SQL SELECT query on the PostgreSQL database and return
    the results as a list of rows. Only SELECT statements are allowed.

    Args:
        query: A valid PostgreSQL SELECT statement to execute.

    Returns:
        A dict with:
          - "columns": list of column names
          - "rows": list of row dicts (column -> value)
          - "row_count": number of rows returned
          - "error": error message string (only present if execution failed)
    """
    # Safety: block non-SELECT statements
    normalized = query.strip().upper()
    if not normalized.startswith("SELECT"):
        log.warning("[SQL BLOCKED] %s", query[:80])
        return {"error": "Only SELECT statements are allowed. Received: " + query[:80]}

    log.info("[SQL QUERY]\n%s", query.strip())
    try:
        conn = _get_connection()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(query)
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description] if cur.description else []
        cur.close()
        conn.close()
        log.info("[SQL] returned %d rows, columns: %s", len(rows), columns)

        # Convert RealDictRow to plain dict for JSON serialisation
        plain_rows = [dict(row) for row in rows]

        # Stringify any non-serialisable types (dates, decimals, etc.)
        for row in plain_rows:
            for k, v in row.items():
                if v is not None and not isinstance(v, (str, int, float, bool)):
                    row[k] = str(v)

        return {
            "columns": columns,
            "rows": plain_rows,
            "row_count": len(plain_rows),
        }

    except psycopg2.Error as e:
        msg = f"PostgreSQL error: {e.pgerror or str(e)}"
        log.error("[SQL ERROR] %s", msg)
        return {
            "error": msg,
            "failed_query": query.strip(),
            "hint": "Re-check the schema and column names, then call run_sql again with a corrected query.",
        }
    except Exception as e:
        log.error("[SQL ERROR] %s", e)
        return {
            "error": str(e),
            "failed_query": query.strip(),
            "hint": "Re-check the schema and column names, then call run_sql again with a corrected query.",
        }


# Wrap the plain function as an ADK FunctionTool.
# ADK reads the docstring + type hints to generate the Gemini tool schema.
sql_tool = FunctionTool(run_sql)