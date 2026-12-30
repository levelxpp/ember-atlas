"""Answer plain-English questions about the atlas by letting Claude write read-only SQL.

The model never touches the files. It proposes one SELECT, `run_sql` checks it, DuckDB runs it with file access
switched off, and errors go back to the model, which may correct itself up to three times.
"""
import json
import re
from pathlib import Path
import duckdb
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs"
MODEL = "claude-sonnet-5-6"
BLOCKED = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|copy|install|load|pragma|set|export|import|call|read_\w+|glob|sniff_csv)\b", re.I)
SCHEMA = """Table atlas, one row per coal mine site:
site INT, place TEXT (nearest town), country TEXT, lat, lon, area_km2, p_hot_2021_23 (model probability, 0-1),
slope_per_year (change in detections a year, NULL if under 6 hot years), q (false discovery rate of that trend),
heat_2012 ... heat_2023 INT (VIIRS satellite detections of persistent heat that year; plants excluded)."""
SYSTEM = f"""You answer questions about satellite heat at coal mines. Use the run_sql tool; never state a number it did not return.
{SCHEMA}
"Heat" is not proof of a fire: say heat, not fire. A trend is clear only when q < 0.1. Give a short plain answer and name the site and country."""
TOOL = {"name": "run_sql", "description": "Run one DuckDB SELECT on the table atlas. Returns at most 50 rows.",
        "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}


def connect():
    con = duckdb.connect(); frame = pd.read_csv(OUT / "atlas.csv"); con.register("frame", frame)
    con.execute("CREATE TABLE atlas AS SELECT * FROM frame"); con.unregister("frame")
    con.execute("SET enable_external_access = false"); con.execute("SET lock_configuration = true")
    return con


def run_sql(con, sql):
    sql = sql.strip().rstrip(";")
    if ";" in sql or not re.match(r"(select|with)\b", sql, re.I) or BLOCKED.search(sql):
        raise ValueError("Only a single read-only SELECT is allowed.")
    return json.loads(con.execute(f"SELECT * FROM ({sql}) LIMIT 50").df().to_json(orient="records"))


def ask(question, client, con=None, max_tries=4):
    """`client` is an anthropic.Anthropic(), or anything with the same messages.create."""
    con = con or connect(); messages = [{"role": "user", "content": question}]; queries = []
    for _ in range(max_tries):
        reply = client.messages.create(model=MODEL, max_tokens=800, system=SYSTEM, tools=[TOOL], messages=messages)
        calls = [b for b in reply.content if b.type == "tool_use"]
        if not calls:
            return {"answer": "".join(b.text for b in reply.content if b.type == "text"), "sql": queries}
        messages.append({"role": "assistant", "content": reply.content}); results = []
        for c in calls:
            queries.append(c.input.get("sql", ""))
            try:
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(run_sql(con, queries[-1]))})
            except Exception as e:
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": str(e)[:500], "is_error": True})
        messages.append({"role": "user", "content": results})
    return {"answer": "I could not answer that from the atlas.", "sql": queries}
