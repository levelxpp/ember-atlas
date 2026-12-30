"""Serve the dashboard and a small JSON API:  uvicorn api:app --app-dir src"""
import json
import os
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import assistant

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="Ember Atlas", version="1.0")
atlas = pd.read_csv(ROOT / "outputs/atlas.csv")
HEAT = [c for c in atlas if c.startswith("heat_")]
records = lambda df: json.loads(df.to_json(orient="records"))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=400)


@app.get("/api/sites")
def sites(country: str | None = None, min_probability: float = Query(0, ge=0, le=1), limit: int = Query(50, ge=1, le=500)):
    d = atlas[atlas.p_hot_2021_23 >= min_probability]
    if country:
        d = d[d.country.str.lower() == country.lower()]
    return records(d.sort_values("heat_2023", ascending=False).head(limit))


@app.get("/api/sites/{site}")
def one_site(site: int):
    d = atlas[atlas.site == site]
    if d.empty:
        raise HTTPException(404, "No such site")
    r = records(d.drop(columns=HEAT))[0]; r["heat"] = {c[5:]: int(d.iloc[0][c]) for c in HEAT}
    return r


@app.get("/api/countries")
def countries():
    hot = atlas.assign(hot=atlas[HEAT[-3:]].sum(axis=1) > 0)
    return records(hot.groupby("country").agg(sites=("site", "size"), hot=("hot", "sum"), heat_2023=("heat_2023", "sum")).reset_index().sort_values("heat_2023", ascending=False))


@app.post("/api/ask")
def ask(q: Question):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(503, "Set ANTHROPIC_API_KEY on the server to use questions.")
    import anthropic
    return assistant.ask(q.question, anthropic.Anthropic())


app.mount("/", StaticFiles(directory=ROOT / "docs", html=True), name="dashboard")
