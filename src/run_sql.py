"""Load the outputs into DuckDB and run sql/queries.sql."""
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    sites = pd.read_csv(ROOT / "outputs/mine_sites.csv"); sources = pd.read_csv(ROOT / "outputs/heat_sources.csv")
    cols = [c for c in sites if c.startswith("heat_")]
    heat_long = sites.melt(["site", "country"], cols, "year", "heat"); heat_long["year"] = heat_long.year.str[5:].astype(int)
    con = duckdb.connect()
    for name, df in {"sites": sites, "sources": sources, "heat_long": heat_long}.items():
        con.register(name, df)
    lines = [l for l in (ROOT / "sql/queries.sql").read_text().splitlines() if not l.startswith("--")]
    for q in "\n".join(lines).split(";"):
        if q.strip():
            print(con.execute(q).df().to_string(index=False), "\n")

if __name__ == "__main__":
    main()
