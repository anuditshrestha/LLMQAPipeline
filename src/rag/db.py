"""Connect to Postgres and apply the SQL migrations. Run with: python -m rag.db"""
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from .config import MIGRATIONS, database_settings


def connect(**overrides: str | bool) -> psycopg.Connection:
    """Open a connection that can send and receive vectors. Needs a migrated database."""
    con = psycopg.connect(**(database_settings() | overrides), connect_timeout=5)
    try:
        register_vector(con)
    except Exception:
        con.close()
        raise
    return con


def migrate(folder: Path = MIGRATIONS, **overrides: str) -> list[str]:
    """Apply each new .sql file once, in name order. All or nothing. Returns the files applied."""
    applied = []
    with psycopg.connect(**(database_settings() | overrides), connect_timeout=5) as con:
        con.execute("SELECT pg_advisory_xact_lock(727001)")   # two migrations at once would clash
        con.execute("CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())")
        done = {name for (name,) in con.execute("SELECT name FROM schema_migrations")}
        for path in sorted(folder.glob("*.sql")):
            if path.name not in done:
                con.execute(path.read_text(encoding="utf-8"))
                con.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
                applied.append(path.name)
    return applied


if __name__ == "__main__":
    print("Applied: " + (", ".join(migrate()) or "nothing, already up to date"))
