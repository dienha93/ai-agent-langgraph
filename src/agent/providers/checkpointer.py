"""Checkpointer implementations for LangGraph state persistence."""

from __future__ import annotations

from agent.core.interfaces import CheckpointerProvider

_DB_PATH = ".data/checkpoints.db"


class SqliteCheckpointer(CheckpointerProvider):
    """SQLite-backed persistent checkpointer."""

    def __init__(self, db_path: str = _DB_PATH):
        self._db_path = db_path

    def create(self):
        from pathlib import Path
        import sqlite3
        from langgraph.checkpoint.sqlite import SqliteSaver

        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        return SqliteSaver(conn)


class MemoryCheckpointer(CheckpointerProvider):
    """In-memory checkpointer (no persistence across restarts)."""

    def create(self):
        from langgraph.checkpoint.memory import InMemorySaver
        return InMemorySaver()


class PostgresCheckpointer(CheckpointerProvider):
    """PostgreSQL-backed checkpointer for distributed deployments."""

    def __init__(self, connection_string: str = ""):
        self._conn_str = connection_string

    def create(self):
        from langgraph.checkpoint.postgres import PostgresSaver
        return PostgresSaver.from_conn_string(self._conn_str)


# Registry
CHECKPOINTER_PROVIDERS: dict[str, type[CheckpointerProvider]] = {
    "sqlite": SqliteCheckpointer,
    "memory": MemoryCheckpointer,
    "postgres": PostgresCheckpointer,
}


def get_checkpointer(provider: str = "sqlite", **kwargs):
    """Create a checkpointer from config. Falls back to memory on failure."""
    cls = CHECKPOINTER_PROVIDERS.get(provider)
    if not cls:
        raise ValueError(f"Unsupported checkpointer '{provider}'. Supported: {', '.join(CHECKPOINTER_PROVIDERS.keys())}")
    try:
        return cls(**kwargs).create()
    except Exception:
        return MemoryCheckpointer().create()
