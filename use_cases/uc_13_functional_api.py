"""Use Case 13: Functional API — @entrypoint and @task.

Demonstrates:
- @entrypoint as workflow entry (alternative to StateGraph)
- @task for discrete units of work with checkpointing
- Regular Python control flow (loops, conditionals) inside entrypoint
- Persistence with checkpointer
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task


# --- Tasks (discrete units of work) ---

@task
def fetch_data(url: str) -> str:
    """Simulate fetching data from a URL."""
    return f"data_from:{url}"


@task
def transform(data: str) -> str:
    """Transform the data."""
    return data.upper()


@task
def validate(data: str) -> dict:
    """Validate the transformed data."""
    return {"valid": len(data) > 5, "data": data}


# --- Entrypoint (workflow) ---

checkpointer = InMemorySaver()


@entrypoint(checkpointer=checkpointer)
def etl_pipeline(urls: list[str]) -> list[dict]:
    """ETL pipeline using functional API with regular Python control flow."""
    results = []
    for url in urls:
        raw = fetch_data(url).result()
        transformed = transform(raw).result()
        validated = validate(transformed).result()
        if validated["valid"]:
            results.append(validated)
    return results


# --- Simple entrypoint without tasks ---

@entrypoint(checkpointer=checkpointer)
def simple_workflow(x: int) -> int:
    """Simple workflow — just a function with persistence."""
    return x * 2 + 1
