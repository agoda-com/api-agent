"""Shared pytest setup."""

import os

import pytest

os.environ.setdefault("OPENAI_API_KEY", "test")


@pytest.fixture(autouse=True)
def _clear_schema_cache():
    """The schema cache is process-wide: start every test with an empty one."""
    from api_agent.schema_cache import SCHEMA_CACHE

    SCHEMA_CACHE.clear()
    yield
    SCHEMA_CACHE.clear()
