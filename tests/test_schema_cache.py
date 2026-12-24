"""Tests for the last-known-good schema cache and its circuit breaker."""

import asyncio

import pytest

from api_agent.config import settings
from api_agent.context import RequestContext
from api_agent.recipe import runner
from api_agent.schema_cache import SchemaCache, schema_cache_key


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Loader:
    """Scripted schema loader: each call pops the next result (a tuple, an exception, or 'slow')."""

    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls = 0

    async def __call__(self) -> tuple[str, str]:
        self.calls += 1
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        if result == "slow":
            await asyncio.sleep(1)
            return '{"late": true}', "https://late.example"
        return result


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def cache(clock: FakeClock) -> SchemaCache:
    return SchemaCache(clock=clock)


GOOD = ('{"openapi": "3.0.0"}', "https://api.example")
KEY = schema_cache_key("rest", "https://api.example/openapi.json", {"Authorization": "Bearer a"})


@pytest.mark.asyncio
async def test_live_schema_is_returned_and_kept(cache: SchemaCache) -> None:
    loader = Loader(GOOD, ("", ""))
    assert await cache.load(KEY, loader) == GOOD
    assert await cache.load(KEY, loader) == GOOD  # second load fails, the kept copy is served
    assert loader.calls == 2


@pytest.mark.asyncio
async def test_exception_falls_back_to_last_good(cache: SchemaCache) -> None:
    loader = Loader(GOOD, ConnectionError("down"))
    await cache.load(KEY, loader)
    assert await cache.load(KEY, loader) == GOOD


@pytest.mark.asyncio
async def test_timeout_falls_back_to_last_good(
    cache: SchemaCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "SCHEMA_FETCH_TIMEOUT_SECONDS", 0.05)
    loader = Loader(GOOD, "slow")
    await cache.load(KEY, loader)
    assert await cache.load(KEY, loader) == GOOD


@pytest.mark.asyncio
async def test_failure_without_cached_copy_returns_empty(cache: SchemaCache) -> None:
    assert await cache.load(KEY, Loader(("", ""))) == ("", "")


@pytest.mark.asyncio
async def test_stale_copy_expires(cache: SchemaCache, clock: FakeClock) -> None:
    loader = Loader(GOOD, ("", ""))
    await cache.load(KEY, loader)
    clock.now += settings.SCHEMA_STALE_MAX_AGE_SECONDS + 1
    assert await cache.load(KEY, loader) == ("", "")


@pytest.mark.asyncio
async def test_circuit_opens_then_retries_after_cooldown(
    cache: SchemaCache, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "SCHEMA_FAILURE_THRESHOLD", 2)
    monkeypatch.setattr(settings, "SCHEMA_CIRCUIT_COOLDOWN_SECONDS", 30)
    loader = Loader(GOOD, ("", ""), ConnectionError("down"), GOOD)
    await cache.load(KEY, loader)  # good
    await cache.load(KEY, loader)  # failure 1
    await cache.load(KEY, loader)  # failure 2: circuit opens
    assert loader.calls == 3

    clock.now += 10
    assert await cache.load(KEY, loader) == GOOD  # served from cache, no live call
    assert loader.calls == 3

    clock.now += 25  # cooldown over
    assert await cache.load(KEY, loader) == GOOD
    assert loader.calls == 4  # live call made again and it succeeded


@pytest.mark.asyncio
async def test_success_resets_failure_count(
    cache: SchemaCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "SCHEMA_FAILURE_THRESHOLD", 2)
    loader = Loader(GOOD, ("", ""), GOOD, ("", ""), GOOD)
    for _ in range(5):
        await cache.load(KEY, loader)
    assert loader.calls == 5  # never two failures in a row, so the circuit never opened


@pytest.mark.asyncio
async def test_different_credentials_never_share_a_schema(cache: SchemaCache) -> None:
    key_a = schema_cache_key(
        "rest", "https://api.example/openapi.json", {"Authorization": "Bearer a"}
    )
    key_b = schema_cache_key(
        "rest", "https://api.example/openapi.json", {"Authorization": "Bearer b"}
    )
    assert key_a != key_b
    await cache.load(key_a, Loader(GOOD))
    assert await cache.load(key_b, Loader(("", ""))) == ("", "")


def test_key_does_not_contain_credentials() -> None:
    key = schema_cache_key("rest", "https://api.example", {"Authorization": "Bearer secret-token"})
    assert "secret-token" not in key


@pytest.mark.asyncio
async def test_disabled_cache_passes_through(
    cache: SchemaCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "SCHEMA_CACHE_ENABLED", False)
    loader = Loader(GOOD, ("", ""))
    await cache.load(KEY, loader)
    assert await cache.load(KEY, loader) == ("", "")


@pytest.mark.asyncio
async def test_oldest_entry_is_evicted(cache: SchemaCache, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "SCHEMA_CACHE_MAX_ENTRIES", 2)
    keys = [schema_cache_key("rest", f"https://api{i}.example", {}) for i in range(3)]
    for k in keys:
        await cache.load(k, Loader(GOOD))
    assert await cache.load(keys[0], Loader(("", ""))) == ("", "")  # evicted
    assert await cache.load(keys[2], Loader(("", ""))) == GOOD


@pytest.mark.asyncio
async def test_load_schema_and_base_url_uses_last_good_rest_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = [("ctx", "https://spec.example", '{"openapi": "3.0.0"}'), ("", "", "")]

    async def fake_fetch(url, headers):
        return results.pop(0)

    monkeypatch.setattr(runner, "fetch_schema_context", fake_fetch)
    ctx = RequestContext(
        target_url="https://spec.example/openapi.json",
        target_headers={"Authorization": "Bearer a"},
        api_type="rest",
        base_url=None,
        include_result=False,
        allow_unsafe_paths=(),
        poll_paths=(),
    )
    first = await runner.load_schema_and_base_url(ctx)
    second = await runner.load_schema_and_base_url(ctx)
    assert first == ('{"openapi": "3.0.0"}', "https://spec.example")
    assert second == first
