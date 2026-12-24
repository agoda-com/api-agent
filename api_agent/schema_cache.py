"""Last-known-good schema cache with stale fallback and a per-API circuit breaker.

Tool listing loads the downstream schema on every request. When the downstream API is briefly down or slow, that
load fails and the whole tool listing fails with it. This module keeps the last schema that loaded successfully and
serves it when a live load fails, and stops calling an API that keeps failing for a short cooldown.

Entries are keyed by API type, target URL and a hash of the request headers, so callers with different credentials
never share a cached schema. The cache is per process and in memory.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from .config import settings
from .recipe.identity import sha256_hex

logger = logging.getLogger(__name__)

SchemaLoader = Callable[[], Awaitable[tuple[str, str]]]


@dataclass
class _Entry:
    raw_schema: str = ""
    base_url: str = ""
    loaded_at: float = 0.0
    failures: int = 0
    open_until: float = 0.0


def schema_cache_key(api_type: str, target_url: str, headers: Mapping[str, str] | None) -> str:
    """Cache key: API type + target URL + hash of the headers (credentials are never stored in clear)."""
    header_part = "\n".join(f"{k.lower()}:{v}" for k, v in sorted((headers or {}).items()))
    return f"{api_type}|{target_url}|{sha256_hex(header_part)}"


class SchemaCache:
    """Serve the live schema when it loads, the last good one when it does not."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()

    def clear(self) -> None:
        self._entries.clear()

    async def load(self, key: str, loader: SchemaLoader) -> tuple[str, str]:
        """Return (raw_schema, base_url) from `loader`, or the cached copy if the load fails.

        A load fails when it raises, times out, or returns an empty schema. Returns ("", "") when the load fails
        and there is no usable cached copy, which keeps the existing "failed to load schema" behaviour.
        """
        if not settings.SCHEMA_CACHE_ENABLED:
            return await loader()

        now = self._clock()
        entry = self._entries.get(key)
        if entry is not None and entry.open_until > now:
            logger.warning("Schema load skipped (circuit open) for %s", _redact(key))
            return self._stale(entry, now)

        try:
            raw_schema, base_url = await asyncio.wait_for(
                loader(), timeout=settings.SCHEMA_FETCH_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            logger.warning("Schema load timed out for %s", _redact(key))
            raw_schema, base_url = "", ""
        except Exception:
            logger.exception("Schema load failed for %s", _redact(key))
            raw_schema, base_url = "", ""

        if raw_schema:
            self._store(key, raw_schema, base_url)
            return raw_schema, base_url

        entry = self._entries.setdefault(key, _Entry())
        entry.failures += 1
        if entry.failures >= settings.SCHEMA_FAILURE_THRESHOLD:
            entry.open_until = self._clock() + settings.SCHEMA_CIRCUIT_COOLDOWN_SECONDS
            logger.warning(
                "Schema circuit opened for %s after %d failures", _redact(key), entry.failures
            )
        return self._stale(entry, self._clock())

    def _store(self, key: str, raw_schema: str, base_url: str) -> None:
        self._entries[key] = _Entry(
            raw_schema=raw_schema, base_url=base_url, loaded_at=self._clock()
        )
        self._entries.move_to_end(key)
        while len(self._entries) > settings.SCHEMA_CACHE_MAX_ENTRIES:
            self._entries.popitem(last=False)

    def _stale(self, entry: _Entry, now: float) -> tuple[str, str]:
        if entry.raw_schema and now - entry.loaded_at <= settings.SCHEMA_STALE_MAX_AGE_SECONDS:
            logger.info("Serving cached schema (%.0f s old)", now - entry.loaded_at)
            return entry.raw_schema, entry.base_url
        return "", ""


def _redact(key: str) -> str:
    """Log the API type and URL, never the header hash."""
    return key.rsplit("|", 1)[0]


SCHEMA_CACHE = SchemaCache()
