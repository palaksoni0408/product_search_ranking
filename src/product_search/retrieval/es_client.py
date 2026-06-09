"""Elasticsearch connection lifecycle, health checking, indexing, and raw search.

Wraps elasticsearch-py v8.  All transport errors are caught and re-raised as
UpstreamError so callers never need to import elasticsearch exceptions.
"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from elasticsearch import Elasticsearch, TransportError
from elasticsearch.helpers import bulk as es_bulk

from product_search.api.errors import UpstreamError
from product_search.logging_setup import get_logger
from product_search.metrics import ES_ERRORS

logger = get_logger(__name__)

_MAX_RETRIES = 2
_RETRY_DELAY_S = 0.05


def _retry(fn, *args, **kwargs) -> Any:
    """Run fn up to _MAX_RETRIES+1 times on TransportError."""
    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except TransportError as exc:
            last_exc = exc
            ES_ERRORS.inc()
            logger.warning("es_transport_error", attempt=attempt, error=str(exc))
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_DELAY_S)
    raise UpstreamError(f"Elasticsearch unavailable: {last_exc}") from last_exc


class ESClient:
    """Thin wrapper around Elasticsearch with retry and error translation."""

    def __init__(
        self,
        host: str,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        # max_retries=0: disable elastic-transport's own retry+backoff loop;
        # application-level retry is handled by _retry() in this module.
        kwargs: dict = dict(
            hosts=[host],
            request_timeout=10,
            max_retries=0,
            retry_on_timeout=False,
        )
        if username and password:
            kwargs["basic_auth"] = (username, password)

        self._es = Elasticsearch(**kwargs)
        parsed = urlparse(host)
        self._host = host
        self._es_host = parsed.hostname or "localhost"
        self._es_port = parsed.port or 9200

    def _tcp_reachable(self) -> bool:
        """TCP probe: returns False in <600 ms when ES port is closed.

        Windows takes ~2 s per TCP connect attempt to a closed port, so we
        use a short socket timeout rather than waiting for a full connection
        refusal cycle through the elasticsearch-py retry stack.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        try:
            sock.connect((self._es_host, self._es_port))
            return True
        except OSError:
            return False
        finally:
            sock.close()

    # ── Health ────────────────────────────────────────────────────────────────

    def health(self) -> str:
        """Return cluster status string: 'green', 'yellow', 'red', or 'unavailable'."""
        if not self._tcp_reachable():
            return "unavailable"
        try:
            resp = self._es.cluster.health(timeout="1s", request_timeout=2.0)
            return resp["status"]
        except Exception as exc:
            logger.warning("es_health_failed", error=str(exc))
            return "unavailable"

    # ── Index management ──────────────────────────────────────────────────────

    def create_index(self, index_name: str, mapping_path: Path) -> None:
        """Create an index from a JSON mapping file; no-op if it already exists."""
        if self._es.indices.exists(index=index_name):
            logger.info("index_exists", index=index_name)
            return

        with open(mapping_path) as f:
            mapping = json.load(f)

        _retry(
            self._es.indices.create,
            index=index_name,
            body=mapping,
        )
        logger.info("index_created", index=index_name)

    def index_exists(self, index_name: str) -> bool:
        return bool(self._es.indices.exists(index=index_name))

    def refresh(self, index_name: str) -> None:
        self._es.indices.refresh(index=index_name)

    def set_refresh_interval(self, index_name: str, interval: str) -> None:
        self._es.indices.put_settings(
            index=index_name, body={"index": {"refresh_interval": interval}}
        )

    def swap_alias(self, alias: str, new_index: str) -> None:
        """Point the alias to new_index, removing any previous target."""
        actions: list[dict] = []
        if self._es.indices.exists_alias(name=alias):
            old_indices = list(self._es.indices.get_alias(name=alias).keys())
            for idx in old_indices:
                actions.append({"remove": {"index": idx, "alias": alias}})
        actions.append({"add": {"index": new_index, "alias": alias}})
        self._es.indices.update_aliases(body={"actions": actions})
        logger.info("alias_swapped", alias=alias, new_index=new_index)

    def doc_count(self, index_name: str) -> int:
        resp = self._es.count(index=index_name)
        return int(resp["count"])

    # ── Bulk indexing ─────────────────────────────────────────────────────────

    def bulk_index(
        self,
        index_name: str,
        documents: list[dict],
        id_field: str = "product_id",
        chunk_size: int = 500,
        refresh: bool = False,
    ) -> tuple[int, int]:
        """Bulk-upsert documents into index_name.

        Returns (success_count, error_count).
        """
        def _actions():
            for doc in documents:
                yield {
                    "_index": index_name,
                    "_id": doc[id_field],
                    "_source": doc,
                }

        success, errors = es_bulk(
            self._es,
            _actions(),
            chunk_size=chunk_size,
            raise_on_error=False,
            refresh="wait_for" if refresh else "false",
        )
        if errors:
            logger.warning("bulk_index_errors", count=len(errors))
        logger.info("bulk_index_done", index=index_name, success=success, errors=len(errors))
        return success, len(errors)

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, index_name: str, body: dict[str, Any]) -> dict[str, Any]:
        """Execute a search and return the raw response dict."""
        if not self._tcp_reachable():
            raise UpstreamError("Elasticsearch unavailable: connection refused")
        return _retry(self._es.search, index=index_name, body=body)
