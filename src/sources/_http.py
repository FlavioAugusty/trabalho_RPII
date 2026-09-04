"""
Esqueleto HTTP compartilhado pelos 3 clientes de fonte (ipca, compras_api,
pncp): retry com backoff exponencial em 429/5xx e uma pausa conservadora
entre chamadas, ja que nenhuma das APIs expoe headers de rate-limit
documentados.
"""
from __future__ import annotations

import time
from typing import Any

import requests

from config import DEFAULT_TIMEOUT_SECONDS, MAX_RETRIES, RETRY_BACKOFF_SECONDS, REQUEST_SLEEP_SECONDS

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    """GET com retry/backoff. Levanta requests.HTTPError se todas as tentativas falharem."""
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT_SECONDS)
            if resp.status_code in RETRYABLE_STATUS:
                raise requests.HTTPError(f"{resp.status_code} em {resp.url}", response=resp)
            resp.raise_for_status()
            time.sleep(REQUEST_SLEEP_SECONDS)
            return resp.json()
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF_SECONDS * (2 ** attempt))
    assert last_exc is not None
    raise last_exc


def get_text(url: str, params: dict[str, Any] | None = None) -> str:
    """GET que retorna corpo como texto (usado pelo endpoint CSV do IPCA)."""
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=DEFAULT_TIMEOUT_SECONDS)
            if resp.status_code in RETRYABLE_STATUS:
                raise requests.HTTPError(f"{resp.status_code} em {resp.url}", response=resp)
            resp.raise_for_status()
            return resp.text
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF_SECONDS * (2 ** attempt))
    assert last_exc is not None
    raise last_exc
