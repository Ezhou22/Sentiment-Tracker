"""Rate-limited SEC EDGAR HTTP client.

SEC requires:
1. A User-Agent header identifying the requester (email is expected)
2. Max 10 requests/second

This client enforces both. Every HTTP call to sec.gov or data.sec.gov
MUST go through this client, never through raw requests.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)


class SECClient:
    """Rate-limited SEC client with token-bucket throttling.

    Thread-safe for single-process use only. For multiprocess ingest,
    run one instance per process and lower the rate proportionally.
    """

    def __init__(self, user_agent: str, requests_per_second: int = 8):
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC user agent must include an email address. "
                "Format: 'Your Name your.email@domain.com'"
            )
        self.user_agent = user_agent
        self.rps = requests_per_second
        self._call_times: deque[float] = deque(maxlen=requests_per_second)
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        })

    def _throttle(self) -> None:
        """Block until we're under the rate limit."""
        now = time.monotonic()
        if len(self._call_times) == self.rps:
            oldest = self._call_times[0]
            elapsed = now - oldest
            if elapsed < 1.0:
                sleep_for = 1.0 - elapsed
                time.sleep(sleep_for)
        self._call_times.append(time.monotonic())

    def get(self, url: str, timeout: int = 30, **kwargs: Any) -> requests.Response:
        """Rate-limited GET. Raises on non-2xx."""
        self._throttle()
        resp = self._session.get(url, timeout=timeout, **kwargs)
        resp.raise_for_status()
        return resp

    def get_json(self, url: str) -> dict:
        return self.get(url).json()

    def get_text(self, url: str) -> str:
        return self.get(url).text

    def download_to_file(self, url: str, dest: Path) -> None:
        """Download URL to dest. Idempotent: skips if file already exists."""
        if dest.exists() and dest.stat().st_size > 0:
            logger.debug("Skipping existing file: %s", dest)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._throttle()
        with self._session.get(url, timeout=60, stream=True) as resp:
            resp.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=64 * 1024):
                    if chunk:
                        f.write(chunk)
            tmp.rename(dest)
        logger.debug("Downloaded %s -> %s", url, dest)