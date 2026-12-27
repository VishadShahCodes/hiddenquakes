"""One small HTTP helper with polite retries."""

import time
import urllib.error
import urllib.request

from .config import USER_AGENT


def fetch(url: str, body: bytes | None = None, timeout: float = 60, tries: int = 3) -> bytes:
    """Return the response body, or b"" when the server says there is no data."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return b"" if r.status == 204 else r.read()
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                return b""
            if e.code == 400 or attempt == tries - 1:
                raise
        except (OSError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    return b""
