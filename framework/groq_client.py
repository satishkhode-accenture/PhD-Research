"""A small Groq client with the same shape as the Anthropic client the agents expect.

Groq serves open models behind an OpenAI-compatible HTTP API. Agents in this repo call
`client.messages.create(model=, max_tokens=, messages=[{"role": "user", "content": ...}])` and read
`response.content[0].text`; `GroqClient` offers exactly that, so nothing else has to change.

    client = GroqClient()                        # key from GROQ_API_KEY, else a .env file
    client.messages.create(model="openai/gpt-oss-20b", max_tokens=64,
                           messages=[{"role": "user", "content": "..."}])

Behaviour a long experiment needs:
  * temperature 0, so a repeated prompt gives the same answer;
  * a response cache on disk (JSON lines, keyed by model, token cap and prompt), so an
    interrupted run resumes without paying for the same call twice;
  * retry with backoff on 429 and 5xx (honouring Retry-After) and on network errors;
  * a running count of calls, cache hits and tokens.

The key is read only from the environment or a `.env` file, is never written to the cache or
any log, and never appears in an exception message. No third-party package is needed.
"""
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, Optional

BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
KEY_NAME = "GROQ_API_KEY"


class GroqError(RuntimeError):
    """A failed call. The message never contains the key."""


def load_key(env_file: str = ".env") -> Optional[str]:
    key = os.environ.get(KEY_NAME)
    if key:
        return key.strip()
    try:
        with open(env_file, encoding="utf-8") as f:
            for line in f:
                name, _, value = line.strip().partition("=")
                if name.strip() == KEY_NAME and value.strip():
                    return value.strip().strip("'\"")
    except OSError:
        pass
    return None


class _Block:
    def __init__(self, text: str):
        self.text = text


class _Response:
    def __init__(self, text: str):
        self.content = [_Block(text)]


def _parse_duration(text: str) -> Optional[float]:
    m = re.search(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", text)
    if not m or not any(m.groups()):
        return None
    h, mi, sec = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + sec


def _daily_limit_wait(err) -> Optional[float]:
    """Seconds to wait when a 429 is the per-day request cap, else None. Padded by a minute."""
    try:
        body = err.read().decode("utf-8", "replace")
    except Exception:
        return None
    if "per day" not in body and "(RPD)" not in body and "(TPD)" not in body:
        return None
    wait = _parse_duration(body)
    return (wait if wait is not None else 3600.0) + 60.0


class GroqClient:
    def __init__(self, api_key: Optional[str] = None, cache_path: Optional[str] = None,
                 base_url: str = BASE_URL, timeout: float = 60.0, max_retries: int = 6,
                 min_interval: float = 0.0, opener: Optional[Callable] = None,
                 sleep: Callable[[float], None] = time.sleep, wait_daily: bool = False):
        self._key = api_key or load_key()
        if not self._key:
            raise GroqError(f"{KEY_NAME} is not set (environment variable or .env file)")
        self._url, self._timeout, self._retries = base_url, timeout, max_retries
        self._min_interval, self._last = min_interval, 0.0
        self._open = opener or urllib.request.urlopen
        self._sleep = sleep
        self._wait_daily = wait_daily
        self.daily_waits = 0
        self.messages = self
        self.calls = self.cache_hits = self.retries = 0
        self.prompt_tokens = self.completion_tokens = 0
        self._cache: Dict[str, str] = {}
        self._cache_path = cache_path
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        self._cache[d["k"]] = d["t"]
                    except (ValueError, KeyError):
                        continue

    @staticmethod
    def _cache_key(model: str, max_tokens: int, prompt: str) -> str:
        return hashlib.sha256(json.dumps([model, max_tokens, prompt]).encode()).hexdigest()

    def create(self, model: str, max_tokens: int, messages: list, **_) -> _Response:
        prompt = messages[0]["content"]
        key = self._cache_key(model, max_tokens, prompt)
        if key in self._cache:
            self.cache_hits += 1
            return _Response(self._cache[key])
        body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 0,
                           "messages": messages}).encode()
        text = self._post(body)
        self._cache[key] = text
        if self._cache_path:
            with open(self._cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "t": text}) + "\n")
        return _Response(text)

    def _post(self, body: bytes) -> str:
        last = "no attempt"
        attempt = -1
        while attempt < self._retries:
            attempt += 1
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            req = urllib.request.Request(self._url, data=body, method="POST", headers={
                "Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                "User-Agent": "verified-evolution-research"})
            delay = min(2.0 ** attempt, 30.0)
            try:
                with self._open(req, timeout=self._timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.calls += 1
                usage = data.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens", 0))
                self.completion_tokens += int(usage.get("completion_tokens", 0))
                return (data["choices"][0]["message"].get("content") or "").strip()
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code not in (429, 500, 502, 503, 504):
                    raise GroqError(f"request failed: {last}") from None
                if e.code == 429 and self._wait_daily:
                    wait = _daily_limit_wait(e)
                    if wait is not None:
                        # a per-day cap: wait for the reset; this is not a failed attempt
                        self.daily_waits += 1
                        attempt -= 1
                        self._sleep(wait)
                        continue
                ra = e.headers.get("Retry-After") if e.headers else None
                try:
                    delay = max(delay, float(ra))
                except (TypeError, ValueError):
                    pass
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = type(e).__name__
            except (KeyError, IndexError, ValueError):
                raise GroqError("unexpected response shape") from None
            self.retries += 1
            self._sleep(delay)
        raise GroqError(f"gave up after {self._retries + 1} attempts (last: {last})")
