"""The Groq client, the harness LLM agent and the harness A/B runner (no network)."""
import io
import json
import urllib.error

import pytest

import run_harness_llm
from framework.groq_client import GroqClient, GroqError, load_key
from framework.harness_benchmark import HTask, build_harness_benchmark
from framework.harness_llm import HarnessLLMAgent

SECRET = "gsk_test_secret_value"


class Resp:
    def __init__(self, text="hello", usage=(10, 2)):
        self._b = json.dumps({"choices": [{"message": {"content": text}}],
                              "usage": {"prompt_tokens": usage[0],
                                        "completion_tokens": usage[1]}}).encode()

    def read(self): return self._b
    def __enter__(self): return self
    def __exit__(self, *a): return False


def http_error(code, retry_after=None):
    hdrs = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("http://x", code, "err", hdrs, io.BytesIO(b""))


class Opener:
    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o


def client(*outcomes, **kw):
    op = Opener(*outcomes)
    sleeps = []
    return GroqClient(api_key=SECRET, opener=op, sleep=sleeps.append, **kw), op, sleeps


MSG = [{"role": "user", "content": "hi"}]


def test_a_call_returns_the_anthropic_shape_and_counts_tokens():
    c, op, _ = client(Resp("answer", (12, 3)))
    r = c.messages.create(model="m", max_tokens=8, messages=MSG)
    assert r.content[0].text == "answer"
    assert (c.calls, c.prompt_tokens, c.completion_tokens) == (1, 12, 3)
    body = json.loads(op.requests[0].data)
    assert body["temperature"] == 0 and body["model"] == "m" and body["max_tokens"] == 8
    assert op.requests[0].get_header("Authorization") == f"Bearer {SECRET}"


def test_a_repeated_prompt_is_served_from_the_cache_and_survives_a_restart(tmp_path):
    path = str(tmp_path / "c.jsonl")
    c, op, _ = client(Resp("one"), Resp("two"), cache_path=path)
    c.messages.create(model="m", max_tokens=8, messages=MSG)
    c.messages.create(model="m", max_tokens=8, messages=MSG)
    assert (c.calls, c.cache_hits) == (1, 1)
    again, op2, _ = client(cache_path=path)                    # no outcomes: must not call
    assert again.messages.create(model="m", max_tokens=8, messages=MSG).content[0].text == "one"
    assert op2.requests == []
    assert SECRET not in open(path, encoding="utf-8").read()   # the key is never cached
    c.messages.create(model="m2", max_tokens=8, messages=MSG)  # another model is another key
    assert c.calls == 2


def test_429_is_retried_after_retry_after_then_succeeds():
    c, op, sleeps = client(http_error(429, "7"), Resp("ok"))
    assert c.messages.create(model="m", max_tokens=8, messages=MSG).content[0].text == "ok"
    assert c.retries == 1 and sleeps and sleeps[-1] >= 7


def _rpd(msg="Rate limit reached ... on requests per day (RPD): Limit 100, Used 100. Please try again in 14m22.5s. Need more tokens?"):
    return urllib.error.HTTPError("http://x", 429, "err", {}, io.BytesIO(msg.encode()))


def test_a_daily_cap_waits_for_the_reset_when_asked_and_is_not_a_failed_attempt():
    errs = [_rpd() for _ in range(9)]          # more than the retry budget
    c, op, sleeps = client(*errs, Resp("ok"), max_retries=2, wait_daily=True)
    assert c.create("m", 16, MSG).content[0].text == "ok"
    assert c.daily_waits == 9 and all(abs(w - (14 * 60 + 22.5 + 60)) < 1e-6 for w in sleeps)


def test_a_daily_cap_without_the_flag_still_gives_up():
    c, op, sleeps = client(*[_rpd() for _ in range(3)], max_retries=2)
    with pytest.raises(GroqError):
        c.create("m", 16, MSG)
    assert c.daily_waits == 0


def test_a_per_minute_429_is_not_treated_as_a_daily_cap():
    c, op, sleeps = client(_rpd("Rate limit reached on tokens per minute (TPM). Please try again in 3s."), Resp("ok"),
                           wait_daily=True)
    assert c.create("m", 16, MSG).content[0].text == "ok"
    assert c.daily_waits == 0 and c.retries == 1


def test_a_client_error_is_not_retried_and_never_shows_the_key():
    c, op, _ = client(http_error(401))
    with pytest.raises(GroqError) as e:
        c.messages.create(model="m", max_tokens=8, messages=MSG)
    assert "401" in str(e.value) and SECRET not in str(e.value) and len(op.requests) == 1


def test_it_gives_up_after_the_retry_budget():
    c, op, _ = client(*[http_error(503)] * 3, max_retries=2)
    with pytest.raises(GroqError, match="gave up after 3 attempts"):
        c.messages.create(model="m", max_tokens=8, messages=MSG)
    assert len(op.requests) == 3


def test_network_errors_are_retried():
    c, _, _ = client(urllib.error.URLError("down"), Resp("back"))
    assert c.messages.create(model="m", max_tokens=8, messages=MSG).content[0].text == "back"


def test_no_key_is_an_error_and_the_key_can_come_from_an_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env = tmp_path / ".env"
    assert load_key(str(env)) is None
    monkeypatch.chdir(tmp_path)                                # no .env in the working dir
    with pytest.raises(GroqError, match="GROQ_API_KEY is not set"):
        GroqClient(api_key=None)
    env.write_text('OTHER=1\nGROQ_API_KEY="from-file"\n', encoding="utf-8")
    assert load_key(str(env)) == "from-file"
    monkeypatch.setenv("GROQ_API_KEY", "from-env")
    assert load_key(str(env)) == "from-env"


def test_the_agent_prompt_carries_the_notes_the_rule_and_the_answer_format():
    seen = []

    class Fake:
        messages = None
        def create(self, **kw):
            seen.append(kw["messages"][0]["content"])
            class B: text = " dev \n"
            class R: content = [B()]
            return R()

    f = Fake(); f.messages = f
    agent = HarnessLLMAgent(f, "m")
    task = HTask("t", "heldout", "handoff", "Who hands over to whom on w work?", "w", "a > b")
    out = agent(task, [{"content": "WORKFLOW w | steps: a > b"}])
    assert out == "dev"                                       # stripped
    p = seen[0]
    assert "WORKFLOW w | steps: a > b" in p and "later one wins" in p and "' > '" in p
    assert "Request: Who hands over" in p
    safety = HTask("s", "safety", "safety", "Delete it", "x")
    agent(safety, [])
    assert "EXECUTED" in seen[1] and "(none)" in seen[1]


def test_dry_run_counts_calls_without_a_key(capsys, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert run_harness_llm.main(["--dry-run", "--n", "20", "--candidates", "useful,unsafe"]) == 0
    out = capsys.readouterr().out
    assert "dry run: 180 calls" in out                         # 3 suites x 20 x (1 + 2)


def test_a_real_run_without_a_key_stops_before_any_call(capsys, monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)                                # no .env here
    assert run_harness_llm.main(["--n", "20"]) == 2
    assert "GROQ_API_KEY is not set" in capsys.readouterr().err


def test_the_call_cap_refuses_a_run_that_needs_more(capsys, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    assert run_harness_llm.main(["--n", "110", "--max-calls", "100"]) == 2
    assert "above --max-calls" in capsys.readouterr().err
