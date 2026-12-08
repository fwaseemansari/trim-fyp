"""LLMClient: lazy SDK clients, clear missing-key errors, the OpenAI backend's retry behaviour, and
the Groq backend's key pool (rotation, cooldowns, bad keys). No network: every SDK client is a fake."""

import pathlib

import groq
import httpx
import openai
import pytest

from pipeline import config, groq_key_pool, llm_clients
from pipeline.groq_key_pool import DailyLimitExhausted, GroqKeyPool
from pipeline.llm_clients import LLMBackend, LLMClient, MissingAPIKeyError


class _Msg:
    def __init__(self, text):
        self.message = type("M", (), {"content": text})()


class FakeCompletions:
    """Plays back a plan: each create() call returns the next text, or raises the next exception."""

    def __init__(self, plan):
        self.plan, self.calls = list(plan), 0

    def create(self, **kwargs):
        self.calls += 1
        step = self.plan.pop(0)
        if isinstance(step, Exception):
            raise step
        return type("R", (), {"choices": [_Msg(step)]})()


def fake_client_class(completions):
    class FakeClient:
        def __init__(self, api_key=None, **kwargs):
            self.chat = type("C", (), {"completions": completions})()
    return FakeClient


def _request():
    return httpx.Request("POST", "http://example.invalid")


def _status(code):
    return httpx.Response(code, request=_request())


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_clients.time, "sleep", lambda s: None)   # time is one shared module


@pytest.fixture(autouse=True)
def fresh_groq_pool(monkeypatch):
    """The Groq pool is a process-wide singleton; keep every test independent of the others."""
    monkeypatch.setattr(llm_clients.GroqBackend, "_pool", None)
    monkeypatch.setattr(groq_key_pool, "_pool", None)


def install_groq_pool(monkeypatch, plans, **pool_kwargs):
    """Put a real GroqKeyPool in place whose per-key clients are fakes.

    plans maps each key to the FakeCompletions that client plays back. Cooldowns are 0 so a rate-limited
    key can be retried at once; pass default_cooldown=60 to force rotation to the next key instead."""
    monkeypatch.setattr(groq_key_pool, "Groq", lambda api_key=None, **kw: fake_client_class(plans[api_key])(api_key=api_key))
    pool_kwargs.setdefault("default_cooldown", 0.0)
    pool_kwargs.setdefault("max_wait", 0.0)
    pool = GroqKeyPool(keys=list(plans), **pool_kwargs)
    monkeypatch.setattr(llm_clients.GroqBackend, "_pool", pool)
    return pool


def install_openai(monkeypatch, completions):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(llm_clients, "OpenAI", fake_client_class(completions))


# --- client construction and missing keys -------------------------------------------------------

def test_client_builds_without_any_api_key(monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", None)
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    client = LLMClient()           # used to raise OpenAIError
    assert client.has_openai is False


def test_groq_only_use_never_builds_an_openai_client(monkeypatch):
    comp = FakeCompletions(["ok"])
    monkeypatch.setattr(config, "OPENAI_API_KEY", None)
    install_groq_pool(monkeypatch, {"gsk_a": comp})
    monkeypatch.setattr(llm_clients, "OpenAI", lambda **kw: pytest.fail("OpenAI client must not be built"))
    assert LLMClient().generate("hi", backend="groq").response == "ok"


@pytest.mark.parametrize("value", [None, "", "your-openai-key-here"])
def test_openai_without_a_key_fails_clearly_when_used(monkeypatch, value):
    monkeypatch.setattr(config, "OPENAI_API_KEY", value)
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        LLMClient().generate("hi", backend="openai")


def test_groq_without_a_key_fails_clearly_when_used(monkeypatch):
    # No key anywhere: not in config, not in the environment, and no keys file on disk
    # (the real groq_keys.txt on a developer machine must not leak into this test).
    monkeypatch.setattr(config, "GROQ_API_KEY", None)
    monkeypatch.delenv("GROQ_API_KEYS", raising=False)
    monkeypatch.delenv("GROQ_KEYS_FILE", raising=False)
    monkeypatch.setattr(pathlib.Path, "is_file", lambda self: False)
    with pytest.raises(MissingAPIKeyError, match="GROQ_API_KEY"):
        LLMClient().generate("hi", backend="groq")


# --- Groq: the key pool ---------------------------------------------------------------------------

def test_groq_connection_errors_are_retried_then_succeed(monkeypatch):
    err = groq.APIConnectionError(request=_request())
    comp = FakeCompletions([err, err, "recovered"])
    install_groq_pool(monkeypatch, {"gsk_a": comp})
    assert LLMClient().generate("hi", backend="groq").response == "recovered"
    assert comp.calls == 3


def test_groq_rate_limit_waits_then_retries_the_same_key(monkeypatch):
    limit = groq.RateLimitError("Rate limit. Please try again in 2s.", response=_status(429), body=None)
    comp = FakeCompletions([limit, "ok"])
    install_groq_pool(monkeypatch, {"gsk_a": comp})          # cooldown 0: usable again immediately
    assert LLMClient().generate("hi", backend="groq").response == "ok"
    assert comp.calls == 2


def test_groq_rate_limited_key_rotates_to_the_next_key(monkeypatch):
    limit = groq.RateLimitError("Rate limit. Please try again in 2s.", response=_status(429), body=None)
    a, b = FakeCompletions([limit]), FakeCompletions(["from b"])
    pool = install_groq_pool(monkeypatch, {"gsk_a": a, "gsk_b": b}, default_cooldown=60.0)
    assert LLMClient().generate("hi", backend="groq").response == "from b"
    assert (a.calls, b.calls) == (1, 1)
    assert pool.cooldown_until[0] > 0 and pool.idx == 1


def test_groq_invalid_key_is_skipped(monkeypatch):
    bad = groq.AuthenticationError("invalid key", response=_status(401), body=None)
    a, b = FakeCompletions([bad]), FakeCompletions(["from b"])
    pool = install_groq_pool(monkeypatch, {"gsk_a": a, "gsk_b": b})
    assert LLMClient().generate("hi", backend="groq").response == "from b"
    assert pool.invalid == [True, False]


def test_groq_daily_limit_on_every_key_raises_daily_limit_exhausted(monkeypatch):
    daily = lambda: groq.RateLimitError("Rate limit reached ... tokens per day (TPD)", response=_status(429), body=None)
    a, b = FakeCompletions([daily()]), FakeCompletions([daily()])
    install_groq_pool(monkeypatch, {"gsk_a": a, "gsk_b": b})
    with pytest.raises(DailyLimitExhausted):    # a BaseException: broad `except Exception` cannot swallow it
        LLMClient().generate("hi", backend="groq")


def test_groq_other_errors_are_not_retried(monkeypatch):
    comp = FakeCompletions([ValueError("bad request"), "never reached"])
    install_groq_pool(monkeypatch, {"gsk_a": comp})
    with pytest.raises(ValueError):
        LLMClient().generate("hi", backend="groq")
    assert comp.calls == 1


def test_groq_gives_up_after_max_attempts(monkeypatch):
    err = groq.APIConnectionError(request=_request())
    comp = FakeCompletions([err] * 5)
    install_groq_pool(monkeypatch, {"gsk_a": comp}, max_attempts=3)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        LLMClient().generate("hi", backend="groq")
    assert comp.calls == 3


# --- OpenAI: retry logic in LLMBackend._call_with_retry ------------------------------------------

def test_openai_connection_errors_are_retried_then_succeed(monkeypatch):
    err = openai.APIConnectionError(request=_request())
    comp = FakeCompletions([err, err, "recovered"])
    install_openai(monkeypatch, comp)
    assert LLMClient().generate("hi", backend="openai").response == "recovered"
    assert comp.calls == 3


def test_openai_rate_limit_is_retried(monkeypatch):
    limit = openai.RateLimitError("Rate limit. Please try again in 2s.", response=_status(429), body=None)
    comp = FakeCompletions([limit, "ok"])
    install_openai(monkeypatch, comp)
    assert LLMClient().generate("hi", backend="openai").response == "ok"
    assert comp.calls == 2


def test_openai_other_errors_are_not_retried(monkeypatch):
    comp = FakeCompletions([ValueError("bad request"), "never reached"])
    install_openai(monkeypatch, comp)
    with pytest.raises(ValueError):
        LLMClient().generate("hi", backend="openai")
    assert comp.calls == 1


def test_openai_gives_up_after_max_retries(monkeypatch):
    err = openai.APIConnectionError(request=_request())
    comp = FakeCompletions([err] * 5)
    install_openai(monkeypatch, comp)
    backend = LLMClient()._backends[llm_clients.Backend.OPENAI]
    with pytest.raises(openai.APIConnectionError):
        backend._call_with_retry("hi", max_retries=3)
    assert comp.calls == 3


def test_openai_call_asks_for_no_reasoning(monkeypatch):
    """gpt-6-luna reasons by default (hidden, billed tokens); the call must pass reasoning_effort."""
    seen = {}

    class Spy(FakeCompletions):
        def create(self, **kwargs):
            seen.update(kwargs)
            return super().create(**kwargs)

    install_openai(monkeypatch, Spy(["ok"]))
    LLMClient().generate("hi", backend="openai")
    assert seen["model"] == config.OPENAI_MODEL
    assert seen["reasoning_effort"] == config.OPENAI_REASONING_EFFORT


def test_retry_wait_parsing():
    assert LLMBackend._parse_retry_wait("try again in 1m47.568s.") == pytest.approx(108.068)
    assert LLMBackend._parse_retry_wait("try again in 350ms") == pytest.approx(0.85)
    assert LLMBackend._parse_retry_wait("something else entirely") is None