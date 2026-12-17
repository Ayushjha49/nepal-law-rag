# Tests for llm.py with a fake Gemini client. No network, no API key.

import pytest

from llm import call_with_backoff, is_daily_quota, is_rate_limited, GeminiLLM


class FakeUsage:
    prompt_token_count = 120
    candidates_token_count = 30


class FakeResponse:
    def __init__(self, text):
        self.text = text
        self.usage_metadata = FakeUsage()


class FakeModels:
    # Fails with the given errors first, then answers
    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls = self.calls + 1
        if len(self.errors) > 0:
            raise Exception(self.errors.pop(0))
        return FakeResponse("Answer [Section 31].")


class FakeClient:
    def __init__(self, errors=()):
        self.models = FakeModels(errors)


def test_backoff_fails_twice_with_503_then_succeeds():
    waits_used = []
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) <= 2:
            raise Exception("503 UNAVAILABLE: model overloaded")
        return "ok"

    assert call_with_backoff(flaky, [60, 120, 240, 480], waits_used.append) == "ok"
    assert len(attempts) == 3
    assert waits_used == [60, 120]   # 1 minute, then 2 minutes


def test_backoff_stops_at_once_on_daily_429():
    waits_used = []

    def out_of_quota():
        raise Exception("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    with pytest.raises(Exception, match="429"):
        call_with_backoff(out_of_quota, [60, 120], waits_used.append)
    assert waits_used == []


def test_backoff_waits_once_on_per_minute_429():
    waits_used = []
    attempts = []

    def too_fast_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise Exception("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier")
        return "ok"

    assert call_with_backoff(too_fast_once, [60, 120], waits_used.append, rate_limit_wait=60) == "ok"
    assert waits_used == [60]


# A real per-minute 429 from the first judge run (17 Dec 2026), kept word for word
REAL_PER_MINUTE_429 = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota ... "
    "Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, "
    "limit: 15, model: gemini-3.1-flash-lite, description: Generate content requests per minute limit "
    "exceeded on Free Tier ...', 'status': 'RESOURCE_EXHAUSTED', 'details': [... {'@type': "
    "'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [{'quotaId': "
    "'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'quotaValue': '15'}]}, {'@type': "
    "'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '59s'}]}}"
)


def test_real_per_minute_429_is_classified_as_per_minute():
    error = Exception(REAL_PER_MINUTE_429)
    assert is_rate_limited(error)
    assert not is_daily_quota(error)


def test_real_per_minute_429_is_retried_after_60_seconds():
    waits_used = []
    attempts = []

    def too_fast_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise Exception(REAL_PER_MINUTE_429)
        return "ok"

    assert call_with_backoff(too_fast_once, [60, 120], waits_used.append, rate_limit_wait=60) == "ok"
    assert len(attempts) == 2
    assert waits_used == [60]   # Gemini asked for 59 s; 60 s is enough


def test_backoff_stops_on_second_429():
    # A 429 that does not name its limit is treated as per-minute: one wait, then stop
    waits_used = []

    def always_429():
        raise Exception("429 RESOURCE_EXHAUSTED")

    with pytest.raises(Exception, match="429"):
        call_with_backoff(always_429, [60, 120], waits_used.append, rate_limit_wait=60)
    assert waits_used == [60]


def test_backoff_gives_up_after_all_waits():
    waits_used = []

    def always_busy():
        raise Exception("503")

    with pytest.raises(Exception, match="503"):
        call_with_backoff(always_busy, [60, 120, 240, 480], waits_used.append)
    assert waits_used == [60, 120, 240, 480]


def test_ask_returns_text_and_tokens(tmp_path):
    client = FakeClient(errors=["503 UNAVAILABLE"])
    gemini = GeminiLLM("fake-model", cache_path=str(tmp_path / "cache.json"),
                       client=client, waits=[1], sleep=lambda seconds: None)
    reply = gemini.ask("QUESTION: x", "rules")
    assert reply["text"] == "Answer [Section 31]."
    assert reply["input_tokens"] == 120
    assert reply["output_tokens"] == 30
    assert reply["from_cache"] is False
    assert client.models.calls == 2


def test_cache_second_ask_costs_no_call_and_survives_restart(tmp_path):
    cache_path = str(tmp_path / "cache.json")
    client = FakeClient()
    gemini = GeminiLLM("fake-model", cache_path=cache_path, client=client)
    gemini.ask("QUESTION: x", "rules")
    second = gemini.ask("QUESTION: x", "rules")
    assert second["from_cache"] is True
    assert client.models.calls == 1

    # A new object reads the saved cache file
    client_2 = FakeClient()
    gemini_2 = GeminiLLM("fake-model", cache_path=cache_path, client=client_2)
    assert gemini_2.ask("QUESTION: x", "rules")["text"] == "Answer [Section 31]."
    assert client_2.models.calls == 0


def test_cache_key_depends_on_model_rules_and_prompt(tmp_path):
    client = FakeClient()
    gemini = GeminiLLM("fake-model", cache_path=str(tmp_path / "cache.json"), client=client)
    gemini.ask("QUESTION: x", "rules")
    gemini.ask("QUESTION: y", "rules")
    gemini.ask("QUESTION: x", "other rules")
    assert client.models.calls == 3


def test_cache_off_always_calls(tmp_path):
    client = FakeClient()
    gemini = GeminiLLM("fake-model", use_cache=False, cache_path=str(tmp_path / "c.json"), client=client)
    gemini.ask("QUESTION: x", "rules")
    gemini.ask("QUESTION: x", "rules")
    assert client.models.calls == 2


def test_cache_key_depends_on_temperature(tmp_path):
    # Found at the Stage 1 checkpoint: without temperature in the key, a
    # temperature=0 run would silently reuse answers made at the default temperature
    cache_path = str(tmp_path / "cache.json")
    client = FakeClient()
    GeminiLLM("fake-model", cache_path=cache_path, client=client).ask("QUESTION: x", "rules")
    GeminiLLM("fake-model", temperature=0.0, cache_path=cache_path, client=client).ask("QUESTION: x", "rules")
    assert client.models.calls == 2
