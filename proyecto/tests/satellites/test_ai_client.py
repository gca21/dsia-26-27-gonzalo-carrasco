from __future__ import annotations

from types import SimpleNamespace

import pytest

from satellites.ai import client as client_module
from satellites.ai.client import (
    AIClientError,
    GroqClient,
    HFClient,
    MockClient,
    get_client,
)


class FakeInferenceClient:
    """Replaces huggingface_hub.InferenceClient, so no test touches the network"""

    def __init__(self, model, provider, token, timeout):
        self.model = model

    def chat_completion(self, messages, max_tokens, temperature):
        content = f"answer from {self.model}: {messages[0]['content']}"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class FailingInferenceClient(FakeInferenceClient):
    def chat_completion(self, messages, max_tokens, temperature):
        raise RuntimeError("402 Payment Required")


def test_mock_client_is_deterministic():
    # Arrange
    client = MockClient()

    # Act and assert
    assert client.complete("prompt A") == client.complete("prompt B")


def test_get_client_returns_mock_by_default():
    # Act and assert
    assert isinstance(get_client(), MockClient)


@pytest.mark.parametrize(
    "provider, model, token",
    [
        ("hf", "owner/name", None),
        ("hf", None, "hf_token"),
        ("groq", None, None),
        ("other", None, None),
    ],
)
def test_get_client_raises_if_config_is_invalid(provider, model, token):
    # Act and assert
    with pytest.raises(AIClientError):
        get_client(provider, model, token)


def test_hf_client_returns_the_model_answer(monkeypatch):
    # Arrange
    monkeypatch.setattr(client_module, "InferenceClient", FakeInferenceClient)
    client = HFClient(model="owner/name", token="hf_token")

    # Act
    answer = client.complete("hello")

    # Assert
    assert answer == "answer from owner/name: hello"


def test_hf_client_wraps_provider_errors(monkeypatch):
    # Arrange
    monkeypatch.setattr(client_module, "InferenceClient", FailingInferenceClient)
    client = HFClient(model="owner/name", token="hf_token")

    # Act and assert
    with pytest.raises(AIClientError, match="Payment Required"):
        client.complete("hello")


def test_hf_client_retries_transient_timeouts_with_exponential_backoff(monkeypatch):
    attempts = []
    delays = []

    class RetryingInferenceClient(FakeInferenceClient):
        def chat_completion(self, messages, max_tokens, temperature):
            attempts.append(None)
            if len(attempts) < 3:
                raise TimeoutError("provider timed out")
            return super().chat_completion(messages, max_tokens, temperature)

    monkeypatch.setattr(client_module, "InferenceClient", RetryingInferenceClient)
    monkeypatch.setattr(client_module.time, "sleep", delays.append)
    client = HFClient(model="owner/name", token="hf_token")

    answer = client.complete("hello")

    assert answer == "answer from owner/name: hello"
    assert len(attempts) == 3
    assert delays == [1, 2]


def test_hf_client_passes_the_inference_provider(monkeypatch):
    # Arrange
    captured = {}

    class CapturingClient(FakeInferenceClient):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(client_module, "InferenceClient", CapturingClient)

    # Act
    get_client("hf", "owner/name", "hf_token", inference_provider="groq")

    # Assert
    assert captured["provider"] == "groq"


def test_groq_client_posts_to_groq_with_its_own_api_key(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "Groq response"}}]}

    def fake_post(url, headers, json, timeout):
        captured.update(url=url, headers=headers, body=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr(client_module.requests, "post", fake_post)
    client = get_client(
        "groq",
        groq_api_key="gsk-test-key",
        groq_model="openai/gpt-oss-120b",
    )

    answer = client.complete("explain this classification")

    assert isinstance(client, GroqClient)
    assert answer == "Groq response"
    assert captured["url"] == GroqClient.API_URL
    assert captured["headers"]["Authorization"] == "Bearer gsk-test-key"
    assert captured["body"]["model"] == "openai/gpt-oss-120b"
    assert captured["body"]["messages"][0]["content"] == "explain this classification"


def test_groq_client_reports_http_errors(monkeypatch):
    class FakeResponse:
        status_code = 429
        text = '{"error":"rate limit"}'

    monkeypatch.setattr(client_module.requests, "post", lambda *args, **kwargs: FakeResponse())
    client = GroqClient(model="openai/gpt-oss-120b", api_key="gsk-test-key")

    with pytest.raises(AIClientError, match="HTTP 429"):
        client.complete("prompt")