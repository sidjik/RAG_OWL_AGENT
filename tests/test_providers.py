import secrets

import litellm
import pytest

from owl_rag.common.providers import LiteLLMEncoder, LiteLLMGenerator


def test_generator_uses_sdk_and_proxy_alias(monkeypatch):
    test_key = secrets.token_urlsafe(24)

    def complete(**kwargs):
        assert kwargs["model"] == "litellm_proxy/chat"
        assert kwargs["api_base"] == "http://proxy:4000/v1"
        assert kwargs["api_key"] == test_key
        assert kwargs["num_retries"] == kwargs["max_retries"] == 0
        assert kwargs["max_tokens"] == 2000
        assert kwargs["temperature"] == 0
        assert kwargs["seed"] == 42
        assert kwargs["messages"] == [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
        ]
        return litellm.ModelResponse(choices=[{"message": {"content": " hypothesis "}}])

    monkeypatch.setattr(litellm, "completion", complete)
    assert (
        LiteLLMGenerator("http://proxy:4000/v1/", "chat", test_key).generate("system", "question")
        == "hypothesis"
    )


@pytest.mark.parametrize("content", [None, "", "  ", "x" * 8001])
def test_generator_rejects_empty_or_oversized_content(monkeypatch, content):
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: litellm.ModelResponse(choices=[{"message": {"content": content}}]),
    )
    with pytest.raises(ValueError, match="empty or oversized"):
        LiteLLMGenerator("http://proxy/v1", "chat").generate("system", "question")


def test_generator_does_not_accept_token_truncated_json(monkeypatch):
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: litellm.ModelResponse(
            choices=[{"message": {"content": '{"query":'}, "finish_reason": "length"}]
        ),
    )
    with pytest.raises(ValueError, match="token limit"):
        LiteLLMGenerator("http://proxy/v1", "chat").generate("system", "question")


def test_embedding_order_and_model_identity_are_preserved(monkeypatch):
    def embedding(**kwargs):
        assert kwargs["model"] == "litellm_proxy/embeddings"
        assert kwargs["api_base"] == "http://proxy:4000/v1"
        assert kwargs["input"] == ["a", "b"]
        assert "encoding_format" not in kwargs
        assert "temperature" not in kwargs and "seed" not in kwargs
        return litellm.EmbeddingResponse(
            data=[{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]
        )

    monkeypatch.setattr(litellm, "embedding", embedding)
    encoder = LiteLLMEncoder("http://proxy:4000/v1/", "embeddings")
    assert encoder.model_id == "http://proxy:4000/v1::embeddings"
    assert encoder.encode(["a", "b"]).tolist() == [[1, 0], [0, 1]]


@pytest.mark.parametrize("indices", [[0], [0, 0], [0, 2]])
def test_embedding_indices_must_match_input(monkeypatch, indices):
    monkeypatch.setattr(
        litellm,
        "embedding",
        lambda **kwargs: litellm.EmbeddingResponse(
            data=[{"index": index, "embedding": [1, 0]} for index in indices]
        ),
    )
    with pytest.raises(ValueError, match="indices"):
        LiteLLMEncoder("http://proxy/v1", "embeddings").encode(["a", "b"])
