"""로컬 임베딩 제공자(app/core/embeddings/local_embedder.py) 테스트. 실제 모델·네트워크 호출 없음."""

import sys
import types

import numpy as np
import pytest

from app.core.embeddings import embedder, local_embedder
from app.core.embeddings.embedder import embed_texts


class _FakeSentenceTransformer:
    instances: list["_FakeSentenceTransformer"] = []

    def __init__(self, model_name, device=None):
        self.model_name = model_name
        self.device = device
        self.encode_calls: list[dict] = []
        type(self).instances.append(self)

    def encode(self, texts, **kwargs):
        self.encode_calls.append({"texts": list(texts), **kwargs})
        return np.array([[float(len(t)), 0.5] for t in texts], dtype=np.float32)


class _Settings:
    embedding_provider = "local"
    embedding_model = "BAAI/bge-m3"
    embedding_model_version = "v1"
    local_embedding_device = "cpu"
    local_embedding_batch_size = 8
    embedding_tokens_per_text = 0.2
    gemini_base_url = "http://example.invalid"
    gms_api_key = "k"


@pytest.fixture
def fake_st(monkeypatch):
    _FakeSentenceTransformer.instances = []
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    local_embedder.clear_local_models()
    yield _FakeSentenceTransformer
    local_embedder.clear_local_models()


@pytest.fixture
def local_settings(monkeypatch):
    settings = _Settings()
    monkeypatch.setattr(embedder, "get_settings", lambda: settings)

    def _no_http(*args, **kwargs):
        raise AssertionError("로컬 제공자는 HTTP 클라이언트를 만들면 안 됩니다")

    monkeypatch.setattr(embedder.httpx, "AsyncClient", _no_http)
    return settings


async def test_local_provider_result_fields(fake_st, local_settings):
    result = await embed_texts(["abc", "de"])

    assert result.embedding_model == "BAAI/bge-m3"
    assert result.embedding_model_version == "v1"
    assert result.total_tokens == 0.0
    assert result.token_source == "local"
    assert result.provider_tokens is None
    assert result.embeddings == [[3.0, 0.5], [2.0, 0.5]]
    assert all(type(x) is float for vec in result.embeddings for x in vec)


async def test_local_provider_passes_encode_options(fake_st, local_settings):
    await embed_texts(["abc"])

    (model,) = fake_st.instances
    assert model.model_name == "BAAI/bge-m3" and model.device == "cpu"
    (call,) = model.encode_calls
    assert call["batch_size"] == 8
    assert call["normalize_embeddings"] is True
    assert call["convert_to_numpy"] is True
    assert call["show_progress_bar"] is False


async def test_local_model_constructed_once(fake_st, local_settings):
    await embed_texts(["a"])
    await embed_texts(["b", "c"])

    assert len(fake_st.instances) == 1
    assert len(fake_st.instances[0].encode_calls) == 2


async def test_missing_sentence_transformers_raises(monkeypatch, local_settings):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    local_embedder.clear_local_models()

    with pytest.raises(RuntimeError, match="local-embed"):
        await embed_texts(["abc"])


async def test_local_invalid_task_type_still_raises(fake_st, local_settings):
    with pytest.raises(ValueError):
        await embed_texts(["abc"], task_type="NOPE")
    assert fake_st.instances == []


async def test_local_valid_task_type_accepted_and_echoed(fake_st, local_settings):
    result = await embed_texts(["abc"], task_type="SEMANTIC_SIMILARITY")

    assert result.task_type == "SEMANTIC_SIMILARITY"
    assert "task_type" not in fake_st.instances[0].encode_calls[0]


async def test_default_provider_uses_http(monkeypatch, fake_st):
    from unittest.mock import AsyncMock, MagicMock

    settings = _Settings()
    settings.embedding_provider = "gemini"
    settings.embedding_model = "gemini-embedding-2"
    monkeypatch.setattr(embedder, "get_settings", lambda: settings)

    response = MagicMock()
    response.json.return_value = {"embeddings": [{"values": [0.1, 0.2]}]}
    client = AsyncMock()
    client.post = AsyncMock(return_value=response)
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=client)
    ctx.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(embedder.httpx, "AsyncClient", lambda **kw: ctx)

    result = await embed_texts(["abc"])

    client.post.assert_awaited_once()
    assert result.embeddings == [[0.1, 0.2]]
    assert result.token_source == "estimate_per_text"
    assert fake_st.instances == []


def test_settings_defaults():
    from app.config import Settings

    settings = Settings(_env_file=None)
    assert settings.embedding_provider == "gemini"
    assert settings.local_embedding_device is None
    assert settings.local_embedding_batch_size == 16
