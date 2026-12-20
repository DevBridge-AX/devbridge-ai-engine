"""
chat_pipeline의 질의 변환 단계 연결 검증. LLM·검색·임베딩은 mock으로 대체합니다(네트워크 호출 없음).

- off: transform 미호출, retrieve 호출 형태 불변
- multi_query: retrieve_multi에 원래 질의 + 생성 질의 전달
- hyde: 가상 문서 임베딩이 retrieve의 query_embedding으로 전달되고, 시맨틱 캐시에는 질문 임베딩이 저장됨
- fallback: 기존 경로
- 캐시 hit: transform 미호출
- done payload 키 불변
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.core import chat_pipeline, metrics
from app.core.cache.semantic_cache import SemanticCache
from app.core.llm.provider import LLMUsage
from app.core.rag import query_transform
from app.core.rag.grounding import GroundingResult
from app.core.rag.query_transform import QueryTransformResult
from app.core.rag.retriever import RetrievedChunk
from app.schemas.chat import ChatRequest

_QUESTION = "배포 절차 알려줘"
_Q_EMB = [1.0, 0.0]
_HYDE_EMB = [0.0, 1.0]
_DONE_KEYS = {"citations", "is_groundable", "confidence", "suggested_owner_id", "prompt_version", "token_usage"}


def _request() -> ChatRequest:
    return ChatRequest(
        session_id="s",
        content=_QUESTION,
        conversation_history=[],
        workspace_id="ws",
        user_id="u",
        role="planner",
    )


def _chunk(i=1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=i, source_type="document", source_id=f"doc-{i}", title="제목", content="내용", similarity_score=0.8
    )


@pytest.fixture
def env(monkeypatch, tmp_path):
    state = SimpleNamespace(
        mode="off",
        cache_enabled=False,
        transform_result=None,
        transform_calls=[],
        retrieve_calls=[],
        multi_calls=[],
        embed_calls=[],
        store_embeddings=[],
        cache=SemanticCache(threshold=0.95, ttl_seconds=3600, max_entries=100),
    )

    def settings():
        return SimpleNamespace(
            main_model="fake-main",
            main_max_tokens=100,
            semantic_cache_enabled=state.cache_enabled,
            query_transform_mode=state.mode,
        )

    async def fake_embed(texts, **kwargs):
        state.embed_calls.append(list(texts))
        vec = _HYDE_EMB if texts[0] == "가상 문서" else _Q_EMB
        return SimpleNamespace(embeddings=[list(vec) for _ in texts])

    async def fake_transform(query):
        state.transform_calls.append(query)
        return state.transform_result

    async def fake_retrieve(query, workspace_id, db, top_k=5, access=None, timer=None, **kwargs):
        state.retrieve_calls.append({"query": query, "top_k": top_k, "access": access, "kwargs": kwargs})
        return [_chunk()]

    async def fake_retrieve_multi(queries, workspace_id, db, top_k=5, access=None, timer=None, **kwargs):
        state.multi_calls.append({"queries": queries, "top_k": top_k, "access": access, "kwargs": kwargs})
        return [_chunk(2)]

    async def fake_assess(chunks, query):
        return GroundingResult(is_groundable=True, confidence=0.9)

    async def fake_stream(messages, system_prompt, max_tokens=4096):
        yield "답변", None
        yield None, LLMUsage(model="fake-main", prompt_tokens=10, completion_tokens=5)

    original_store = state.cache.store

    def spy_store(ns, embedding, entry):
        state.store_embeddings.append(list(embedding))
        return original_store(ns, embedding, entry)

    state.cache.store = spy_store
    monkeypatch.setattr(chat_pipeline, "get_settings", settings)
    monkeypatch.setattr(chat_pipeline, "embed_texts", fake_embed)
    monkeypatch.setattr(chat_pipeline, "get_semantic_cache", lambda: state.cache)
    monkeypatch.setattr(chat_pipeline.query_transform, "transform", fake_transform)
    monkeypatch.setattr(chat_pipeline.retriever, "retrieve", fake_retrieve)
    monkeypatch.setattr(chat_pipeline.retriever, "retrieve_multi", fake_retrieve_multi)
    monkeypatch.setattr(chat_pipeline.retriever, "_allowed_chunk_ids", lambda ids, access, db: set(ids))
    monkeypatch.setattr(chat_pipeline.grounding, "assess", fake_assess)
    monkeypatch.setattr(chat_pipeline.llm, "call_main_stream", fake_stream)
    monkeypatch.setattr(
        metrics, "get_settings", lambda: SimpleNamespace(metrics_enabled=True, metrics_dir=str(tmp_path))
    )
    state.metrics_dir = tmp_path
    return state


def _run(request=None):
    async def consume():
        return [e async for e in chat_pipeline.run(request or _request(), db=None)]

    return asyncio.run(consume())


def _metric(env) -> dict:
    path = env.metrics_dir / "chat_metrics.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line][-1]


def _applied(queries, hyde_text=None) -> QueryTransformResult:
    return QueryTransformResult(queries, hyde_text, "applied", 5.0, LLMUsage("m", 1, 1))


def _fallback() -> QueryTransformResult:
    return QueryTransformResult([_QUESTION], None, "fallback:timeout", 5.0, None)


def test_module_wired():
    assert chat_pipeline.query_transform is query_transform


def test_off_does_not_call_transform(env):
    events = _run()
    assert env.transform_calls == []
    assert env.multi_calls == []
    assert len(env.retrieve_calls) == 1
    call = env.retrieve_calls[0]
    assert call["query"] == _QUESTION and call["top_k"] == 5 and call["kwargs"] == {}
    metric = _metric(env)
    assert metric["query_transform_stage"] is None
    assert metric["query_transform_ms"] is None
    assert set(events[-1].data) == _DONE_KEYS


def test_multi_query_uses_retrieve_multi(env):
    env.mode = "multi_query"
    env.transform_result = _applied([_QUESTION, "변형 A", "변형 B"])
    events = _run()
    assert env.transform_calls == [_QUESTION]
    assert env.retrieve_calls == []
    assert env.multi_calls[0]["queries"] == [_QUESTION, "변형 A", "변형 B"]
    assert env.multi_calls[0]["top_k"] == 5
    assert env.multi_calls[0]["kwargs"] == {}
    assert [c["chunk_id"] for c in events[-1].data["citations"]] == [2]
    metric = _metric(env)
    assert metric["query_transform_stage"] == "applied"
    assert metric["query_transform_ms"] is not None
    assert set(events[-1].data) == _DONE_KEYS


def test_multi_query_passes_question_embedding_when_cache_enabled(env):
    env.mode = "multi_query"
    env.cache_enabled = True
    env.transform_result = _applied([_QUESTION, "변형 A"])
    _run()
    assert env.multi_calls[0]["kwargs"] == {"query_embedding": _Q_EMB}


def test_hyde_embeds_passage_and_keeps_cache_on_question(env):
    env.mode = "hyde"
    env.cache_enabled = True
    env.transform_result = _applied([_QUESTION], "가상 문서")
    events = _run()
    assert env.embed_calls == [[_QUESTION], ["가상 문서"]]
    call = env.retrieve_calls[0]
    assert call["query"] == _QUESTION
    assert call["kwargs"] == {"query_embedding": _HYDE_EMB}
    # 캐시에는 실제 질문의 임베딩이 저장된다.
    assert env.store_embeddings == [_Q_EMB]
    assert set(events[-1].data) == _DONE_KEYS


def test_hyde_without_cache_embeds_passage_only(env):
    env.mode = "hyde"
    env.transform_result = _applied([_QUESTION], "가상 문서")
    _run()
    assert env.embed_calls == [["가상 문서"]]
    assert env.retrieve_calls[0]["kwargs"] == {"query_embedding": _HYDE_EMB}


@pytest.mark.parametrize("mode", ["multi_query", "hyde"])
def test_fallback_uses_normal_retrieval(env, mode):
    env.mode = mode
    env.transform_result = _fallback()
    events = _run()
    assert env.transform_calls == [_QUESTION]
    assert env.multi_calls == []
    assert env.embed_calls == []
    call = env.retrieve_calls[0]
    assert call["query"] == _QUESTION and call["kwargs"] == {}
    assert _metric(env)["query_transform_stage"] == "fallback:timeout"
    assert set(events[-1].data) == _DONE_KEYS


def test_cache_hit_never_calls_transform(env):
    env.mode = "multi_query"
    env.cache_enabled = True
    env.transform_result = _applied([_QUESTION, "변형 A"])
    _run()  # 첫 요청은 miss 후 저장
    assert len(env.transform_calls) == 1
    assert env.cache.size() == 1

    events = _run()  # 두 번째 요청은 hit
    assert len(env.transform_calls) == 1
    assert len(env.multi_calls) == 1
    assert set(events[-1].data) == _DONE_KEYS
    assert _metric(env)["cache_hit"] is True
