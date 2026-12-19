"""
app/core/rag/reranker.py 유닛 테스트. call_with_model은 mock으로 대체합니다(네트워크 호출 없음).
"""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.llm.provider import LLMUsage
from app.core.rag import reranker
from app.core.rag.reranker import parse_ranking, rerank
from app.core.rag.retriever import RetrievedChunk


def _chunks(n: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=i,
            source_type="document",
            source_id=f"doc-{i}",
            title=f"문서{i}",
            content=f"내용{i}",
            similarity_score=round(0.9 - i * 0.05, 2),
        )
        for i in range(1, n + 1)
    ]


def _settings(**overrides):
    base = dict(
        rerank_enabled=True,
        rerank_provider="llm",
        rerank_model="gemini-test",
        rerank_candidates=10,
        rerank_timeout_seconds=2.0,
        rerank_max_chunk_chars=600,
        local_rerank_model="local-test-model",
        local_rerank_device="cpu",
        local_rerank_batch_size=4,
        local_rerank_max_length=128,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(reranker, "get_settings", lambda: _settings())


class TestParseRanking:

    def test_object_form_one_based_to_zero_based(self):
        assert parse_ranking('{"ranking": [3, 1, 2]}', 5, 3) == [2, 0, 1]

    def test_bare_array_accepted(self):
        assert parse_ranking("[2, 1]", 4, 2) == [1, 0]

    def test_out_of_range_and_duplicates_dropped(self):
        assert parse_ranking('{"ranking": [9, 2, 2, 0, 1, -1]}', 4, 2) == [1, 0]

    def test_short_result_filled_in_original_order(self):
        assert parse_ranking('{"ranking": [4]}', 5, 3) == [3, 0, 1]

    def test_truncated_to_top_k(self):
        assert parse_ranking('{"ranking": [5, 4, 3, 2, 1]}', 5, 3) == [4, 3, 2]

    @pytest.mark.parametrize(
        "text", ["not json", "", '{"other": [1]}', '"x"', '{"ranking": "1,2"}', '{"ranking": [99]}']
    )
    def test_unparseable_returns_none(self, text):
        assert parse_ranking(text, 5, 3) is None


class TestRerank:

    async def test_disabled_returns_original_without_call(self, monkeypatch):
        monkeypatch.setattr(reranker, "get_settings", lambda: _settings(rerank_enabled=False))

        async def boom(*a, **k):
            raise AssertionError("호출되면 안 됨")

        monkeypatch.setattr(reranker, "call_with_model", boom)
        chunks = _chunks(8)
        result = await rerank("q", chunks, top_k=5)

        assert result.stage == "disabled"
        assert not result.applied
        assert result.chunks == chunks[:5]
        assert result.usage is None

    async def test_skipped_few_without_call(self, enabled, monkeypatch):
        async def boom(*a, **k):
            raise AssertionError("호출되면 안 됨")

        monkeypatch.setattr(reranker, "call_with_model", boom)
        chunks = _chunks(5)
        result = await rerank("q", chunks, top_k=5)

        assert result.stage == "skipped_few"
        assert result.chunks == chunks

    async def test_applied_reorders_and_keeps_similarity(self, enabled, monkeypatch):
        captured = {}

        async def fake(model, messages, system, **kwargs):
            captured.update(model=model, messages=messages, kwargs=kwargs)
            return json.dumps({"ranking": [7, 2, 5, 1, 3]}), LLMUsage("gemini-test", 100, 9)

        monkeypatch.setattr(reranker, "call_with_model", fake)
        chunks = _chunks(8)
        originals = {c.chunk_id: c.similarity_score for c in chunks}
        result = await rerank("질문", chunks, top_k=5)

        assert result.stage == "applied" and result.applied
        assert [c.chunk_id for c in result.chunks] == [7, 2, 5, 1, 3]
        # 원래 객체 그대로, 점수 불변
        assert all(c.similarity_score == originals[c.chunk_id] for c in result.chunks)
        assert result.chunks[0] is chunks[6]
        assert result.usage.prompt_tokens == 100
        assert captured["model"] == "gemini-test"
        assert captured["kwargs"]["purpose"] == "rerank"
        assert "질문" in captured["messages"][0]["content"]

    async def test_timeout_fallback(self, monkeypatch):
        monkeypatch.setattr(reranker, "get_settings", lambda: _settings(rerank_timeout_seconds=0.01))

        async def slow(*a, **k):
            await asyncio.sleep(1)

        monkeypatch.setattr(reranker, "call_with_model", slow)
        chunks = _chunks(8)
        result = await rerank("q", chunks, top_k=5)

        assert result.stage == "fallback:timeout"
        assert result.chunks == chunks[:5]

    async def test_http_error_fallback(self, enabled, monkeypatch):
        async def fail(*a, **k):
            raise httpx.ConnectError("down")

        monkeypatch.setattr(reranker, "call_with_model", fail)
        chunks = _chunks(8)
        result = await rerank("q", chunks, top_k=5)

        assert result.stage == "fallback:ConnectError"
        assert result.chunks == chunks[:5]

    async def test_http_status_error_fallback_records_status(self, enabled, monkeypatch):
        async def fail(*a, **k):
            request = httpx.Request("POST", "https://example.invalid")
            response = httpx.Response(429, request=request)
            raise httpx.HTTPStatusError("rate limited", request=request, response=response)

        monkeypatch.setattr(reranker, "call_with_model", fail)
        chunks = _chunks(8)
        result = await rerank("q", chunks, top_k=5)

        assert result.stage == "fallback:http_429"
        assert result.chunks == chunks[:5]

    async def test_parse_failure_fallback_keeps_usage(self, enabled, monkeypatch):
        async def fake(*a, **k):
            return "죄송합니다", LLMUsage("gemini-test", 50, 3)

        monkeypatch.setattr(reranker, "call_with_model", fake)
        chunks = _chunks(8)
        result = await rerank("q", chunks, top_k=5)

        assert result.stage == "fallback:parse"
        assert result.chunks == chunks[:5]
        assert result.usage is not None

    async def test_cancelled_error_propagates(self, enabled, monkeypatch):
        async def cancel(*a, **k):
            raise asyncio.CancelledError()

        monkeypatch.setattr(reranker, "call_with_model", cancel)
        with pytest.raises(asyncio.CancelledError):
            await rerank("q", _chunks(8), top_k=5)

    async def test_prompt_truncates_content(self, monkeypatch):
        monkeypatch.setattr(reranker, "get_settings", lambda: _settings(rerank_max_chunk_chars=100))
        chunk = RetrievedChunk(
            chunk_id=1, source_type="document", source_id="d", title="t",
            content="가" * 500, similarity_score=0.5,
        )
        _, user = reranker.build_rerank_prompt("q", [chunk], 1)
        assert "가" * 100 in user and "가" * 101 not in user


class TestRerankLocal:
    """rerank_provider=local 경로. local_reranker.score_pairs는 fake로 대체합니다(모델 로딩 없음)."""

    @pytest.fixture
    def local(self, monkeypatch):
        monkeypatch.setattr(reranker, "get_settings", lambda: _settings(rerank_provider="local"))

        async def boom(*a, **k):
            raise AssertionError("로컬 제공자는 LLM을 호출하면 안 됨")

        monkeypatch.setattr(reranker, "call_with_model", boom)

    def _fake_scorer(self, monkeypatch, scores):
        calls = []

        def fake(query, passages, model_name, **kwargs):
            calls.append({"query": query, "passages": list(passages), "model": model_name, **kwargs})
            return list(scores)

        monkeypatch.setattr(reranker.local_reranker, "score_pairs", fake)
        return calls

    async def test_reorders_by_score_top_k_and_keeps_similarity(self, local, monkeypatch):
        calls = self._fake_scorer(monkeypatch, [0.1, 0.9, 0.3, 0.8, 0.2, 0.7])
        chunks = _chunks(6)
        originals = {c.chunk_id: c.similarity_score for c in chunks}
        result = await rerank("질문", chunks, top_k=3)

        assert result.stage == "applied" and result.applied
        assert [c.chunk_id for c in result.chunks] == [2, 4, 6]
        assert result.chunks[0] is chunks[1]
        assert all(c.similarity_score == originals[c.chunk_id] for c in result.chunks)
        assert result.usage is None
        assert result.scores == [0.9, 0.8, 0.7]
        assert all(type(x) is float for x in result.scores)
        assert result.scores == sorted(result.scores, reverse=True)
        assert calls[0]["query"] == "질문"
        assert calls[0]["model"] == "local-test-model"
        assert (calls[0]["device"], calls[0]["batch_size"], calls[0]["max_length"]) == ("cpu", 4, 128)

    async def test_stable_on_ties(self, local, monkeypatch):
        self._fake_scorer(monkeypatch, [0.5, 0.5, 0.9, 0.5, 0.5, 0.1])
        result = await rerank("q", _chunks(6), top_k=4)

        assert [c.chunk_id for c in result.chunks] == [3, 1, 2, 4]

    async def test_passages_include_title_and_all_candidates_scored(self, local, monkeypatch):
        calls = self._fake_scorer(monkeypatch, [0.0] * 6)
        chunks = _chunks(6)
        chunks[1].title = ""
        await rerank("q", chunks, top_k=2)

        passages = calls[0]["passages"]
        assert len(passages) == 6
        assert passages[0] == "문서1\n내용1"
        assert passages[1] == "내용2"

    async def test_disabled_and_skipped_few_unchanged(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("호출되면 안 됨")

        monkeypatch.setattr(reranker.local_reranker, "score_pairs", boom)
        monkeypatch.setattr(
            reranker, "get_settings", lambda: _settings(rerank_provider="local", rerank_enabled=False)
        )
        chunks = _chunks(8)
        off = await rerank("q", chunks, top_k=5)
        assert off.stage == "disabled" and off.chunks == chunks[:5]

        monkeypatch.setattr(reranker, "get_settings", lambda: _settings(rerank_provider="local"))
        few = await rerank("q", _chunks(5), top_k=5)
        assert few.stage == "skipped_few" and not few.applied

    async def test_exception_falls_back_to_original_order(self, local, monkeypatch):
        def fail(*a, **k):
            raise RuntimeError("sentence-transformers 없음")

        monkeypatch.setattr(reranker.local_reranker, "score_pairs", fail)
        chunks = _chunks(8)
        result = await rerank("q", chunks, top_k=5)

        assert result.stage == "fallback:RuntimeError"
        assert not result.applied
        assert result.chunks == chunks[:5]
        assert result.usage is None

    async def test_score_count_mismatch_falls_back(self, local, monkeypatch):
        self._fake_scorer(monkeypatch, [0.1, 0.2])
        chunks = _chunks(8)
        result = await rerank("q", chunks, top_k=5)

        assert result.stage == "fallback:ValueError"
        assert result.chunks == chunks[:5]

    async def test_llm_provider_does_not_call_local_scorer(self, enabled, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("llm 제공자는 로컬 스코어러를 호출하면 안 됨")

        monkeypatch.setattr(reranker.local_reranker, "score_pairs", boom)

        async def fake(model, messages, system, **kwargs):
            return json.dumps({"ranking": [3, 2, 1]}), LLMUsage(model, 1, 1)

        monkeypatch.setattr(reranker, "call_with_model", fake)
        result = await rerank("q", _chunks(8), top_k=3)

        assert result.stage == "applied"
        assert [c.chunk_id for c in result.chunks] == [3, 2, 1]

    async def test_scores_none_on_non_applied_and_llm_paths(self, local, monkeypatch):
        # 실패 fallback
        def fail(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(reranker.local_reranker, "score_pairs", fail)
        assert (await rerank("질문", _chunks(6), top_k=3)).scores is None
        # 후보 수 불일치 fallback
        self._fake_scorer(monkeypatch, [0.1, 0.2])
        assert (await rerank("질문", _chunks(6), top_k=3)).scores is None
        # skipped_few
        assert (await rerank("질문", _chunks(3), top_k=3)).scores is None
        # disabled
        monkeypatch.setattr(
            reranker, "get_settings", lambda: _settings(rerank_provider="local", rerank_enabled=False)
        )
        assert (await rerank("질문", _chunks(6), top_k=3)).scores is None

    async def test_llm_applied_scores_none(self, enabled, monkeypatch):
        async def fake(model, messages, system, **kwargs):
            return json.dumps({"ranking": [3, 2, 1]}), LLMUsage(model, 1, 1)

        monkeypatch.setattr(reranker, "call_with_model", fake)
        result = await rerank("질문", _chunks(6), top_k=3)
        assert result.applied and result.scores is None
