"""
app/core/rag/query_transform.py 유닛 테스트. call_with_model은 mock으로 대체합니다(네트워크 호출 없음).
"""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from app.core.llm.provider import LLMUsage
from app.core.rag import query_transform
from app.core.rag.query_transform import parse_hyde_text, parse_variants, transform

_Q = "배포 v2.3 절차 알려줘"


def _settings(**overrides):
    base = dict(
        query_transform_mode="multi_query",
        query_transform_model="gemini-test",
        query_transform_variants=3,
        query_transform_timeout_seconds=1.5,
        query_transform_max_tokens=123,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _install(monkeypatch, *, text=None, exc=None, **settings):
    calls: list[dict] = []

    async def fake_call(model, messages, system, **kwargs):
        calls.append({"model": model, "messages": messages, "system": system, **kwargs})
        if exc is not None:
            raise exc
        return text, LLMUsage(model, 11, 7)

    monkeypatch.setattr(query_transform, "get_settings", lambda: _settings(**settings))
    monkeypatch.setattr(query_transform, "call_with_model", fake_call)
    return calls


def _run(coro):
    return asyncio.run(coro)


class TestParseVariants:

    def test_strips_numbering_bullets_quotes(self):
        text = '1. "배포 절차 v2.3 안내"\n- 배포 v2.3 방법\n* `v2.3 배포 순서`\n3) v2.3 릴리스 절차'
        assert parse_variants(text, _Q, 5) == [
            "배포 절차 v2.3 안내",
            "배포 v2.3 방법",
            "v2.3 배포 순서",
            "v2.3 릴리스 절차",
        ]

    def test_drops_original_duplicates_and_empty(self):
        text = f"\n{_Q}\n  배포  V2.3  절차 알려줘 \nA 질의\n\na 질의\nB 질의\n"
        assert parse_variants(text, _Q, 5) == ["A 질의", "B 질의"]

    def test_caps_count_and_length(self):
        text = "\n".join(f"질의{i}" for i in range(10)) + "\n" + "가" * 500
        assert parse_variants(text, _Q, 3) == ["질의0", "질의1", "질의2"]
        assert len(parse_variants("가" * 500, _Q, 3)[0]) == 300

    def test_nothing_usable(self):
        assert parse_variants("\n  \n", _Q, 3) == []
        assert parse_variants(_Q, _Q, 3) == []


class TestParseHyde:

    def test_strip_and_cap(self):
        assert parse_hyde_text('  "배포는 절차대로 한다."  ') == "배포는 절차대로 한다."
        assert len(parse_hyde_text("가" * 1000)) == 600

    def test_empty_is_none(self):
        assert parse_hyde_text("  \n ") is None
        assert parse_hyde_text("") is None


class TestTransform:

    def test_off_makes_no_call(self, monkeypatch):
        calls = _install(monkeypatch, text="x", query_transform_mode="off")
        result = _run(transform(_Q))
        assert calls == []
        assert (result.queries, result.hyde_text, result.stage, result.latency_ms, result.usage) == (
            [_Q],
            None,
            "disabled",
            0.0,
            None,
        )

    def test_multi_query_applied_original_first(self, monkeypatch):
        calls = _install(monkeypatch, text="1. 변형 A\n2. 변형 B\n" + _Q + "\n- 변형 A\n변형 C\n변형 D")
        result = _run(transform(_Q))
        assert result.stage == "applied"
        assert result.queries == [_Q, "변형 A", "변형 B", "변형 C"]
        assert result.hyde_text is None
        assert result.usage.prompt_tokens == 11
        assert len(calls) == 1
        call = calls[0]
        assert call["model"] == "gemini-test"
        assert call["purpose"] == "query_transform"
        assert call["max_tokens"] == 123
        assert call["timeout"] == 1.5
        assert call["messages"] == [{"role": "user", "content": _Q}]
        assert "3개" in call["system"]

    def test_hyde_applied(self, monkeypatch):
        calls = _install(monkeypatch, text='  "v2.3 배포는 승인 후 진행한다."  ', query_transform_mode="hyde")
        result = _run(transform(_Q))
        assert result.stage == "applied"
        assert result.queries == [_Q]
        assert result.hyde_text == "v2.3 배포는 승인 후 진행한다."
        assert calls[0]["purpose"] == "query_transform"
        assert calls[0]["system"] == query_transform.HYDE_SYSTEM_PROMPT

    @pytest.mark.parametrize("mode", ["multi_query", "hyde"])
    def test_empty_output_falls_back_keeping_usage(self, monkeypatch, mode):
        _install(monkeypatch, text="  \n ", query_transform_mode=mode)
        result = _run(transform(_Q))
        assert result.stage == "fallback:parse"
        assert result.queries == [_Q]
        assert result.hyde_text is None
        assert result.usage is not None

    def test_only_original_returned_is_parse_fallback(self, monkeypatch):
        _install(monkeypatch, text=_Q)
        assert _run(transform(_Q)).stage == "fallback:parse"

    @pytest.mark.parametrize("mode", ["multi_query", "hyde"])
    def test_timeout(self, monkeypatch, mode):
        _install(monkeypatch, exc=asyncio.TimeoutError(), query_transform_mode=mode)
        result = _run(transform(_Q))
        assert result.stage == "fallback:timeout"
        assert result.queries == [_Q] and result.hyde_text is None and result.usage is None

    def test_http_error(self, monkeypatch):
        request = httpx.Request("POST", "http://x")
        response = httpx.Response(429, request=request)
        _install(monkeypatch, exc=httpx.HTTPStatusError("e", request=request, response=response))
        result = _run(transform(_Q))
        assert result.stage == "fallback:http_429"
        assert result.queries == [_Q]

    def test_generic_exception(self, monkeypatch):
        _install(monkeypatch, exc=RuntimeError("boom"))
        result = _run(transform(_Q))
        assert result.stage == "fallback:RuntimeError"
        assert result.queries == [_Q] and result.hyde_text is None
