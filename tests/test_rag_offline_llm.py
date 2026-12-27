"""
scripts/eval/rag_offline_llm.py 단위 테스트. 네트워크·모델 호출이 없습니다.
"""

import asyncio
import json

import pytest

from app.config import get_settings
from app.core.rag import query_transform
from scripts.eval import rag_offline_llm as off


def _write(path, rows):
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setenv("QUERY_TRANSFORM_MODE", "multi_query")
    monkeypatch.setenv("QUERY_TRANSFORM_VARIANTS", "2")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _rows():
    return [
        {"mode": "multi_query", "question": "Q1", "raw": "- 변형 하나\n- 변형 둘", "model": "m-a", "id": "c1"},
        {"mode": "hyde", "question": "Q1", "raw": "  \"가상 문서 단락\"  ", "model": "m-b"},
        "",
    ]


def test_load_transform_file_filters_mode(tmp_path):
    path = tmp_path / "t.jsonl"
    _write(path, _rows())
    assert off.load_transform_file(path, "multi_query") == {"Q1": ("- 변형 하나\n- 변형 둘", "m-a")}
    assert set(off.load_transform_file(path, "hyde")) == {"Q1"}


def test_load_transform_file_rejects_duplicate_and_malformed(tmp_path):
    path = tmp_path / "t.jsonl"
    row = {"mode": "hyde", "question": "Q", "raw": "x", "model": "m"}
    _write(path, [row, row])
    with pytest.raises(ValueError, match="중복"):
        off.load_transform_file(path, "hyde")
    assert off.load_transform_file(path, "multi_query") == {}  # 다른 모드에서는 중복이 아니다

    _write(path, [row, "{not json"])
    with pytest.raises(ValueError, match=":2:"):
        off.load_transform_file(path, "hyde")
    _write(path, [{"mode": "hyde", "question": "Q"}])
    with pytest.raises(ValueError, match=":1:.*raw"):
        off.load_transform_file(path, "hyde")
    _write(path, [{"mode": "other", "question": "Q", "raw": "x", "model": "m"}])
    with pytest.raises(ValueError, match="mode"):
        off.load_transform_file(path, "hyde")


def test_prompt_key_is_stable_and_sensitive():
    msgs = [{"role": "user", "content": "질문"}]
    key = off.prompt_key("시스템", msgs)
    assert key == off.prompt_key("시스템", [{"content": "질문", "role": "user"}])  # 키 순서 무관
    assert len(key) == 64
    assert key != off.prompt_key("시스템2", msgs)
    assert key != off.prompt_key("시스템", [{"role": "user", "content": "질문2"}])


def test_transform_patch_multi_query_hyde_miss_and_restore(tmp_path, monkeypatch):
    path = tmp_path / "t.jsonl"
    _write(path, _rows())
    original = query_transform.call_with_model

    with off.patch_query_transform_from_file(path) as stats:
        assert query_transform.call_with_model is not original
        result = asyncio.run(query_transform.transform("Q1"))
        assert result.stage == "applied"
        assert result.queries == ["Q1", "변형 하나", "변형 둘"]
        assert result.usage.model == "m-a" and result.usage.prompt_tokens == 0

        miss = asyncio.run(query_transform.transform("없는 질문"))
        assert miss.stage == "fallback:LookupError" and miss.queries == ["없는 질문"]

        monkeypatch.setenv("QUERY_TRANSFORM_MODE", "hyde")
        get_settings.cache_clear()
        hyde = asyncio.run(query_transform.transform("Q1"))
        assert hyde.stage == "applied" and hyde.hyde_text == "가상 문서 단락"
    assert (stats.hits, stats.misses) == (2, 1)
    assert stats.sorted_models == ["m-a", "m-b"]
    assert stats.sha256 == off.file_sha256(path)
    assert query_transform.call_with_model is original


def test_answers_file_duplicate_key(tmp_path):
    path = tmp_path / "a.jsonl"
    row = {"key": "k", "answer": "a", "model": "m"}
    _write(path, [row, row])
    with pytest.raises(ValueError, match="중복"):
        off.load_answers_file(path)


def test_export_and_replay_patch_protocol_and_restore(tmp_path):
    from app.core.llm import provider

    orig_stream, orig_judge = provider.call_main_stream, provider.call_grounding
    msgs = [{"role": "user", "content": "q"}]

    async def drain(gen):
        return [item async for item in gen]

    with off.export_prompts_patch() as export:
        items = asyncio.run(drain(provider.call_main_stream(msgs, "sys", max_tokens=7)))
        with pytest.raises(RuntimeError, match="grounding judge disabled"):
            asyncio.run(provider.call_grounding("p"))
    assert items[0] == (off.PENDING_TEXT, None)
    assert items[1][0] is None and items[1][1].model == "offline-export"
    assert export.records == [
        {"key": off.prompt_key("sys", msgs), "system_prompt": "sys", "messages": msgs, "max_tokens": 7}
    ]

    path = tmp_path / "a.jsonl"
    _write(path, [{"key": off.prompt_key("sys", msgs), "answer": "답", "model": "m-x"}])
    with off.replay_answers_patch(path) as stats:
        items = asyncio.run(drain(provider.call_main_stream(msgs, "sys")))
        assert items[0] == ("답", None) and items[1][1].model == "m-x"
        with pytest.raises(LookupError, match="no offline answer for prompt key"):
            asyncio.run(drain(provider.call_main_stream(msgs, "other")))
    assert (stats.hits, stats.misses) == (1, 1)
    assert provider.call_main_stream is orig_stream and provider.call_grounding is orig_judge
