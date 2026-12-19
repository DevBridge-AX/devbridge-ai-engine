"""
retriever.retrieve_multi 테스트. retrieve는 mock으로 대체합니다(DB·임베딩 호출 없음).
"""

import asyncio

from app.core.rag import retriever
from app.core.rag.retriever import AccessFilter, RetrievedChunk


def _c(cid: int, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        source_type="document",
        source_id=cid * 10,
        title=f"t{cid}",
        content=f"c{cid}",
        similarity_score=score,
    )


def _install(monkeypatch, per_query: dict[str, list[RetrievedChunk]]):
    calls: list[dict] = []

    async def fake_retrieve(query, workspace_id, db, top_k=5, access=None, timer=None, query_embedding=None):
        calls.append(
            {"query": query, "ws": workspace_id, "top_k": top_k, "access": access, "timer": timer, "emb": query_embedding}
        )
        return per_query[query]

    monkeypatch.setattr(retriever, "retrieve", fake_retrieve)
    return calls


def _run(**kwargs):
    return asyncio.run(retriever.retrieve_multi(**kwargs))


def test_single_query_delegates_unchanged(monkeypatch):
    result_list = [_c(1, 0.9), _c(2, 0.8)]
    calls = _install(monkeypatch, {"a": result_list})
    out = _run(queries=["a"], workspace_id="ws", db=None, top_k=4, query_embedding=[0.1])
    assert out is result_list or out == result_list
    assert all(x is y for x, y in zip(out, result_list))
    assert calls == [{"query": "a", "ws": "ws", "top_k": 4, "access": None, "timer": None, "emb": [0.1]}]


def test_rrf_fusion_order_hand_computed(monkeypatch):
    k = retriever._RRF_K
    # a: [1,2,3], b: [3,4,1], c: [4,5]
    _install(
        monkeypatch,
        {
            "a": [_c(1, 0.9), _c(2, 0.8), _c(3, 0.7)],
            "b": [_c(3, 0.6), _c(4, 0.5), _c(1, 0.4)],
            "c": [_c(4, 0.3), _c(5, 0.2)],
        },
    )
    # 1: 1/(k+1)+1/(k+3), 3: 1/(k+3)+1/(k+1) (동점), 4: 1/(k+2)+1/(k+1), 2: 1/(k+2), 5: 1/(k+2)
    # 순서: 4(가장 큼) > 1 = 3 (최고 순위 0 동률, 처음 등장 1이 먼저) > 2 = 5 (최고 순위 1 동률, 2가 먼저)
    out = _run(queries=["a", "b", "c"], workspace_id="ws", db=None, top_k=5)
    assert 1 / (k + 2) + 1 / (k + 1) > 1 / (k + 1) + 1 / (k + 3)
    assert [c.chunk_id for c in out] == [4, 1, 3, 2, 5]
    # top_k로 자른다
    out3 = _run(queries=["a", "b", "c"], workspace_id="ws", db=None, top_k=3)
    assert [c.chunk_id for c in out3] == [4, 1, 3]


def test_duplicate_chunk_once_with_max_similarity(monkeypatch):
    _install(monkeypatch, {"a": [_c(1, 0.4), _c(2, 0.3)], "b": [_c(1, 0.9)]})
    out = _run(queries=["a", "b"], workspace_id="ws", db=None, top_k=5)
    assert [c.chunk_id for c in out] == [1, 2]
    assert out[0].similarity_score == 0.9
    assert out[1].similarity_score == 0.3


def test_ties_are_deterministic(monkeypatch):
    # 서로 다른 목록의 1위끼리: 점수·최고 순위가 같으면 처음 등장한 순서
    _install(monkeypatch, {"a": [_c(7, 0.1)], "b": [_c(3, 0.9)], "c": [_c(5, 0.5)]})
    first = [c.chunk_id for c in _run(queries=["a", "b", "c"], workspace_id="ws", db=None, top_k=3)]
    second = [c.chunk_id for c in _run(queries=["a", "b", "c"], workspace_id="ws", db=None, top_k=3)]
    assert first == second == [7, 3, 5]


def test_access_timer_topk_passed_and_embedding_only_first(monkeypatch):
    calls = _install(monkeypatch, {"a": [_c(1, 0.9)], "b": [_c(2, 0.8)], "c": [_c(3, 0.7)]})
    access = AccessFilter(accessible_task_ids=["t1"], can_view_restricted=False)
    timer = object()
    _run(
        queries=["a", "b", "c"],
        workspace_id="ws",
        db=None,
        top_k=2,
        access=access,
        timer=timer,
        query_embedding=[0.5],
    )
    assert [c["query"] for c in calls] == ["a", "b", "c"]
    assert all(c["access"] is access and c["timer"] is timer and c["top_k"] == 2 for c in calls)
    assert [c["emb"] for c in calls] == [[0.5], None, None]
