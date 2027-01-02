"""
하이브리드 검색(BM25 + Vector) 유닛 테스트.

RRF 병합 로직과 similarity_score 호환성을 검증합니다.
retrieve() 자체는 외부 의존성(임베딩 API, Chroma, DB)이 있으므로
_rrf_merge()와 핵심 로직을 단위 테스트합니다.
"""

import pytest

from app.core.rag.bm25_index import BM25SearchResult
from app.core.rag.retriever import _rrf_merge, _RRF_K


class TestRRFMerge:

    def test_both_sources_boost(self):
        """양쪽 모두에 등장하는 아이템이 더 높은 RRF 점수를 받습니다."""
        vector = [
            {"chunk_id": 1, "score": 0.9},
            {"chunk_id": 2, "score": 0.7},
            {"chunk_id": 3, "score": 0.5},
        ]
        bm25 = [
            BM25SearchResult(chunk_id=1, bm25_rank=0),
            BM25SearchResult(chunk_id=4, bm25_rank=1),
            BM25SearchResult(chunk_id=2, bm25_rank=2),
        ]
        result = _rrf_merge(vector, bm25, top_k=5)

        ids = [r["chunk_id"] for r in result]
        assert ids[0] == 1  # 양쪽 모두 1위/1위
        assert 1 in ids
        assert 2 in ids
        assert 3 in ids
        assert 4 in ids

    def test_vector_score_preserved(self):
        """vector_score에 원본 cosine 유사도가 보존됩니다."""
        vector = [{"chunk_id": 1, "score": 0.85}]
        bm25 = [BM25SearchResult(chunk_id=1, bm25_rank=0)]

        result = _rrf_merge(vector, bm25, top_k=5)
        assert result[0]["vector_score"] == 0.85

    def test_bm25_only_hit_zero_vector_score(self):
        """BM25에서만 매칭된 아이템은 vector_score=0.0입니다."""
        vector = [{"chunk_id": 1, "score": 0.9}]
        bm25 = [
            BM25SearchResult(chunk_id=1, bm25_rank=0),
            BM25SearchResult(chunk_id=99, bm25_rank=1),
        ]

        result = _rrf_merge(vector, bm25, top_k=5)
        bm25_only = [r for r in result if r["chunk_id"] == 99]
        assert len(bm25_only) == 1
        assert bm25_only[0]["vector_score"] == 0.0

    def test_vector_only_hit(self):
        """벡터에서만 매칭된 아이템도 결과에 포함됩니다."""
        vector = [
            {"chunk_id": 1, "score": 0.9},
            {"chunk_id": 2, "score": 0.6},
        ]
        bm25 = [BM25SearchResult(chunk_id=1, bm25_rank=0)]

        result = _rrf_merge(vector, bm25, top_k=5)
        ids = [r["chunk_id"] for r in result]
        assert 2 in ids

    def test_top_k_respected(self):
        """결과 수가 top_k를 초과하지 않습니다."""
        vector = [{"chunk_id": i, "score": 0.9 - i * 0.1} for i in range(10)]
        bm25 = [BM25SearchResult(chunk_id=i + 10, bm25_rank=i) for i in range(10)]

        result = _rrf_merge(vector, bm25, top_k=3)
        assert len(result) == 3

    def test_empty_vector(self):
        """벡터 결과가 비어있을 때 BM25 결과만 반환됩니다."""
        bm25 = [
            BM25SearchResult(chunk_id=1, bm25_rank=0),
            BM25SearchResult(chunk_id=2, bm25_rank=1),
        ]

        result = _rrf_merge([], bm25, top_k=5)
        assert len(result) == 2
        assert all(r["vector_score"] == 0.0 for r in result)

    def test_empty_bm25(self):
        """BM25 결과가 비어있을 때 벡터 결과만 반환됩니다."""
        vector = [
            {"chunk_id": 1, "score": 0.9},
            {"chunk_id": 2, "score": 0.7},
        ]

        result = _rrf_merge(vector, [], top_k=5)
        assert len(result) == 2
        assert result[0]["vector_score"] == 0.9

    def test_both_empty(self):
        """양쪽 모두 비어있으면 빈 리스트를 반환합니다."""
        result = _rrf_merge([], [], top_k=5)
        assert result == []

    def test_rrf_score_formula(self):
        """RRF 점수가 1/(k+rank+1) 공식을 따릅니다."""
        vector = [{"chunk_id": 1, "score": 0.9}]
        bm25 = [BM25SearchResult(chunk_id=1, bm25_rank=0)]

        result = _rrf_merge(vector, bm25, top_k=5)
        expected_rrf = 1.0 / (_RRF_K + 1) + 1.0 / (_RRF_K + 1)
        assert abs(result[0]["rrf_score"] - expected_rrf) < 1e-10

    def test_duplicate_chunk_ids_in_same_source(self):
        """같은 소스에서 중복 chunk_id는 마지막 값이 사용됩니다."""
        vector = [
            {"chunk_id": 1, "score": 0.9},
            {"chunk_id": 1, "score": 0.7},
        ]

        result = _rrf_merge(vector, [], top_k=5)
        assert len(result) == 1

    def test_ordering_by_rrf_score(self):
        """결과가 RRF 점수 내림차순으로 정렬됩니다."""
        vector = [
            {"chunk_id": 1, "score": 0.5},
            {"chunk_id": 2, "score": 0.9},
        ]
        bm25 = [
            BM25SearchResult(chunk_id=2, bm25_rank=0),
            BM25SearchResult(chunk_id=3, bm25_rank=1),
        ]

        result = _rrf_merge(vector, bm25, top_k=5)
        rrf_scores = [r["rrf_score"] for r in result]
        assert rrf_scores == sorted(rrf_scores, reverse=True)


class TestGrndingCompatibility:
    """BM25-only 히트의 similarity_score가 grounding에 안전한지 검증."""

    def test_bm25_only_below_grounding_threshold(self):
        """BM25-only 히트는 similarity_score=0.0으로 grounding threshold(0.35) 미달."""
        vector = []
        bm25 = [BM25SearchResult(chunk_id=1, bm25_rank=0)]

        result = _rrf_merge(vector, bm25, top_k=5)
        assert result[0]["vector_score"] == 0.0
        assert result[0]["vector_score"] < 0.35

    def test_mixed_results_best_score_from_vector(self):
        """혼합 결과에서 best_score는 벡터 유사도 중 최대값입니다."""
        vector = [{"chunk_id": 1, "score": 0.45}]
        bm25 = [
            BM25SearchResult(chunk_id=1, bm25_rank=0),
            BM25SearchResult(chunk_id=2, bm25_rank=1),
        ]

        result = _rrf_merge(vector, bm25, top_k=5)
        best_vector_score = max(r["vector_score"] for r in result)
        assert best_vector_score == 0.45
        assert best_vector_score >= 0.35


class TestHybridOverfetchFactor:
    """settings.hybrid_overfetch_factor가 하이브리드 경로의 풀 크기와 ACL 재조회 시작 배수를 정한다."""

    def _setup(self, monkeypatch, n_chunks, vector_ids, bm25_ids, factor=None, restricted_ids=()):
        from types import SimpleNamespace

        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session

        from app.core.rag import retriever
        from app.db.models import ChunkSourceType, DocumentChunk

        engine = create_engine("sqlite://")
        DocumentChunk.__table__.create(engine)
        session = Session(engine)
        for cid in range(1, n_chunks + 1):
            session.add(
                DocumentChunk(
                    id=cid,
                    workspace_id="ws",
                    source_type=ChunkSourceType.DOCUMENT,
                    source_id=f"doc-{cid}",
                    content=f"content {cid}",
                    embedding_model="fake",
                    embedding_model_version="v0",
                    vector_id=f"v{cid}",
                    sensitivity_level="restricted" if cid in restricted_ids else "normal",
                )
            )
        session.commit()

        calls = {"vector": [], "bm25": []}

        async def fake_embed(texts, **kwargs):
            return SimpleNamespace(embeddings=[[0.0]])

        def vec_search(emb, workspace_id, top_k):
            calls["vector"].append(top_k)
            return [{"chunk_id": cid, "score": 0.9 - i * 0.001} for i, cid in enumerate(vector_ids)][:top_k]

        def bm25_search(q, ws, db, k):
            calls["bm25"].append(k)
            return [BM25SearchResult(chunk_id=cid, bm25_rank=i) for i, cid in enumerate(bm25_ids)][:k]

        settings = SimpleNamespace(bm25_enabled=True)
        if factor is not None:
            settings.hybrid_overfetch_factor = factor
        monkeypatch.setattr(retriever, "embed_texts", fake_embed)
        monkeypatch.setattr(retriever, "get_settings", lambda: settings)
        monkeypatch.setattr(retriever, "get_vector_store", lambda: SimpleNamespace(search=vec_search))
        monkeypatch.setattr(retriever, "get_bm25_manager", lambda: SimpleNamespace(search=bm25_search))
        monkeypatch.setattr(
            retriever, "_resolve_title_and_author", lambda chunk, db: (f"t{chunk.id}", None)
        )
        return session, calls

    def _run(self, db, top_k, **kwargs):
        import asyncio

        from app.core.rag import retriever

        return asyncio.run(retriever.retrieve("q", "ws", db, top_k=top_k, **kwargs))

    def test_default_pool_is_three_times_top_k(self, monkeypatch):
        # 설정 객체에 필드가 없어도(스텁) 기존 배수 3을 쓴다
        db, calls = self._setup(monkeypatch, 5, [1, 2, 3], [1, 2, 3])
        self._run(db, 2)
        assert calls["vector"] == [6]
        assert calls["bm25"] == [6]

    def test_explicit_default_factor_matches_stub(self, monkeypatch):
        db, calls = self._setup(monkeypatch, 5, [1, 2, 3], [1, 2, 3], factor=3)
        self._run(db, 2)
        assert calls["vector"] == [6]
        assert calls["bm25"] == [6]

    def test_factor_one_pool_equals_top_k(self, monkeypatch):
        db, calls = self._setup(monkeypatch, 5, [1, 2, 3], [1, 2, 3], factor=1)
        self._run(db, 2)
        assert calls["vector"] == [2]
        assert calls["bm25"] == [2]

    # 벡터 1위(chunk 1)는 BM25에 없다. 청크 2·3은 두 목록에 모두 있다.
    # 풀 6: 청크 2 = 1/62 + 1/61, 청크 3 = 1/63 + 1/62가 청크 1의 1/61보다 커서 청크 1이 top 2에서 밀린다.
    # 풀 2: 청크 3이 BM25 2위, 벡터 풀 밖이라 청크 1(1/61)이 청크 3(1/62)보다 앞선다.
    _VECTOR = [1, 2, 3, 4, 5, 6]
    _BM25 = [2, 3, 7, 8, 9, 10]

    def test_vector_only_top_chunk_dropped_with_factor_three(self, monkeypatch):
        db, _ = self._setup(monkeypatch, 10, self._VECTOR, self._BM25, factor=3)
        ids = [c.chunk_id for c in self._run(db, 2)]
        assert ids == [2, 3]

    def test_vector_only_top_chunk_kept_with_factor_one(self, monkeypatch):
        db, _ = self._setup(monkeypatch, 10, self._VECTOR, self._BM25, factor=1)
        ids = [c.chunk_id for c in self._run(db, 2)]
        assert ids == [2, 1]

    def test_acl_refetch_with_factor_one_doubles_to_two(self, monkeypatch):
        from app.core.rag.retriever import AccessFilter

        ids = list(range(1, 31))
        db, calls = self._setup(monkeypatch, 30, ids, ids, factor=1, restricted_ids=set(range(1, 6)))
        result = self._run(db, 5, access=AccessFilter())
        assert calls["vector"] == [5, 10]
        assert calls["bm25"] == [5, 10]
        assert [c.chunk_id for c in result] == [6, 7, 8, 9, 10]


class TestHybridOverfetchFactorSetting:

    def test_default_is_three(self):
        from app.config import Settings

        assert Settings(_env_file=None).hybrid_overfetch_factor == 3

    @pytest.mark.parametrize("value", [0, 13])
    def test_out_of_range_rejected(self, value):
        from pydantic import ValidationError

        from app.config import Settings

        with pytest.raises(ValidationError):
            Settings(_env_file=None, hybrid_overfetch_factor=value)

    @pytest.mark.parametrize("value", [1, 12])
    def test_bounds_accepted(self, value):
        from app.config import Settings

        assert Settings(_env_file=None, hybrid_overfetch_factor=value).hybrid_overfetch_factor == value
