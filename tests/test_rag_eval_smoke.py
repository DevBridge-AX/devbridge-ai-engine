"""
scripts/eval/rag_eval.py --live 경로 오프라인 스모크 테스트 (X2).

유료 실행(실 임베딩: 문서 40건 + 질의 102건) 전에 배관(plumbing)이 깨지지 않았는지만 확인합니다.
임베딩은 결정적 가짜(문자 bigram 해시 벡터)로 대체하며 네트워크/LLM 호출이 없습니다.
검색 품질(recall 등)은 가짜 임베딩이라 의미가 없으므로 단언하지 않고, 구조/매핑/접근 제어만 검증합니다.
"""

import hashlib
import json
import math

import httpx
import pytest

from app.config import get_settings
from app.core.embeddings.embedder import EmbedResult
from app.db.vector_store import get_vector_store
from scripts.eval import rag_eval
from scripts.eval.rag_docset import doc_allowed, load_cases, load_manifest

_DIM = 256
_TOP_K = 5
_REQUIRED_KEYS = {
    "id",
    "category",
    "expected_doc_keys",
    "forbidden_doc_keys",
    "expected_substrings",
    "retrieved",
    "top_similarity",
    "margin",
    "split",
    "origin",
    "seed_id",
    "substring_format",
}
_N_CASES = 102


def _fake_vector(text: str) -> list[float]:
    """문자 bigram을 해시해 _DIM 차원 버킷에 누적하고 L2 정규화합니다(어휘가 겹칠수록 코사인 유사도 상승)."""
    vec = [0.0] * _DIM
    compact = "".join(text.split())
    grams = [compact[i : i + 2] for i in range(len(compact) - 1)] or [compact or " "]
    for gram in grams:
        bucket = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % _DIM
        vec[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


async def _fake_embed_texts(texts, **kwargs):
    return EmbedResult(
        embeddings=[_fake_vector(t) for t in texts],
        embedding_model="fake-embedding",
        embedding_model_version="fake-1",
        total_tokens=0.0,
    )


async def _exploding_embed_texts(texts, **kwargs):
    raise AssertionError("게이트가 닫혀 있으면 임베딩을 호출하면 안 됩니다.")


def _patch_embed(monkeypatch, fake) -> None:
    monkeypatch.setattr("app.pipelines.document_ingestion.embed_texts", fake)
    monkeypatch.setattr("app.core.rag.retriever.embed_texts", fake)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    """_collect_records가 os.environ을 직접 바꾸므로 setenv로 원복을 보장하고, 캐시를 전후로 비웁니다."""
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vs-placeholder"))
    monkeypatch.setenv("METRICS_DIR", str(tmp_path / "metrics-placeholder"))
    monkeypatch.delenv("RUN_LIVE_LLM", raising=False)
    get_settings.cache_clear()
    get_vector_store.cache_clear()
    yield
    get_settings.cache_clear()
    get_vector_store.cache_clear()


@pytest.fixture
def records(monkeypatch):
    import asyncio

    _patch_embed(monkeypatch, _fake_embed_texts)
    return asyncio.run(rag_eval._collect_records(None, _TOP_K))


def test_collect_records_structure(records):
    cases = load_cases()
    assert len(records) == len(cases) == _N_CASES
    assert [r["id"] for r in records] == [c.id for c in cases]
    for record in records:
        assert _REQUIRED_KEYS <= record.keys()
        retrieved = record["retrieved"]
        assert len(retrieved) <= _TOP_K
        assert [r["rank"] for r in retrieved] == list(range(1, len(retrieved) + 1))
        assert all(not r["doc_key"].startswith("unknown:") for r in retrieved)
        assert isinstance(record["top_similarity"], float)
        assert all(isinstance(r["substring_hit"], bool) for r in retrieved)
        assert all(r["substring_hit"] == bool(r["substring_hits"]) for r in retrieved)
        assert all(isinstance(i, int) for r in retrieved for i in r["substring_hits"])
        assert record["substring_format"] == 2
        assert record["split"] is None and record["origin"] is None and record["seed_id"] is None
        # 기본 40건 셋의 note에는 그룹 접두사가 없으므로 doc_group은 키는 있고 값은 None
        assert "doc_group" in record and record["doc_group"] is None
        # 시딩 조건 플래그(기본 off)
        assert record["chunk_context"] is False
        assert record["chunk_context_bm25"] is False
        if len(retrieved) >= 2:
            assert record["margin"] == pytest.approx(retrieved[0]["similarity"] - retrieved[1]["similarity"])
        else:
            assert record["margin"] is None
    # 가짜 임베딩이라도 검색 자체는 동작해야 함(전부 빈 결과면 배관 문제)
    assert any(r["retrieved"] for r in records)


def test_collect_records_acl(records):
    manifest = {e.doc_key: e for e in load_manifest()}
    cases = {c.id: c for c in load_cases()}
    checked = 0
    for record in records:
        if record["category"] not in ("acl_task", "acl_restricted"):
            continue
        case = cases[record["id"]]
        for item in record["retrieved"]:
            assert item["doc_key"] not in record["forbidden_doc_keys"], record["id"]
            assert doc_allowed(manifest[item["doc_key"]], case.access), record["id"]
        checked += 1
    assert checked == 38


def test_no_access_filter_searches_with_full_access(records, monkeypatch):
    import asyncio

    _patch_embed(monkeypatch, _fake_embed_texts)
    off = asyncio.run(rag_eval._collect_records(None, _TOP_K, no_access_filter=True))
    cases = {c.id: c for c in load_cases()}

    assert [r["id"] for r in off] == [r["id"] for r in records]
    assert all("access_filter" not in r for r in records)
    for on_rec, off_rec in zip(records, off):
        case = cases[off_rec["id"]]
        assert off_rec["access_filter"] is False
        # 채점 기준은 케이스 값 그대로
        assert off_rec["forbidden_doc_keys"] == case.forbidden_doc_keys == on_rec["forbidden_doc_keys"]
        if case.access.accessible_task_ids is None and case.access.can_view_restricted:
            assert off_rec["retrieved"] == on_rec["retrieved"], case.id
    leak = {name: rag_eval.compute_metrics(rs, k=_TOP_K)["overall"]["leak_count"] for name, rs in
            (("on", records), ("off", off))}
    assert leak["on"] == 0 and leak["off"] > 0


def test_no_access_filter_cli(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        rag_eval.main(["--from-cache", str(tmp_path / "x.jsonl"), "--no-access-filter"])

    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    for flags, expected in (([], True), (["--no-access-filter"], False)):
        out = tmp_path / f"rag-{expected}.jsonl"
        assert rag_eval.main(["--live", "--limit", "3", "--out", str(out), *flags]) == 0
        meta = json.loads(out.with_name(f"{out.stem}.meta.json").read_text(encoding="utf-8"))
        assert meta["access_filter"] is expected


def _quota_body(quota_id: str, value: str = "100") -> dict:
    """임베딩 API의 429 본문 형태(QuotaFailure)를 흉내 낸다."""
    return {
        "error": {
            "code": 429,
            "details": [
                {"@type": "type.googleapis.com/google.rpc.Help"},
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": quota_id, "quotaValue": value}],
                },
            ],
        }
    }


def _flaky_embed(failures: int, status: int = 429, body: dict | None = None):
    """처음 failures번 호출은 status 응답의 HTTPStatusError를 던지고 이후는 가짜 임베딩에 위임한다."""
    state = {"calls": 0}

    async def flaky(texts, **kwargs):
        state["calls"] += 1
        if state["calls"] <= failures:
            request = httpx.Request("POST", "http://embed.test/v1/embeddings")
            response = (
                httpx.Response(status, request=request, json=body)
                if body is not None
                else httpx.Response(status, request=request)
            )
            raise httpx.HTTPStatusError("error", request=request, response=response)
        return await _fake_embed_texts(texts, **kwargs)

    flaky.state = state
    return flaky


_PER_MINUTE = "EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier"
_PER_DAY = "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"


def test_quota_info_reads_limit_and_daily_flag():
    request = httpx.Request("POST", "http://embed.test/v1/embeddings")
    minute = httpx.Response(429, request=request, json=_quota_body(_PER_MINUTE))
    day = httpx.Response(429, request=request, json=_quota_body(_PER_DAY, "1000"))
    assert rag_eval._quota_info(minute) == (f"{_PER_MINUTE}=100", False)
    assert rag_eval._quota_info(day) == (f"{_PER_DAY}=1000", True)
    assert rag_eval._quota_info(httpx.Response(429, request=request)) == ("", False)
    assert rag_eval._quota_info(httpx.Response(429, request=request, json=["x"])) == ("", False)


def test_embed_retries_per_minute_quota_is_retried(monkeypatch, records, capsys):
    import asyncio

    monkeypatch.setattr(rag_eval, "_EMBED_RETRY_BASE_SECONDS", 0.0)
    _patch_embed(monkeypatch, _flaky_embed(1, body=_quota_body(_PER_MINUTE)))
    stats: dict = {}
    got = asyncio.run(rag_eval._collect_records(None, _TOP_K, embed_retries=2, seeding_stats=stats))
    assert got == records
    assert stats["embed_retry_count"] == 1
    assert f"[{_PER_MINUTE}=100]" in capsys.readouterr().err


def test_embed_retries_daily_quota_is_not_retried(monkeypatch, capsys):
    import asyncio

    monkeypatch.setattr(rag_eval, "_EMBED_RETRY_BASE_SECONDS", 0.0)
    flaky = _flaky_embed(1, body=_quota_body(_PER_DAY, "1000"))
    _patch_embed(monkeypatch, flaky)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(rag_eval._collect_records(None, _TOP_K, embed_retries=5))
    # 재시도 여유가 있어도 한 번만 호출하고 멈춘다
    assert flaky.state["calls"] == 1
    assert "하루 한도" in capsys.readouterr().err


def test_embed_retries_recovers_from_429(monkeypatch, records):
    import asyncio

    monkeypatch.setattr(rag_eval, "_EMBED_RETRY_BASE_SECONDS", 0.0)
    _patch_embed(monkeypatch, _flaky_embed(3))
    stats: dict = {}
    got = asyncio.run(rag_eval._collect_records(None, _TOP_K, embed_retries=3, seeding_stats=stats))
    assert got == records
    assert stats["embed_retry_count"] == 3


def test_embed_retries_zero_does_not_retry(monkeypatch):
    import asyncio

    _patch_embed(monkeypatch, _flaky_embed(1))
    stats: dict = {}
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(rag_eval._collect_records(None, _TOP_K, seeding_stats=stats))
    assert "embed_retry_count" not in stats


def test_embed_retries_exhausted_raises(monkeypatch):
    import asyncio

    monkeypatch.setattr(rag_eval, "_EMBED_RETRY_BASE_SECONDS", 0.0)
    _patch_embed(monkeypatch, _flaky_embed(3))
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(rag_eval._collect_records(None, _TOP_K, embed_retries=2))


def test_embed_retries_ignores_non_429(monkeypatch):
    import asyncio

    monkeypatch.setattr(rag_eval, "_EMBED_RETRY_BASE_SECONDS", 0.0)
    flaky = _flaky_embed(1, status=500)
    _patch_embed(monkeypatch, flaky)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(rag_eval._collect_records(None, _TOP_K, embed_retries=3))


def test_embed_retries_restores_embed_texts(monkeypatch):
    import asyncio

    from app.core.rag import retriever
    from app.pipelines import document_ingestion, git_ingestion

    monkeypatch.setattr(rag_eval, "_EMBED_RETRY_BASE_SECONDS", 0.0)
    modules = (retriever, document_ingestion, git_ingestion)
    git_original = git_ingestion.embed_texts
    _patch_embed(monkeypatch, _fake_embed_texts)
    before = [m.embed_texts for m in modules]
    assert before[2] is git_original
    asyncio.run(rag_eval._collect_records(3, _TOP_K, embed_retries=2))
    assert [m.embed_texts for m in modules] == before
    assert all(a is b for a, b in zip([m.embed_texts for m in modules], before))

    _patch_embed(monkeypatch, _flaky_embed(5))
    before = [m.embed_texts for m in modules]
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(rag_eval._collect_records(3, _TOP_K, embed_retries=1))
    assert all(a is b for a, b in zip([m.embed_texts for m in modules], before))


def test_embed_retries_cli(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        rag_eval.main(["--from-cache", str(tmp_path / "x.jsonl"), "--embed-retries", "2"])
    with pytest.raises(SystemExit):
        rag_eval.main(["--live", "--embed-retries", "-1"])

    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "rag-retries.jsonl"
    assert rag_eval.main(["--live", "--limit", "3", "--out", str(out), "--embed-retries", "2"]) == 0
    meta = json.loads(out.with_name(f"{out.stem}.meta.json").read_text(encoding="utf-8"))
    assert meta["embed_retries"] == 2
    assert meta["embed_retry_count"] == 0


def test_substring_hit_matches_chunk_content(records):
    # 정답 문구가 없는 케이스는 어떤 청크도 substring_hit가 아니어야 하고, 문구가 있는 케이스는 필드가 그대로 기록돼야 함
    cases = {c.id: c for c in load_cases()}
    scored = 0
    for record in records:
        subs = cases[record["id"]].expected_substrings
        assert record["expected_substrings"] == subs
        for r in record["retrieved"]:
            assert all(0 <= i < len(subs) for i in r["substring_hits"]), record["id"]
        if not subs:
            assert not any(r["substring_hit"] for r in record["retrieved"]), record["id"]
        else:
            scored += 1
    assert scored == 8
    # 문구가 있는 케이스 중 일부는 가짜 임베딩으로도 정답 청크가 검색되어 적중해야 함(배관 확인)
    assert any(r["substring_hit"] for rec in records if rec["expected_substrings"] for r in rec["retrieved"])


def test_env_restored_after_collect(records, tmp_path):
    import os

    # _collect_records가 바꾼 경로가 monkeypatch 값이 아니라 이미 정리된 tmp를 가리키더라도,
    # 캐시는 비워져 있어 다음 get_settings()가 현재 환경을 다시 읽어야 합니다.
    assert get_settings.cache_info().currsize == 0
    assert get_vector_store.cache_info().currsize == 0
    assert os.environ["VECTOR_STORE_PATH"]  # 값 자체는 fixture 종료 시 monkeypatch가 원복


def test_cache_roundtrip_and_report(records, tmp_path):
    path = tmp_path / "out" / "rag.jsonl"
    rag_eval.save_cache(path, records)
    loaded = rag_eval.load_cache(path)
    assert loaded == json.loads(json.dumps(records, ensure_ascii=False)) == records

    metrics = rag_eval.compute_metrics(loaded, k=_TOP_K)
    assert {"k", "overall", "categories"} <= metrics.keys()
    assert {"n", "n_scored", "recall_at_k", "mrr", "hit_at_1", "leak_count"} <= metrics["overall"].keys()
    assert metrics["overall"]["n"] == _N_CASES
    assert {"n_chunk_scored", "chunk_hit_at_k", "margin_mean", "margin_min"} <= metrics["overall"].keys()
    assert metrics["overall"]["n_chunk_scored"] == 8
    assert metrics["overall"]["margin_min"] is not None
    assert metrics["overall"]["n_chunk_recall_scored"] == 8
    assert metrics["overall"]["chunk_recall_at_k"] is not None
    assert "splits" not in metrics and "origins" not in metrics
    # leak은 ACL 카테고리만 집계(distractor의 forbidden 노출은 forbidden_exposed_count로 분리)
    assert metrics["overall"]["leak_count"] == 0
    assert "top_similarity_mean" in metrics["categories"]["out_of_corpus"]

    report = rag_eval.render_markdown(metrics)
    assert f"recall@{_TOP_K}" in report
    assert "| overall |" in report
    assert "out_of_corpus top similarity" in report
    assert f"청크 hit@{_TOP_K}" in report and "마진 평균/최소" in report
    assert f"청크 recall@{_TOP_K}" in report


def test_main_live_end_to_end(monkeypatch, tmp_path, capsys):
    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "rag.jsonl"

    assert rag_eval.main(["--live", "--out", str(out)]) == 0

    lines = [line for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == _N_CASES
    stdout = capsys.readouterr().out
    assert f"수집 완료: {_N_CASES}건" in stdout
    assert "| 카테고리 |" in stdout


def test_main_live_custom_manifest_and_cases(monkeypatch, tmp_path, capsys):
    from scripts.eval.rag_docset import DEFAULT_MANIFEST

    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    cases_path = tmp_path / "cases.jsonl"
    default_lines = [line for line in rag_eval.DEFAULT_CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases_path.write_text("\n".join(default_lines[:3]) + "\n", encoding="utf-8")
    out = tmp_path / "rag.jsonl"

    argv = ["--live", "--manifest", str(DEFAULT_MANIFEST), "--cases", str(cases_path), "--out", str(out)]
    assert rag_eval.main(argv) == 0

    assert len(rag_eval.load_cache(out)) == 3
    assert "수집 완료: 3건" in capsys.readouterr().out


def test_main_live_gate_closed(monkeypatch, tmp_path, capsys):
    _patch_embed(monkeypatch, _exploding_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: False)
    out = tmp_path / "rag.jsonl"

    assert rag_eval.main(["--live", "--out", str(out)]) == 1
    assert not out.exists()
    assert "RUN_LIVE_LLM=1" in capsys.readouterr().err


def test_collect_records_rerank_structure(monkeypatch):
    import asyncio

    from app.core.llm.provider import LLMUsage
    from app.core.rag import reranker

    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setenv("RERANK_ENABLED", "true")
    calls = {"n": 0}

    async def fake_call(model, messages, system, **kwargs):
        calls["n"] += 1
        # 후보 10건을 역순(10..1)으로 정렬하라는 응답 -> 상위 5건은 10,9,8,7,6
        return json.dumps({"ranking": list(range(10, 0, -1))}), LLMUsage(model, 1, 1)

    monkeypatch.setattr(reranker, "call_with_model", fake_call)
    records = asyncio.run(rag_eval._collect_records(None, _TOP_K, rerank=True))

    assert len(records) == _N_CASES
    applied = 0
    for record in records:
        assert _REQUIRED_KEYS <= record.keys()
        assert {"reranked", "rerank_stage", "rerank_latency_ms", "rerank_scores"} <= record.keys()
        assert record["rerank_scores"] is None  # LLM 제공자는 점수가 없다
        retrieved, reranked = record["retrieved"], record["reranked"]
        assert len(retrieved) <= 10
        assert [r["rank"] for r in retrieved] == list(range(1, len(retrieved) + 1))
        assert len(reranked) <= _TOP_K
        assert [r["rank"] for r in reranked] == list(range(1, len(reranked) + 1))
        assert set(reranked[0]) == set(retrieved[0]) if reranked else True
        if record["rerank_stage"] == "applied":
            applied += 1
            assert reranked[0]["doc_key"] == retrieved[-1]["doc_key"]
        else:
            assert record["rerank_stage"] == "skipped_few"
            assert reranked == retrieved[:_TOP_K]
    assert applied > 0 and calls["n"] == applied


# ---------------------------------------------------------------------------
# --dump-ranks (벡터/BM25 후보 순위 목록 저장)
# ---------------------------------------------------------------------------

_DUMP_DEPTH = 60
_DUMP_KEYS = {"retrieve_k", "acl_restricted", "vector_ranked", "bm25_ranked"}


@pytest.fixture
def dump_records(monkeypatch):
    import asyncio

    _patch_embed(monkeypatch, _fake_embed_texts)
    return asyncio.run(rag_eval._collect_records(None, _TOP_K, dump_ranks=_DUMP_DEPTH))


def test_dump_ranks_structure(dump_records):
    assert len(dump_records) == _N_CASES
    common = {"doc_key", "chunk_index", "allowed", "substring_hits"}
    for record in dump_records:
        assert _REQUIRED_KEYS <= record.keys() and _DUMP_KEYS <= record.keys()
        assert record["retrieve_k"] == _TOP_K
        assert isinstance(record["acl_restricted"], bool)
        vector, bm25 = record["vector_ranked"], record["bm25_ranked"]
        assert vector and len(vector) <= _DUMP_DEPTH and len(bm25) <= _DUMP_DEPTH
        assert all(set(i) == common | {"score"} for i in vector)
        assert all(set(i) == common | {"rank"} for i in bm25)
        scores = [i["score"] for i in vector]
        assert scores == sorted(scores, reverse=True)
        ranks = [i["rank"] for i in bm25]
        assert all(a < b for a, b in zip(ranks, ranks[1:])) and all(0 <= r < _DUMP_DEPTH for r in ranks)
        assert all(isinstance(r["chunk_index"], int) for r in record["retrieved"])
        for items in (vector, bm25):
            pairs = [(i["doc_key"], i["chunk_index"]) for i in items]
            assert len(pairs) == len(set(pairs)), record["id"]
            assert all(isinstance(i["allowed"], bool) for i in items)
            assert all(not i["doc_key"].startswith("unknown:") for i in items)


def test_dump_ranks_does_not_change_retrieval(records, dump_records):
    def view(record):
        return [(r["doc_key"], r["rank"], r["substring_hits"]) for r in record["retrieved"]]

    assert [r["id"] for r in records] == [r["id"] for r in dump_records]
    for normal, dumped in zip(records, dump_records):
        assert view(normal) == view(dumped), normal["id"]


def test_dump_ranks_access_flags(dump_records):
    restricted_seen = 0
    disallowed_seen = 0
    for record in dump_records:
        items = record["vector_ranked"] + record["bm25_ranked"]
        if not record["acl_restricted"]:
            assert all(i["allowed"] for i in items), record["id"]
            continue
        restricted_seen += 1
        disallowed = {(i["doc_key"], i["chunk_index"]) for i in items if not i["allowed"]}
        disallowed_seen += bool(disallowed)
        for r in record["retrieved"]:
            assert (r["doc_key"], r["chunk_index"]) not in disallowed, record["id"]
    assert restricted_seen > 0
    assert disallowed_seen > 0


def test_dump_ranks_substring_hits_agree_with_retrieved(dump_records):
    compared = 0
    for record in dump_records:
        by_pair = {(r["doc_key"], r["chunk_index"]): r["substring_hits"] for r in record["retrieved"]}
        for item in record["vector_ranked"] + record["bm25_ranked"]:
            pair = (item["doc_key"], item["chunk_index"])
            if pair in by_pair:
                assert item["substring_hits"] == by_pair[pair], record["id"]
                compared += 1
    assert compared > 0


def test_no_dump_has_no_new_keys(records):
    for record in records:
        assert not (_DUMP_KEYS & record.keys())
        assert all("chunk_index" not in r for r in record["retrieved"])


def test_dump_ranks_requires_live(capsys):
    with pytest.raises(SystemExit):
        rag_eval.main(["--dump-ranks"])
    with pytest.raises(SystemExit):
        rag_eval.main(["--dump-ranks", "60"])


def test_dump_ranks_depth_below_minimum(monkeypatch, tmp_path):
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    with pytest.raises(SystemExit):
        rag_eval.main(["--live", "--dump-ranks", "20", "--out", str(tmp_path / "x.jsonl")])


def test_main_live_dump_ranks_meta_and_from_cache(monkeypatch, tmp_path, capsys):
    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "rag-dump.jsonl"

    assert rag_eval.main(["--live", "--dump-ranks", "--out", str(out)]) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["dump_ranks"] == 60 and meta["retrieve_k"] == _TOP_K
    assert isinstance(meta["corpus_chunks"], int) and meta["corpus_chunks"] > 0
    capsys.readouterr()

    # 덤프 캐시도 일반 리포트와 같은 결과를 출력해야 합니다(추가 필드는 무시).
    dumped = rag_eval.load_cache(out)
    assert all(_DUMP_KEYS <= r.keys() for r in dumped)
    stripped = [
        {k: v for k, v in r.items() if k not in _DUMP_KEYS}
        | {"retrieved": [{k: v for k, v in i.items() if k != "chunk_index"} for i in r["retrieved"]]}
        for r in dumped
    ]
    plain = tmp_path / "rag-plain.jsonl"
    rag_eval.save_cache(plain, stripped)
    plain_meta = rag_eval._meta_path(plain)
    plain_meta.write_text(rag_eval._meta_path(out).read_text(encoding="utf-8"), encoding="utf-8")

    assert rag_eval.main(["--from-cache", str(out)]) == 0
    dump_text = capsys.readouterr().out
    assert rag_eval.main(["--from-cache", str(plain)]) == 0
    assert capsys.readouterr().out == dump_text


def test_dump_ranks_records_and_meta_carry_overfetch_factor(monkeypatch, tmp_path, dump_records):
    assert all(r["hybrid_overfetch_factor"] == 3 for r in dump_records)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "rag-dump.jsonl"
    assert rag_eval.main(["--live", "--dump-ranks", "--limit", "3", "--out", str(out)]) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["hybrid_overfetch_factor"] == 3
    assert meta["git_chunk_context_body"] is False


def test_dump_ranks_minimum_depth_follows_overfetch_factor(monkeypatch, tmp_path):
    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    monkeypatch.setenv("HYBRID_OVERFETCH_FACTOR", "1")
    get_settings.cache_clear()
    out = tmp_path / "x.jsonl"
    # 배수 1이면 재조회 후 풀이 retrieve_k x 2라서 그 깊이면 충분하다
    with pytest.raises(SystemExit):
        rag_eval.main(["--live", "--dump-ranks", str(_TOP_K * 2 - 1), "--out", str(out)])
    assert rag_eval.main(["--live", "--dump-ranks", str(_TOP_K * 2), "--limit", "3", "--out", str(out)]) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["hybrid_overfetch_factor"] == 1
    assert all(r["hybrid_overfetch_factor"] == 1 for r in rag_eval.load_cache(out))


def test_main_live_without_dump_meta_has_no_dump_keys(monkeypatch, tmp_path):
    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "rag.jsonl"
    assert rag_eval.main(["--live", "--limit", "3", "--out", str(out)]) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert not ({"dump_ranks", "retrieve_k", "corpus_chunks"} & meta.keys())


def test_main_dump_ranks_requires_bm25(monkeypatch, tmp_path, capsys):
    _patch_embed(monkeypatch, _exploding_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    monkeypatch.setenv("BM25_ENABLED", "false")
    get_settings.cache_clear()
    out = tmp_path / "x.jsonl"
    assert rag_eval.main(["--live", "--dump-ranks", "--out", str(out)]) == 1
    assert "BM25_ENABLED" in capsys.readouterr().err
    assert not out.exists()


def test_dump_ranks_rerank_structure(monkeypatch):
    import asyncio

    from app.core.llm.provider import LLMUsage
    from app.core.rag import reranker

    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setenv("RERANK_ENABLED", "true")

    async def fake_call(model, messages, system, **kwargs):
        return json.dumps({"ranking": list(range(10, 0, -1))}), LLMUsage(model, 1, 1)

    monkeypatch.setattr(reranker, "call_with_model", fake_call)
    records = asyncio.run(rag_eval._collect_records(None, _TOP_K, rerank=True, dump_ranks=60))

    assert len(records) == _N_CASES
    for record in records:
        assert record["retrieve_k"] == 10
        assert _DUMP_KEYS <= record.keys()
        assert all(isinstance(r["chunk_index"], int) for r in record["retrieved"])
        assert all(isinstance(r["chunk_index"], int) for r in record["reranked"])


# ---------------------------------------------------------------------------
# --pool-sim (오프라인 풀·병합 모의)
# ---------------------------------------------------------------------------


def test_pool_sim_consistency_with_retrieve(dump_records):
    from scripts.eval import rag_pool_sim

    assert rag_pool_sim.consistency(dump_records) == []
    # 접근 제한 케이스가 검증 대상에 포함됐는지 확인한다. 기본 40건 셋은 청크가 적어 첫 풀이 차지 않으므로
    # 재조회 경로는 이 셋에서 실행되지 않으며, 그 경로는 tests/test_rag_pool_sim.py의 합성 케이스가 검증한다.
    assert any(r["acl_restricted"] for r in dump_records)


def test_pool_sim_consistency_with_rerank_dump(monkeypatch):
    import asyncio

    from app.core.llm.provider import LLMUsage
    from app.core.rag import reranker
    from scripts.eval import rag_pool_sim

    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setenv("RERANK_ENABLED", "true")

    async def fake_call(model, messages, system, **kwargs):
        return json.dumps({"ranking": list(range(10, 0, -1))}), LLMUsage(model, 1, 1)

    monkeypatch.setattr(reranker, "call_with_model", fake_call)
    records = asyncio.run(rag_eval._collect_records(None, _TOP_K, rerank=True, dump_ranks=60))
    assert all(r["retrieve_k"] == 10 for r in records)
    assert rag_pool_sim.consistency(records) == []


def test_pool_sim_flag_validation(tmp_path):
    with pytest.raises(SystemExit):
        rag_eval.main(["--pool-sim"])
    with pytest.raises(SystemExit):
        rag_eval.main(["--include-holdout", "--from-cache", str(tmp_path / "x.jsonl")])
    with pytest.raises(SystemExit):
        rag_eval.main(["--live", "--pool-sim"])


def test_pool_sim_plain_cache_returns_2(records, tmp_path, capsys):
    path = tmp_path / "plain.jsonl"
    rag_eval.save_cache(path, records)
    assert rag_eval.main(["--from-cache", str(path), "--pool-sim"]) == 2
    captured = capsys.readouterr()
    assert "--dump-ranks" in captured.err and captured.out == ""


def test_pool_sim_on_dump_cache(dump_records, tmp_path, capsys):
    path = tmp_path / "dump.jsonl"
    rag_eval.save_cache(path, dump_records)
    assert rag_eval.main(["--from-cache", str(path), "--pool-sim"]) == 0
    out = capsys.readouterr().out
    assert f"일치 검사: {_N_CASES}건 중 불일치 0건" in out
    assert "| current |" in out
    # 메타가 없으면 가장 긴 목록 길이로 깊이를 추정한다
    assert "기록 깊이 60" in out


def test_pool_sim_matches_retrieve_on_acl_refetch(monkeypatch, tmp_path):
    """접근 제한 재조회(풀 2배)가 실제로 일어나는 조건에서도 모의 결과가 retrieve와 같아야 한다.

    기본 40건 셋은 재조회를 타지 않으므로, 앞의 3건만 남기고 나머지 문서를 restricted로 바꾼 manifest를 쓴다.
    """
    import asyncio

    from scripts.eval import rag_pool_sim as sim
    from scripts.eval.rag_docset import DEFAULT_CASES, DEFAULT_MANIFEST

    docs = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    for i, doc in enumerate(docs):
        doc["file"] = str(DEFAULT_MANIFEST.parent / doc["file"])
        if i >= 3:
            doc["sensitivity_level"] = "restricted"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")

    lines = []
    for line in DEFAULT_CASES.read_text(encoding="utf-8").splitlines()[:12]:
        case = json.loads(line)
        case["access"] = {"accessible_task_ids": None, "can_view_restricted": False}
        lines.append(json.dumps(case, ensure_ascii=False))
    cases = tmp_path / "cases.jsonl"
    cases.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _patch_embed(monkeypatch, _fake_embed_texts)
    records = asyncio.run(
        rag_eval._collect_records(None, _TOP_K, manifest_path=manifest, cases_path=cases, dump_ranks=_DUMP_DEPTH)
    )

    def pairs(items):
        return [(i["doc_key"], i["chunk_index"]) for i in items]

    refetched = changed = 0
    for record in records:
        vector, bm25 = record["vector_ranked"], record["bm25_ranked"]
        pool = _TOP_K * 3
        first = sim.fuse(vector, bm25, pool=pool, top_k=_TOP_K)
        page_full = len(vector[:pool]) >= pool or sum(1 for i in bm25 if i["rank"] < pool) >= pool
        if record["acl_restricted"] and len(first) < _TOP_K and page_full:
            refetched += 1
            changed += pairs(first) != pairs(sim.fuse(vector, bm25, pool=pool * 2, top_k=_TOP_K))
    assert refetched > 0 and changed > 0
    assert sim.consistency(records) == []


def test_main_live_rerank_local_meta_without_api_key(monkeypatch, tmp_path):
    """RERANK_PROVIDER=local이면 리랭크에 API가 필요 없고, 메타에 제공자·실사용 모델·후보 수가 남는다."""
    from app.core.rag import local_reranker

    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setenv("RERANK_ENABLED", "true")
    monkeypatch.setenv("RERANK_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_RERANK_MODEL", "fake/reranker")
    monkeypatch.setenv("GMS_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("RUN_LIVE_LLM", "1")
    get_settings.cache_clear()
    monkeypatch.setattr(
        local_reranker, "score_pairs", lambda q, passages, model, **kw: [float(i) for i in range(len(passages))]
    )
    out = tmp_path / "rag.jsonl"

    # _live_enabled를 패치하지 않아 실제 게이트(키 없음 + 로컬 임베딩)를 통과해야 한다.
    assert rag_eval.main(["--live", "--limit", "3", "--rerank", "--out", str(out)]) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["rerank"] is True
    assert meta["rerank_provider"] == "local"
    assert meta["rerank_model"] == "fake/reranker"
    assert meta["rerank_candidates"] == get_settings().rerank_candidates
    records = rag_eval.load_cache(out)
    assert any(r["rerank_stage"] == "applied" for r in records)
    for r in records:
        if r["rerank_stage"] == "applied":
            assert isinstance(r["rerank_scores"], list) and len(r["rerank_scores"]) == len(r["reranked"])
            assert r["rerank_scores"] == sorted(r["rerank_scores"], reverse=True)
        else:
            assert r["rerank_scores"] is None


def test_main_live_without_rerank_meta_has_no_rerank_keys(monkeypatch, tmp_path):
    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "rag.jsonl"

    assert rag_eval.main(["--live", "--limit", "3", "--out", str(out)]) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["rerank"] is False
    assert not ({"rerank_provider", "rerank_model", "rerank_candidates"} & meta.keys())


# ---------------------------------------------------------------------------
# --query-transform (질의 변환 검색 결과 수집)
# ---------------------------------------------------------------------------


def _fake_transform_factory(mode: str):
    from app.core.llm.provider import LLMUsage
    from app.core.rag.query_transform import QueryTransformResult

    async def fake_transform(query):
        if mode == "hyde":
            return QueryTransformResult([query], f"{query}에 대한 설명 단락", "applied", 1.0, LLMUsage("m", 1, 1))
        return QueryTransformResult([query, f"{query} 안내", f"{query} 방법"], None, "applied", 1.0, LLMUsage("m", 1, 1))

    return fake_transform


def _patch_transform(monkeypatch, mode: str) -> None:
    from app.core.rag import query_transform

    monkeypatch.setenv("QUERY_TRANSFORM_MODE", mode)
    monkeypatch.setattr(query_transform, "transform", _fake_transform_factory(mode))
    get_settings.cache_clear()


@pytest.mark.parametrize("mode", ["multi_query", "hyde"])
def test_collect_records_query_transform_structure(monkeypatch, mode):
    import asyncio

    _patch_embed(monkeypatch, _fake_embed_texts)
    _patch_transform(monkeypatch, mode)
    records = asyncio.run(rag_eval._collect_records(5, _TOP_K, query_transform=True))

    assert len(records) == 5
    for record in records:
        assert _REQUIRED_KEYS <= record.keys()
        assert {"transformed", "query_transform_stage", "query_transform_latency_ms", "query_variants"} <= record.keys()
        assert record["query_transform_stage"] == "applied"
        transformed = record["transformed"]
        assert [r["rank"] for r in transformed] == list(range(1, len(transformed) + 1))
        assert len(transformed) <= _TOP_K
        if transformed:
            assert set(transformed[0]) == set(record["retrieved"][0])
        if mode == "multi_query":
            assert len(record["query_variants"]) == 2
        else:
            assert len(record["query_variants"]) == 1
        assert "reranked" not in record


def test_collect_records_without_query_transform_unchanged(monkeypatch):
    import asyncio

    _patch_embed(monkeypatch, _fake_embed_texts)
    records = asyncio.run(rag_eval._collect_records(3, _TOP_K))
    for record in records:
        assert not ({"transformed", "query_transform_stage", "query_transform_latency_ms", "query_variants"} & record.keys())


def test_main_live_query_transform_meta_and_report(monkeypatch, tmp_path, capsys):
    _patch_embed(monkeypatch, _fake_embed_texts)
    _patch_transform(monkeypatch, "multi_query")
    monkeypatch.setenv("QUERY_TRANSFORM_VARIANTS", "2")
    get_settings.cache_clear()
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "rag.jsonl"

    assert rag_eval.main(["--live", "--limit", "3", "--query-transform", "--out", str(out)]) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["query_transform_mode"] == "multi_query"
    assert meta["query_transform_model"] == get_settings().query_transform_model
    assert meta["query_transform_variants"] == 2
    records = rag_eval.load_cache(out)
    assert all("transformed" in r for r in records)
    printed = capsys.readouterr().out
    assert "변환 (transformed)" in printed and "차이 (변환 - 기준선)" in printed

    # --from-cache로도 같은 표가 나온다.
    assert rag_eval.main(["--from-cache", str(out)]) == 0
    assert "변환 (transformed)" in capsys.readouterr().out


def test_main_live_query_transform_requires_mode(monkeypatch, tmp_path, capsys):
    _patch_embed(monkeypatch, _exploding_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    monkeypatch.delenv("QUERY_TRANSFORM_MODE", raising=False)
    get_settings.cache_clear()
    out = tmp_path / "rag.jsonl"

    assert rag_eval.main(["--live", "--limit", "2", "--query-transform", "--out", str(out)]) == 1
    assert "QUERY_TRANSFORM_MODE" in capsys.readouterr().err
    assert not out.exists()


def test_query_transform_requires_live(capsys):
    with pytest.raises(SystemExit):
        rag_eval.main(["--query-transform"])
    assert "--live" in capsys.readouterr().err


def test_main_live_without_query_transform_meta_has_no_keys(monkeypatch, tmp_path):
    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "rag.jsonl"

    assert rag_eval.main(["--live", "--limit", "2", "--out", str(out)]) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert not ({"query_transform_mode", "query_transform_model", "query_transform_variants"} & meta.keys())


def test_query_transform_with_rerank_reranks_transformed_candidates(monkeypatch):
    import asyncio

    from app.core.llm.provider import LLMUsage
    from app.core.rag import reranker

    _patch_embed(monkeypatch, _fake_embed_texts)
    _patch_transform(monkeypatch, "multi_query")
    monkeypatch.setenv("RERANK_ENABLED", "true")
    get_settings.cache_clear()

    async def fake_call(model, messages, system, **kwargs):
        return json.dumps({"ranking": list(range(10, 0, -1))}), LLMUsage(model, 1, 1)

    monkeypatch.setattr(reranker, "call_with_model", fake_call)
    records = asyncio.run(rag_eval._collect_records(6, _TOP_K, rerank=True, query_transform=True))

    applied = 0
    for record in records:
        assert {"transformed", "reranked", "rerank_stage", "query_transform_stage"} <= record.keys()
        transformed, reranked = record["transformed"], record["reranked"]
        assert len(transformed) <= 10
        if record["rerank_stage"] == "applied":
            applied += 1
            assert reranked[0]["doc_key"] == transformed[-1]["doc_key"]
        else:
            assert reranked == transformed[:_TOP_K]
    assert applied > 0


# ---------------------------------------------------------------------------
# --query-transform-file (모델 출력 파일로 질의 변환 재생)
# ---------------------------------------------------------------------------


def test_main_live_query_transform_file_replays_without_llm(monkeypatch, tmp_path, capsys):
    from app.core.rag import query_transform

    _patch_embed(monkeypatch, _fake_embed_texts)
    monkeypatch.setenv("QUERY_TRANSFORM_MODE", "multi_query")
    monkeypatch.setenv("QUERY_TRANSFORM_VARIANTS", "2")
    get_settings.cache_clear()
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)

    async def exploding_llm(*args, **kwargs):  # 파일 재생이 이 함수를 대체해야 한다
        raise AssertionError("질의 변환 파일을 쓰면 모델을 호출하면 안 됩니다.")

    monkeypatch.setattr(query_transform, "call_with_model", exploding_llm)

    cases = load_cases()[:3]
    tf = tmp_path / "transform.jsonl"
    # 세 번째 질문은 일부러 파일에 넣지 않아 fallback 경로도 확인한다.
    rows = [
        {"mode": "multi_query", "question": c.question, "raw": f"{c.question} 안내\n{c.question} 방법", "model": "offline-m"}
        for c in cases[:2]
    ]
    tf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "rag.jsonl"

    assert rag_eval.main(
        ["--live", "--limit", "3", "--query-transform", "--query-transform-file", str(tf), "--out", str(out)]
    ) == 0
    assert query_transform.call_with_model is exploding_llm
    records = rag_eval.load_cache(out)
    assert [r["query_transform_stage"] for r in records] == ["applied", "applied", "fallback:LookupError"]
    assert all("transformed" in r for r in records)
    assert len(records[0]["query_variants"]) == 2 and records[2]["query_variants"] == []

    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["query_transform_source"] == "file"
    assert meta["query_transform_file_sha256"] == hashlib.sha256(tf.read_bytes()).hexdigest()
    assert meta["query_transform_file_models"] == ["offline-m"]
    assert meta["query_transform_model"] == "offline-m"
    assert "적중 2건, 없음 1건" in capsys.readouterr().err


def test_query_transform_file_requires_query_transform(tmp_path, capsys):
    with pytest.raises(SystemExit):
        rag_eval.main(["--live", "--query-transform-file", str(tmp_path / "x.jsonl")])
    assert "--query-transform" in capsys.readouterr().err
