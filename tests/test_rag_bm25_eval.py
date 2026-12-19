"""
BM25 단독 평가(--bm25-only), 저장된 벡터 순위와의 병합(--fuse-with), --structure-report 테스트.

모두 오프라인이며 임베딩은 결정적 가짜로 대체합니다. 파일은 tmp_path에만 만듭니다.
"""

import asyncio
import copy
import dataclasses
import hashlib
import json
import math

import pytest

from app.config import get_settings
from app.core.embeddings.embedder import EmbedResult
from app.core.rag.chunker import chunk_document
from app.core.rag.tokenizer import tokenize_josa_strip
from app.db.vector_store import get_vector_store
from scripts.eval import rag_bm25_eval, rag_eval
from scripts.eval.rag_docset import (
    DEFAULT_CASES,
    DEFAULT_MANIFEST,
    STRUCT_CASES,
    STRUCT_MANIFEST,
    CaseAccess,
    CorpusChunk,
    _doc_type_for,
    chunk_corpus,
    load_cases,
    load_manifest,
    normalize_ws,
    preserve_report,
    source_texts,
)
from scripts.eval.rag_eval_metrics import compute_metrics

_DIM = 128
_TOP_K = 5
_DEPTH = 60


# ---------------------------------------------------------------------------
# 가짜 임베딩과 격리된 환경
# ---------------------------------------------------------------------------


def _fake_vector(text: str) -> list[float]:
    vec = [0.0] * _DIM
    compact = "".join(text.split())
    grams = [compact[i : i + 2] for i in range(len(compact) - 1)] or [compact or " "]
    for gram in grams:
        vec[int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % _DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


async def _fake_embed_texts(texts, **kwargs):
    return EmbedResult(
        embeddings=[_fake_vector(t) for t in texts],
        embedding_model="fake-embedding",
        embedding_model_version="fake-1",
        total_tokens=0.0,
        provider_tokens=len(texts),
    )


@pytest.fixture(scope="module")
def dump_records(tmp_path_factory):
    """구조·Git 셋을 가짜 임베딩으로 시딩·검색한 --dump-ranks 레코드(모듈당 한 번만 계산)."""
    tmp = tmp_path_factory.mktemp("bm25-dump")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VECTOR_STORE_PATH", str(tmp / "vs"))
        mp.setenv("METRICS_DIR", str(tmp / "metrics"))
        mp.delenv("RUN_LIVE_LLM", raising=False)
        for target in (
            "app.pipelines.document_ingestion.embed_texts",
            "app.pipelines.git_ingestion.embed_texts",
            "app.core.rag.retriever.embed_texts",
        ):
            mp.setattr(target, _fake_embed_texts)
        get_settings.cache_clear()
        get_vector_store.cache_clear()
        try:
            return asyncio.run(
                rag_eval._collect_records(None, _TOP_K, STRUCT_MANIFEST, STRUCT_CASES, dump_ranks=_DEPTH)
            )
        finally:
            get_settings.cache_clear()
            get_vector_store.cache_clear()


@pytest.fixture(scope="module")
def struct_entries():
    return load_manifest(STRUCT_MANIFEST)


@pytest.fixture(scope="module")
def struct_corpus(struct_entries):
    return chunk_corpus(struct_entries)


@pytest.fixture(scope="module")
def struct_cases():
    return load_cases(STRUCT_CASES)


def _pairs(items):
    return [(i["doc_key"], i["chunk_index"]) for i in items]


def _chunk(doc_key, index, content):
    return CorpusChunk(doc_key, "document", None, index, content, None, None, content)


# ---------------------------------------------------------------------------
# build_index / search (합성 코퍼스)
# ---------------------------------------------------------------------------


def _small_corpus():
    return [
        _chunk("a", 0, "alpha beta gamma"),
        _chunk("b", 0, "alpha alpha delta"),
        _chunk("c", 0, "zeta eta theta"),
        _chunk("d", 0, "alpha beta gamma"),  # a와 같은 내용(동점)
        _chunk("e", 0, "!!! ??? ---"),  # 토큰 없음 -> 색인에서 빠짐
    ]


def test_search_is_deterministic_skips_zero_and_ties_follow_corpus_order():
    index = rag_bm25_eval.build_index(_small_corpus())
    assert [c.doc_key for c in index.chunks] == ["a", "b", "c", "d"]
    first = rag_bm25_eval.search(index, "alpha beta", 10)
    second = rag_bm25_eval.search(index, "alpha beta", 10)
    assert [(c.doc_key, s) for c, s in first] == [(c.doc_key, s) for c, s in second]
    keys = [c.doc_key for c, _ in first]
    assert "c" not in keys and "e" not in keys  # 점수 0 제외
    assert keys.index("a") < keys.index("d")  # 동점은 코퍼스 순서
    assert [s for _, s in first] == sorted((s for _, s in first), reverse=True)
    assert all(s > 0 for _, s in first)
    assert len(rag_bm25_eval.search(index, "alpha beta", 1)) == 1


def test_search_empty_query_or_corpus():
    index = rag_bm25_eval.build_index(_small_corpus())
    assert rag_bm25_eval.search(index, "!!!", 5) == []
    empty = rag_bm25_eval.build_index([])
    assert rag_bm25_eval.search(empty, "alpha", 5) == []


def test_build_index_with_josa_strip_finds_chunk_current_misses():
    corpus = [
        _chunk("a", 0, "센터 운영 시간 안내"),
        _chunk("b", 0, "배포 절차 문서"),
        _chunk("c", 0, "로그 수집 설정"),
        _chunk("d", 0, "권한 관리 정책"),
    ]
    assert rag_bm25_eval.search(rag_bm25_eval.build_index(corpus), "센터의", 5) == []
    index = rag_bm25_eval.build_index(corpus, tokenizer=tokenize_josa_strip)
    assert [c.doc_key for c, _ in rag_bm25_eval.search(index, "센터의", 5)] == ["a"]


def test_benchmark_tokenizers_returns_row_per_tokenizer():
    rows = rag_bm25_eval.benchmark_tokenizers(["센터 운영 시간 안내", "retry_backoff_seconds 설정"], ["센터의 운영", "retry"])
    assert [r["name"] for r in rows] == ["current", "bigram_all", "josa_strip", "kiwi"]
    for r in rows:
        assert r["build_s"] > 0 and r["query_mean_ms"] > 0 and r["query_p95_ms"] > 0


# ---------------------------------------------------------------------------
# chunk_corpus / preserve_report 리팩터링 동등성
# ---------------------------------------------------------------------------


def test_chunk_corpus_order_and_counts_match_preserve_report(struct_entries, struct_cases, struct_corpus):
    report = preserve_report(struct_entries, struct_cases)
    counts = report["chunk_counts"]
    by_doc: dict[str, int] = {}
    for c in struct_corpus:
        by_doc[c.doc_key] = by_doc.get(c.doc_key, 0) + 1
    assert by_doc == counts["by_doc"]
    for kind, n in counts["by_source_kind"].items():
        assert sum(1 for c in struct_corpus if c.source_kind == kind) == n
    kinds = [c.source_kind for c in struct_corpus]
    assert kinds == sorted(kinds, key=lambda k: k != "document")  # 문서 먼저, 커밋 나중
    doc_order = [e.doc_key for e in struct_entries if e.source_kind == "document"] + [
        e.doc_key for e in struct_entries if e.source_kind == "git_commit"
    ]
    seen = list(dict.fromkeys(c.doc_key for c in struct_corpus))
    assert seen == [k for k in doc_order if k in by_doc]
    for key in seen:
        assert [c.chunk_index for c in struct_corpus if c.doc_key == key] == list(range(by_doc[key]))
    assert all(c.embed_input == c.content for c in struct_corpus)


def _legacy_preserve_report(entries, cases, force_doc_type=None):
    """chunk_corpus 도입 전 preserve_report와 같은 계산(리팩터링 동등성 비교용)."""
    texts = source_texts(entries)
    chunks_by_doc: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for entry in entries:
        doc_type = "git_diff" if entry.source_kind == "git_commit" else _doc_type_for(entry, force_doc_type)
        chunks = [normalize_ws(c.content) for c in chunk_document(texts[entry.doc_key], doc_type)]
        chunks_by_doc[entry.doc_key] = chunks
        counts[entry.source_kind] = counts.get(entry.source_kind, 0) + len(chunks)
    rows = []
    for case in cases:
        if not case.expected_substrings:
            continue
        flags = [
            any(
                normalize_ws(sub) in chunk
                for key in case.expected_doc_keys
                for chunk in chunks_by_doc.get(key, [])
            )
            for sub in case.expected_substrings
        ]
        rows.append({"id": case.id, "category": case.category, "split": case.split, "preserved": flags,
                     "preserved_all": all(flags)})
    return rows, counts, {k: len(v) for k, v in chunks_by_doc.items()}


@pytest.mark.parametrize("force", [None, "md"])
def test_preserve_report_unchanged_by_refactor(struct_entries, struct_cases, force):
    report = preserve_report(struct_entries, struct_cases, force)
    rows, counts, by_doc = _legacy_preserve_report(struct_entries, struct_cases, force)
    assert report["cases"] == rows
    assert report["chunk_counts"] == {"by_source_kind": counts, "by_doc": by_doc}
    assert list(report["chunk_counts"]["by_doc"]) == list(by_doc)
    assert list(report["chunk_counts"]["by_source_kind"]) == list(counts)
    assert report["overall"]["n_substrings"] == sum(len(r["preserved"]) for r in rows)


# ---------------------------------------------------------------------------
# 운영 경로와의 일치
# ---------------------------------------------------------------------------


def test_bm25_ranking_matches_production_index(dump_records, struct_corpus, struct_cases):
    index = rag_bm25_eval.build_index(struct_corpus)
    by_id = {c.id: c for c in struct_cases}
    assert len(dump_records) == len(struct_cases)
    nonempty = 0
    for record in dump_records:
        offline = [
            (c.doc_key, c.chunk_index) for c, _ in rag_bm25_eval.search(index, by_id[record["id"]].question, _DEPTH)
        ]
        assert offline == _pairs(record["bm25_ranked"]), record["id"]
        nonempty += bool(offline)
    assert nonempty > 0


def _run_main(argv):
    return rag_eval.main(argv)


def _save_dump_cache(tmp_path, dump_records, corpus_chunks, name="dump.jsonl"):
    path = tmp_path / name
    rag_eval.save_cache(path, dump_records)
    rag_eval._meta_path(path).write_text(
        json.dumps({"corpus_chunks": corpus_chunks, "dump_ranks": _DEPTH}), encoding="utf-8"
    )
    return path


def _struct_args(*extra):
    return ["--bm25-only", "--manifest", str(STRUCT_MANIFEST), "--cases", str(STRUCT_CASES), *extra]


def test_fuse_with_matches_hybrid_retrieved(dump_records, struct_corpus, tmp_path):
    cache = _save_dump_cache(tmp_path, dump_records, len(struct_corpus))
    out = tmp_path / "fused.jsonl"
    code = _run_main(_struct_args("--fuse-with", str(cache), "--include-holdout", "--out", str(out)))
    assert code == 0
    fused = rag_eval.load_cache(out)
    assert [r["id"] for r in fused] == [r["id"] for r in dump_records]
    for record, original in zip(fused, dump_records):
        assert record["mode"] == "bm25_fused"
        assert _pairs(record["retrieved"]) == _pairs(original["retrieved"]), record["id"]
        assert [i["substring_hits"] for i in record["retrieved"]] == [
            i["substring_hits"] for i in original["retrieved"]
        ], record["id"]
    assert sum(1 for r in fused if r["retrieved"]) > len(fused) // 2
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["mode"] == "bm25_fused" and meta["corpus_chunks"] == len(struct_corpus)
    assert meta["include_holdout"] is True


def test_fuse_with_pool_uses_record_overfetch_factor(dump_records, struct_corpus, tmp_path, monkeypatch):
    pools = []
    real_fuse = rag_bm25_eval.fuse

    def spy(vector, bm25, *, pool, top_k, **kwargs):
        pools.append(pool)
        return real_fuse(vector, bm25, pool=pool, top_k=top_k, **kwargs)

    monkeypatch.setattr(rag_bm25_eval, "fuse", spy)

    def run(records, name):
        pools.clear()
        cache = _save_dump_cache(tmp_path, records, len(struct_corpus), name=f"{name}.jsonl")
        out = tmp_path / f"{name}-out.jsonl"
        args = _struct_args("--fuse-with", str(cache), "--include-holdout", "--out", str(out))
        assert _run_main(args) == 0
        return list(pools)

    k = dump_records[0]["retrieve_k"]
    assert set(run(dump_records, "plain")) == {k * 3}
    one = [{**r, "hybrid_overfetch_factor": 1} for r in dump_records]
    assert set(run(one, "one")) == {k}


def test_fuse_with_error_paths(dump_records, struct_corpus, tmp_path, capsys):
    n = len(struct_corpus)
    out = tmp_path / "x.jsonl"

    def run(cache):
        capsys.readouterr()
        code = _run_main(_struct_args("--fuse-with", str(cache), "--include-holdout", "--out", str(out)))
        return code, capsys.readouterr().err

    no_vector = [{k: v for k, v in r.items() if k != "vector_ranked"} for r in dump_records]
    code, err = run(_save_dump_cache(tmp_path, no_vector, n, "no-vector.jsonl"))
    assert code == 2 and "순위 목록이 없습니다" in err

    code, err = run(_save_dump_cache(tmp_path, dump_records, n + 1, "count.jsonl"))
    assert code == 1 and "청커 버전이 다릅니다" in err

    unknown = copy.deepcopy(dump_records)
    unknown[0]["vector_ranked"][0]["chunk_index"] = 10_000
    code, err = run(_save_dump_cache(tmp_path, unknown, n, "unknown.jsonl"))
    assert code == 1 and "청커 버전이 다릅니다" in err

    acl = copy.deepcopy(dump_records)
    acl[0]["acl_restricted"] = True
    code, err = run(_save_dump_cache(tmp_path, acl, n, "acl.jsonl"))
    assert code == 1 and "접근 제어" in err

    missing = dump_records[1:]
    code, err = run(_save_dump_cache(tmp_path, missing, n, "missing.jsonl"))
    assert code == 1 and "캐시에 없는 케이스" in err
    assert not out.exists()


def test_fuse_with_requires_bm25_only():
    with pytest.raises(SystemExit):
        _run_main(["--fuse-with", "x.jsonl"])
    with pytest.raises(SystemExit):
        _run_main(["--from-cache", "x.jsonl", "--fuse-with", "y.jsonl"])


# ---------------------------------------------------------------------------
# --bm25-only
# ---------------------------------------------------------------------------


def test_bm25_only_skips_holdout_by_default(tmp_path):
    out = tmp_path / "bm25.jsonl"
    assert _run_main(_struct_args("--out", str(out))) == 0
    records = rag_eval.load_cache(out)
    all_cases = load_cases(STRUCT_CASES)
    assert records and not any(r["split"] == "holdout" for r in records)
    assert [r["id"] for r in records] == [c.id for c in all_cases if c.split != "holdout"]

    out_all = tmp_path / "bm25-all.jsonl"
    assert _run_main(_struct_args("--include-holdout", "--out", str(out_all))) == 0
    everything = rag_eval.load_cache(out_all)
    assert [r["id"] for r in everything] == [c.id for c in all_cases]
    assert any(r["split"] == "holdout" for r in everything)


def test_bm25_only_records_feed_metrics_and_meta(tmp_path, struct_corpus, capsys):
    out = tmp_path / "bm25.jsonl"
    assert _run_main(_struct_args("--out", str(out))) == 0
    printed = capsys.readouterr().out
    assert "overall" in printed
    records = rag_eval.load_cache(out)
    assert all(r["mode"] == "bm25_only" for r in records)
    for r in records:
        assert [i["rank"] for i in r["retrieved"]] == list(range(1, len(r["retrieved"]) + 1))
        assert len(r["retrieved"]) <= _TOP_K
        assert all(isinstance(i["chunk_index"], int) for i in r["retrieved"])
        scores = [i["similarity"] for i in r["retrieved"]]
        assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)
    metrics = compute_metrics(records, k=_TOP_K)
    assert metrics["overall"]["n"] == len(records)
    assert rag_eval._render_report(records, _TOP_K)
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["mode"] == "bm25_only"
    assert meta["corpus_chunks"] == len(struct_corpus)
    assert meta["include_holdout"] is False
    assert "seeding" not in meta


def test_bm25_only_rejects_acl_set(capsys, tmp_path):
    out = tmp_path / "x.jsonl"
    code = _run_main(
        ["--bm25-only", "--manifest", str(DEFAULT_MANIFEST), "--cases", str(DEFAULT_CASES), "--out", str(out)]
    )
    assert code == 1
    assert "접근 제한이 없는 케이스에만" in capsys.readouterr().err
    assert not out.exists()


def test_acl_violation_decided_by_cases_only():
    """문서에 task_id/restricted가 있어도 케이스가 모두 전체 권한이면 통과하고, 제한 케이스가 있으면 거부합니다."""
    entries = load_manifest(DEFAULT_MANIFEST)
    assert any(e.task_id is not None or e.sensitivity_level == "restricted" for e in entries)
    cases = load_cases(STRUCT_CASES)
    assert rag_bm25_eval.acl_violation(entries, cases) is None

    full = CaseAccess(accessible_task_ids=None, can_view_restricted=True)
    base = cases[0]
    for access in (
        CaseAccess(accessible_task_ids=["t-1"], can_view_restricted=True),
        CaseAccess(accessible_task_ids=None, can_view_restricted=False),
    ):
        restricted = dataclasses.replace(base, id="r-1", access=access)
        assert rag_bm25_eval.acl_violation(entries, [dataclasses.replace(base, access=full), restricted]) is not None


@pytest.mark.parametrize(
    "extra",
    [["--live"], ["--from-cache", "x.jsonl"], ["--rerank"], ["--dump-ranks"]],
)
def test_bm25_only_conflicting_options(extra):
    with pytest.raises(SystemExit):
        _run_main(["--bm25-only", *extra])


def test_include_holdout_still_requires_a_consumer():
    with pytest.raises(SystemExit):
        _run_main(["--include-holdout", "--preserve-report"])


# ---------------------------------------------------------------------------
# --structure-report
# ---------------------------------------------------------------------------


def test_structure_report_on_real_struct_set(capsys):
    assert _run_main(["--structure-report", "--manifest", str(STRUCT_MANIFEST)]) == 0
    out = capsys.readouterr().out
    for title in ("블록 절단율", "원문 일치율", "Git 문맥 보유율", "청크 통계"):
        assert title in out
    assert "문서별" not in out
    assert _run_main(["--structure-report", "--verbose", "--manifest", str(STRUCT_MANIFEST)]) == 0
    assert "문서별" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--live"], ["--from-cache", "x.jsonl"]])
def test_structure_report_conflicts_with_live_and_cache(extra):
    with pytest.raises(SystemExit):
        _run_main(["--structure-report", *extra])


# ---------------------------------------------------------------------------
# CHUNKER_VERSION=v2 / CHUNK_CONTEXT_BM25 (Git 청크 문맥)
# ---------------------------------------------------------------------------


@pytest.fixture
def chunker_v2(monkeypatch):
    monkeypatch.setenv("CHUNKER_VERSION", "v2")
    get_settings.cache_clear()
    yield
    monkeypatch.undo()
    get_settings.cache_clear()


def test_default_v1_git_chunks_have_no_context(struct_corpus):
    git = [c for c in struct_corpus if c.source_kind == "git_commit"]
    assert git and all(c.context is None and c.embed_input == c.content for c in git)
    assert get_settings().chunker_version == "v1"


def test_v2_git_chunks_carry_context_and_prefixed_embed_input(struct_entries, chunker_v2):
    corpus = chunk_corpus(struct_entries)
    git = [c for c in corpus if c.source_kind == "git_commit"]
    assert all(c.context is None for c in corpus if c.source_kind == "document")
    assert all(c.embed_input == c.content for c in corpus if c.source_kind == "document")
    for c in git:
        if c.chunk_index == 0:
            assert c.context is None and c.embed_input == c.content
        else:
            assert c.context and c.context.startswith("commit ")
            assert c.embed_input == f"{c.context}\n\n{c.content}"


def test_bm25_index_text_honours_context_flag(monkeypatch):
    chunk = CorpusChunk("k", "git_commit", None, 1, "본문", None, None, "문맥\n\n본문", context="문맥")
    plain = CorpusChunk("k", "git_commit", None, 0, "본문", None, None, "본문")
    for flag, expected in ((False, "본문"), (True, "문맥\n본문")):
        monkeypatch.setenv("CHUNK_CONTEXT_BM25", "true" if flag else "false")
        get_settings.cache_clear()
        try:
            assert rag_bm25_eval.bm25_index_text(chunk) == expected
            assert rag_bm25_eval.bm25_index_text(plain) == "본문"
        finally:
            get_settings.cache_clear()


def test_structure_report_v2_git_context_full_and_source_match(struct_entries, chunker_v2):
    from scripts.eval.chunk_structure_metrics import render_structure_markdown
    from scripts.eval.rag_docset import structure_report

    report = structure_report(struct_entries)
    assert report["chunker_version"] == "v2"
    assert report["git_context"]["full_rate"] == 1.0
    assert report["source_match"]["git_commit"]["substring_rate"] == 1.0
    assert report["source_match"]["git_commit"]["offset_rate"] == 1.0
    assert "chunker_version: v2" in render_structure_markdown(report)


def test_structure_report_v1_reports_version(struct_entries):
    from scripts.eval.chunk_structure_metrics import render_structure_markdown
    from scripts.eval.rag_docset import structure_report

    report = structure_report(struct_entries)
    assert report["chunker_version"] == "v1"
    assert report["git_context"]["full_rate"] < 1.0
    assert "chunker_version: v1" in render_structure_markdown(report)


def test_bm25_records_record_settings(struct_entries, struct_cases, chunker_v2, monkeypatch):
    monkeypatch.setenv("CHUNK_CONTEXT_BM25", "true")
    get_settings.cache_clear()
    corpus = chunk_corpus(struct_entries)
    records = rag_bm25_eval.collect_bm25_records(struct_cases[:3], struct_entries, corpus, _TOP_K)
    assert all(r["chunker_version"] == "v2" and r["chunk_context_bm25"] is True for r in records)


# ---------------------------------------------------------------------------
# --tokenizer / --tokenizer-bench
# ---------------------------------------------------------------------------


def test_tokenizer_option_requires_bm25_only():
    with pytest.raises(SystemExit):
        _run_main(["--tokenizer", "josa_strip"])
    with pytest.raises(SystemExit):
        _run_main(["--from-cache", "x.jsonl", "--tokenizer", "josa_strip"])


def test_bm25_only_default_tokenizer_recorded(tmp_path):
    out = tmp_path / "bm25.jsonl"
    assert _run_main(_struct_args("--out", str(out))) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["bm25_tokenizer"] == "current"
    assert all(r["bm25_tokenizer"] == "current" for r in rag_eval.load_cache(out))


def test_bm25_only_tokenizer_override_in_meta_and_records(tmp_path):
    out = tmp_path / "bm25.jsonl"
    assert _run_main(_struct_args("--tokenizer", "josa_strip", "--out", str(out))) == 0
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["bm25_tokenizer"] == "josa_strip"
    records = rag_eval.load_cache(out)
    assert records and all(r["bm25_tokenizer"] == "josa_strip" for r in records)


def test_fuse_with_tokenizer_override(dump_records, struct_corpus, tmp_path):
    cache = _save_dump_cache(tmp_path, dump_records, len(struct_corpus))
    out = tmp_path / "fused.jsonl"
    assert _run_main(_struct_args("--fuse-with", str(cache), "--include-holdout", "--tokenizer", "bigram_all",
                                  "--out", str(out))) == 0
    assert all(r["bm25_tokenizer"] == "bigram_all" for r in rag_eval.load_cache(out))
    meta = json.loads(rag_eval._meta_path(out).read_text(encoding="utf-8"))
    assert meta["bm25_tokenizer"] == "bigram_all"


@pytest.mark.parametrize("extra", [["--live"], ["--from-cache", "x.jsonl"], ["--bm25-only"], ["--structure-report"],
                                   ["--preserve-report"]])
def test_tokenizer_bench_conflicting_options(extra):
    with pytest.raises(SystemExit):
        _run_main(["--tokenizer-bench", *extra])


def test_tokenizer_bench_prints_table(capsys):
    code = _run_main(["--tokenizer-bench", "--manifest", str(STRUCT_MANIFEST), "--cases", str(STRUCT_CASES)])
    assert code == 0
    out = capsys.readouterr().out
    assert "| 토큰화 | 색인 구축(s) | current 대비 | 질의 토큰화 평균(ms) | 질의 토큰화 p95(ms) |" in out
    for name in ("current", "bigram_all", "josa_strip", "kiwi"):
        assert f"| {name} |" in out
    assert "kiwi 워밍업" in out


def test_chunk_settings_meta_records_embedding_provider_and_model(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    get_settings.cache_clear()
    try:
        meta = rag_eval._chunk_settings_meta()
    finally:
        get_settings.cache_clear()
    assert meta["embedding_provider"] == "local"
    assert meta["embedding_model"] == "BAAI/bge-m3"
    assert meta["bm25_tokenizer"] == "current"
