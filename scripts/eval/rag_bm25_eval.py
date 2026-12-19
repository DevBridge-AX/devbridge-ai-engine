"""
BM25 단독 평가와 저장된 벡터 순위와의 오프라인 병합 (DB·네트워크 없음).

- 코퍼스(rag_docset.chunk_corpus)를 운영과 같은 토큰화·파라미터·순서로 BM25 색인해 케이스마다 검색합니다.
  임베딩·LLM 호출이 없으므로 몇 번을 반복해도 비용이 들지 않습니다.
- collect_fused_records는 --dump-ranks로 저장한 캐시의 벡터 순위 목록(vector_ranked)에 지금 코드로 계산한 BM25 목록을
  rag_pool_sim.fuse로 병합해 하이브리드 결과를 만듭니다. 임베딩 없이 BM25 쪽 변경만 하이브리드로 평가하는 수단입니다.
- 접근 제한이 없는 케이스(전체 권한)에만 씁니다. 청크는 (doc_key, chunk_index) 쌍으로 식별합니다.
- 홀드아웃 케이스는 기본으로 계산하지도 저장하지도 않습니다(select_cases).

운영 경로(app/core/rag/bm25_index.py의 BM25IndexManager)와 같은 순위를 내는지는 tests/test_rag_bm25_eval.py가 확인합니다.
"""

import statistics
import time
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.core.rag.tokenizer import (
    TOKEN_CACHE_TOKENIZERS,
    TOKENIZERS,
    Tokenizer,
    clear_token_cache,
    get_tokenizer,
    tokenize_for_index,
)
from scripts.eval.rag_docset import CorpusChunk, DocEntry, RagCase, bm25_index_text, doc_group_of
from scripts.eval.rag_eval_metrics import substring_hits_for_chunk
from scripts.eval.rag_pool_sim import _OVERFETCH_FACTOR, fuse

ACL_ERROR = (
    "이 모드는 접근 제한이 없는 케이스에만 씁니다. --manifest/--cases로 전체 권한 케이스를 지정하세요 "
    "({reason})."
)


@dataclass
class Bm25Index:
    bm25: BM25Okapi | None
    chunks: list[CorpusChunk]
    tokenizer: Tokenizer | None = None  # 색인에 쓴 토크나이저. 질의도 같은 것으로 토큰화한다.


def build_index(corpus: list[CorpusChunk], tokenizer: Tokenizer | None = None) -> Bm25Index:
    """BM25IndexManager._build_index와 같게 토큰이 없는 청크를 빼고 코퍼스 순서대로 BM25Okapi를 만듭니다.

    tokenizer가 None이면 설정(BM25_TOKENIZER)의 토크나이저를 씁니다.
    """
    tokenize = tokenizer or get_tokenizer()
    chunks: list[CorpusChunk] = []
    tokens: list[list[str]] = []
    for chunk in corpus:
        toks = tokenize(bm25_index_text(chunk))
        if toks:
            chunks.append(chunk)
            tokens.append(toks)
    return Bm25Index(BM25Okapi(tokens) if tokens else None, chunks, tokenize)


def search(index: Bm25Index, query: str, top_k: int) -> list[tuple[CorpusChunk, float]]:
    """BM25IndexManager.search와 같습니다. 토큰이 없으면 빈 목록, 점수 내림차순(동점은 코퍼스 순서), 점수 0 이하 제외."""
    if index.bm25 is None:
        return []
    tokens = (index.tokenizer or get_tokenizer())(query)
    if not tokens:
        return []
    scores = index.bm25.get_scores(tokens)
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(index.chunks[i], float(scores[i])) for i in top if scores[i] > 0]


def acl_violation(entries: list[DocEntry], cases: list[RagCase]) -> str | None:
    """접근 제한이 있는 케이스가 있으면 이유를, 아니면 None을 반환합니다.

    케이스가 모두 전체 권한이면 문서의 task_id·restricted 메타와 상관없이 모든 문서가 허용되므로
    BM25 단독 평가에는 접근 필터가 필요 없습니다. 그래서 문서 메타(entries)는 보지 않고 케이스만 판단합니다.
    """
    for case in cases:
        if case.access.accessible_task_ids is not None or not case.access.can_view_restricted:
            return f"케이스 {case.id}에 접근 제한이 있음"
    return None


def select_cases(cases: list[RagCase], include_holdout: bool = False) -> list[RagCase]:
    """기본은 split이 holdout인 케이스를 뺍니다(홀드아웃을 읽지 않게 함). include_holdout이면 전부 반환합니다."""
    if include_holdout:
        return list(cases)
    return [c for c in cases if c.split != "holdout"]


def _case_doc_group(case: RagCase, group_of_key: dict[str, str | None]) -> str | None:
    groups = {group_of_key.get(key) for key in case.expected_doc_keys}
    if not groups or len(groups) != 1:
        return None
    return next(iter(groups))


def _record(
    case: RagCase, group_of_key: dict[str, str | None], items: list[dict], mode: str, tokenizer_name: str, **extra
) -> dict:
    """_collect_records가 만드는 레코드와 같은 필드를 갖는 레코드를 만듭니다(mode 등을 추가)."""
    return {
        "id": case.id,
        "category": case.category,
        "expected_doc_keys": case.expected_doc_keys,
        "forbidden_doc_keys": case.forbidden_doc_keys,
        "expected_substrings": case.expected_substrings,
        "split": case.split,
        "origin": case.origin,
        "seed_id": case.seed_id,
        "doc_group": _case_doc_group(case, group_of_key),
        "substring_format": 2,
        "retrieved": items,
        "margin": items[0]["similarity"] - items[1]["similarity"] if len(items) >= 2 else None,
        "top_similarity": max((r["similarity"] for r in items), default=0.0),
        # LLM 청크 문맥 생성은 이 모드에서 쓰지 않습니다. BM25 문맥 포함 여부는 설정값을 그대로 기록합니다.
        "chunk_context": False,
        "chunk_context_bm25": bool(get_settings().chunk_context_bm25),
        "chunker_version": get_settings().chunker_version,
        "bm25_tokenizer": tokenizer_name,
        "mode": mode,
        **extra,
    }


def _tokenizer_name(tokenizer_name: str | None) -> str:
    return tokenizer_name or getattr(get_settings(), "bm25_tokenizer", "current")


def collect_bm25_records(
    cases: list[RagCase],
    entries: list[DocEntry],
    corpus: list[CorpusChunk],
    top_k: int,
    tokenizer_name: str | None = None,
) -> list[dict]:
    """케이스마다 BM25 상위 top_k건을 검색해 --live 레코드와 같은 형식으로 반환합니다(similarity는 BM25 점수).

    tokenizer_name은 TOKENIZERS의 이름이며 None이면 설정값을 씁니다.
    """
    name = _tokenizer_name(tokenizer_name)
    index = build_index(corpus, get_tokenizer(name))
    group_of_key = {e.doc_key: doc_group_of(e) for e in entries}
    records = []
    for case in cases:
        items = []
        for rank, (chunk, score) in enumerate(search(index, case.question, top_k), start=1):
            hits = substring_hits_for_chunk(chunk.content, case.expected_substrings)
            items.append(
                {
                    "doc_key": chunk.doc_key,
                    "similarity": score,
                    "rank": rank,
                    "substring_hit": bool(hits),
                    "substring_hits": hits,
                    "chunk_index": chunk.chunk_index,
                }
            )
        records.append(_record(case, group_of_key, items, "bm25_only", name))
    return records


def validate_fuse_cache(
    cached: list[dict], corpus: list[CorpusChunk], corpus_chunks_meta: int | None
) -> str | None:
    """--fuse-with 캐시가 지금 코퍼스와 맞는지 검사해 오류 메시지를 반환합니다(맞으면 None).

    메타의 corpus_chunks가 있으면 지금 코퍼스 청크 수와 같아야 하고, vector_ranked 항목의 (doc_key, chunk_index)가
    모두 지금 코퍼스에 있어야 하며, acl_restricted가 참인 레코드가 없어야 합니다.
    """
    if corpus_chunks_meta is not None and corpus_chunks_meta != len(corpus):
        return (
            f"캐시와 청커 버전이 다릅니다: 캐시의 청크 수 {corpus_chunks_meta}건, 지금 코퍼스 {len(corpus)}건."
        )
    known = {(c.doc_key, c.chunk_index) for c in corpus}
    for record in cached:
        if record.get("acl_restricted"):
            return f"접근 제어가 있는 캐시는 병합할 수 없습니다 (케이스 {record['id']})."
        for item in record["vector_ranked"]:
            if (item["doc_key"], item["chunk_index"]) not in known:
                return (
                    "캐시와 청커 버전이 다릅니다: 지금 코퍼스에 없는 청크 "
                    f"({item['doc_key']}, {item['chunk_index']}) (케이스 {record['id']})."
                )
    return None


def collect_fused_records(
    cases: list[RagCase],
    entries: list[DocEntry],
    corpus: list[CorpusChunk],
    cached: list[dict],
    top_k: int,
    tokenizer_name: str | None = None,
) -> list[dict]:
    """캐시의 벡터 순위에 지금 코드의 BM25 목록을 병합한 하이브리드 레코드를 반환합니다.

    케이스는 id로 캐시와 맞추며 없으면 ValueError입니다. 풀 크기는 레코드의 retrieve_k x hybrid_overfetch_factor(없으면 x 3, retrieve_k도 없으면 top_k),
    결과 수는 retrieve_k(없으면 top_k)이고 BM25 순위는 0부터입니다. 항목의 정답 문구 적중은 지금 코퍼스의
    content로 다시 계산합니다.
    """
    by_id = {r["id"]: r for r in cached}
    missing = [c.id for c in cases if c.id not in by_id]
    if missing:
        raise ValueError(f"캐시에 없는 케이스가 있습니다: {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")
    name = _tokenizer_name(tokenizer_name)
    index = build_index(corpus, get_tokenizer(name))
    content_of = {(c.doc_key, c.chunk_index): c.content for c in corpus}
    group_of_key = {e.doc_key: doc_group_of(e) for e in entries}
    records = []
    for case in cases:
        cache_record = by_id[case.id]
        retrieve_k = cache_record.get("retrieve_k") or top_k
        # 풀 배율은 레코드가 기록한 hybrid_overfetch_factor를, 없으면 rag_pool_sim이 검색 코드의 값과
        # 같다고 테스트로 고정한 상수를 씁니다.
        pool = retrieve_k * cache_record.get("hybrid_overfetch_factor", _OVERFETCH_FACTOR)

        def hits_of(doc_key: str, chunk_index: int, case=case) -> list[int]:
            return substring_hits_for_chunk(content_of[(doc_key, chunk_index)], case.expected_substrings)

        vector = [
            {
                "doc_key": i["doc_key"],
                "chunk_index": i["chunk_index"],
                "allowed": True,
                "substring_hits": hits_of(i["doc_key"], i["chunk_index"]),
                "score": i["score"],
            }
            for i in cache_record["vector_ranked"]
        ]
        bm25 = [
            {
                "doc_key": chunk.doc_key,
                "chunk_index": chunk.chunk_index,
                "allowed": True,
                "substring_hits": hits_of(chunk.doc_key, chunk.chunk_index),
                "rank": rank,
            }
            for rank, (chunk, _score) in enumerate(search(index, case.question, pool))
        ]
        items = fuse(vector, bm25, pool=pool, top_k=retrieve_k)
        records.append(_record(case, group_of_key, items, "bm25_fused", name, retrieve_k=retrieve_k))
    return records


def benchmark_tokenizers(chunk_texts: list[str], queries: list[str]) -> list[dict]:
    """토크나이저별 색인 구축 시간(청크 전체 토큰화 + BM25Okapi)과 질의 토큰화 시간을 잽니다.

    kiwi는 첫 호출이 모델을 불러오므로 측정 전에 한 번 호출해 두고 그 시간을 warmup_s에 담습니다(나머지는 0).
    반환 행: name, build_s, query_mean_ms, query_p95_ms, warmup_s, rebuild_s(토큰 재사용 대상만, 아니면 None).
    """
    rows = []
    for name, tokenize in TOKENIZERS.items():
        warmup = 0.0
        if name == "kiwi":
            start = time.perf_counter()
            tokenize("워밍업")
            warmup = time.perf_counter() - start
        start = time.perf_counter()
        corpus = [t for t in (tokenize(text) for text in chunk_texts) if t]
        if corpus:
            BM25Okapi(corpus)
        build_s = time.perf_counter() - start
        # 토큰 재사용 대상이면 색인 경로로 두 번 구축해 두 번째(재사용) 시간을 잰다. 대상이 아니면 None.
        rebuild_s = None
        if name in TOKEN_CACHE_TOKENIZERS:
            clear_token_cache()
            for _ in range(2):
                start = time.perf_counter()
                corpus = [t for t in (tokenize_for_index(name, text) for text in chunk_texts) if t]
                if corpus:
                    BM25Okapi(corpus)
                rebuild_s = time.perf_counter() - start
            clear_token_cache()
        per_query = []
        for query in queries:
            start = time.perf_counter()
            tokenize(query)
            per_query.append((time.perf_counter() - start) * 1000)
        per_query.sort()
        p95 = per_query[min(len(per_query) - 1, int(len(per_query) * 0.95))] if per_query else 0.0
        rows.append(
            {
                "name": name,
                "build_s": build_s,
                "query_mean_ms": statistics.fmean(per_query) if per_query else 0.0,
                "query_p95_ms": p95,
                "warmup_s": warmup,
                "rebuild_s": rebuild_s,
            }
        )
    return rows
