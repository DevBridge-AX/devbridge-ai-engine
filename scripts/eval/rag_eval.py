"""
RAG 검색 품질 + 접근 제어 평가 CLI (X2).

- --live: manifest의 가상 문서(기본 40건)를 tmp 워크스페이스에 실 임베딩으로 시딩하고, 케이스마다
  retriever.retrieve(access=...)를 호출해 결과를 data/eval/rag-{YYYYmmdd-HHMMSS}.jsonl로 저장합니다.
  임베딩 API만 호출합니다(문서 청크 + 케이스당 질의 1건, LLM 호출 없음). RUN_LIVE_LLM=1 필요.
  --manifest / --cases 로 다른 문서 셋·케이스 파일을 지정할 수 있습니다.
- --rerank: --live와 함께 쓰며 settings.rerank_enabled(RERANK_ENABLED=true)가 켜져 있어야 합니다.
  retrieve(top_k=max(top_k, rerank_candidates)) 후 reranker.rerank를 호출해 레코드에 retrieved(후보 전체,
  원래 순서)와 reranked(상위 top_k), rerank_stage, rerank_latency_ms를 함께 저장합니다.
  RERANK_PROVIDER=local이면 reranked 항목 순서대로 리랭커 점수 rerank_scores도 저장합니다(그 외에는 null). RERANK_PROVIDER=llm(기본)이면
  케이스당 LLM 호출이 1회 추가되고, RERANK_PROVIDER=local이면 로컬 CrossEncoder로 채점해 API 호출이 없습니다.
  메타 파일에 rerank_provider, rerank_model(실제 사용 모델), rerank_candidates가 남습니다.
- --query-transform-file PATH: --query-transform과 함께 쓰며 질의 변환 모델 호출 대신 모델 출력 파일(JSONL)에서 읽습니다
  (scripts/eval/rag_offline_llm.py). 메타 파일에 query_transform_source, query_transform_file_sha256,
  query_transform_file_models가 남고 query_transform_model은 파일의 모델 라벨로 바뀝니다.
- --query-transform: --live와 함께 쓰며 settings.query_transform_mode가 multi_query 또는 hyde여야 합니다
  (QUERY_TRANSFORM_MODE). 기존 기준선 검색(원래 질문, retrieved)은 그대로 두고, 케이스마다
  query_transform.transform(질문)을 호출해 변환 질의로 다시 검색한 결과를 transformed에 같은 형식으로 저장하며
  query_transform_stage, query_transform_latency_ms, query_variants(multi_query는 생성 질의, hyde는 [가상 문서 단락],
  fallback은 [])를 함께 남깁니다. 케이스당 LLM 호출이 1회 추가됩니다. --rerank와 함께 쓰면 리랭커는 transformed 후보를
  받으며 reranked는 "변환 + 리랭크" 결과입니다. 메타 파일에 query_transform_mode, query_transform_model,
  query_transform_variants가 남습니다.
- --no-access-filter: --live와 함께 쓰며 모든 케이스를 전체 권한으로 검색합니다(접근 제어가 없을 때의 기준선 측정용).
  채점은 케이스의 forbidden_doc_keys 그대로라 ACL leak 열이 "필터가 없으면 노출되는 케이스 수"가 됩니다.
  레코드에 access_filter=false가 추가되고 메타 파일의 access_filter도 false가 됩니다.
- --embed-retries N: --live와 함께 쓰며, 임베딩 호출이 429(요청 제한)로 실패하면 15초·30초·60초... 대기 후 호출당 최대 N번
  다시 시도합니다(기본 0). 평가 전용이며 앱 경로는 재시도하지 않습니다. 메타 파일에 embed_retries와 실제 재시도 횟수
  embed_retry_count가 남습니다.
- --from-cache <path>: 저장된 jsonl로 지표를 집계해 markdown 표를 출력합니다(API 호출 없음).
  레코드는 정답 문서의 그룹(manifest note 접두사)을 doc_group으로 가지며, 있으면 "문서 그룹별" 표를 함께 출력합니다.
  레코드에 reranked가 있으면 기준선(retrieved)·리랭크(reranked) 표와 카테고리별 차이 표를 함께 출력합니다.
  transformed가 있으면 기준선·변환(transformed) 표와 차이 표를 같은 방식으로 출력합니다.
  <jsonl 이름>.meta.json이 있으면 표 앞에 실행 조건(doc_type_mode, 청크 수, 임베딩 토큰) 한 줄을 출력합니다.
- --force-doc-type VALUE: manifest의 ingest_doc_type을 무시하고 모든 문서를 이 doc_type으로 인덱싱/청킹합니다.
- --preserve-report: API 없이(게이트 불필요) 코퍼스를 chunk_document로 청킹해 정답 문구 보존율을
  전체·카테고리·split별 표와 보존 실패 케이스 id로 출력합니다. 문서는 ingest_doc_type(또는 --force-doc-type),
  Git 커밋은 "git_diff"로 청킹합니다.
- --dump-ranks [N]: --live와 함께 쓰며(값 없이 쓰면 60), 케이스마다 벡터·BM25 후보 순위 목록을 접근 제어 필터 이전 기준으로
  N건까지 레코드에 함께 저장합니다(vector_ranked, bm25_ranked, retrieve_k, acl_restricted, retrieved의 chunk_index).
  후보 풀 크기와 병합 규칙을 오프라인에서 다시 계산하기 위한 용도이며, 접근 제어 재조회가 풀을 retrieve_k x min(HYBRID_OVERFETCH_FACTOR x 2, 12)까지 늘리므로
  N은 그 값 이상이어야 합니다(기본 배수 3이면 retrieve_k x 6). 레코드와 meta에는 hybrid_overfetch_factor도 기록합니다. 하이브리드 경로 전용이라 BM25_ENABLED=true가 필요합니다(청크 원문은 저장하지 않음).
- --pool-sim: --from-cache와 함께 쓰며, --dump-ranks로 저장한 캐시의 순위 목록으로 후보 풀 크기·병합 규칙 변형을
  오프라인에서 다시 계산해 변형별 지표, 풀 구성 표, 벡터에만 있는 정답 케이스를 출력합니다(API 호출 없음).
  기본은 split이 tune이거나 없는 케이스만 집계하며 --include-holdout(--pool-sim 전용)을 주면 holdout도 포함합니다.
  순위 목록이 없는 캐시는 안내를 stderr에 출력하고 종료 코드 2를 반환합니다.
- --structure-report [--verbose]: API 없이 청크 구조 지표(블록 절단율, 원문 일치율, Git 문맥 보유율, 청크 통계)를 출력합니다.
  --manifest, --force-doc-type을 따르며 --live/--from-cache와 함께 쓸 수 없습니다.
- --bm25-only: 임베딩 없이 코퍼스를 청킹·BM25 색인해 BM25 단독 결과를 data/eval/rag-bm25-{ts}.jsonl(또는 --out)과
  메타 파일로 저장하고 리포트를 출력합니다(API 호출 없음). 접근 제한이 없는 케이스(전체 권한)에만 쓰며 split이 holdout인
  케이스는 기본으로 계산·저장하지 않습니다(--include-holdout으로 포함).
- --fuse-with <캐시>: --bm25-only와 함께 쓰며, --dump-ranks 캐시의 벡터 순위(vector_ranked)에 지금 코드의 BM25 목록을
  병합한 하이브리드 결과(mode=bm25_fused)를 만듭니다. 캐시와 청커 버전이 다르면 오류로 끝납니다.
- --tokenizer NAME: --bm25-only(--fuse-with 포함)와 함께 쓰며 BM25 토크나이저(current, bigram_all, josa_strip, kiwi)를
  설정 BM25_TOKENIZER 대신 지정합니다. 레코드와 메타 파일의 bm25_tokenizer에 실제로 쓴 값이 남습니다.
- --tokenizer-bench: API 없이 단독으로 실행하며, manifest 코퍼스 청크를 순환해 만든 1,000청크와 tune 케이스 질문을
  순환한 100질의로 토크나이저 네 가지의 색인 구축 시간과 질의 토큰화 시간(평균·p95)을 markdown 표로 출력합니다.
  kiwi는 모델 로딩(워밍업) 시간을 표 아래에 따로 적습니다. --manifest/--cases/--force-doc-type을 따릅니다.
- --live 실행 시 결과 jsonl 옆에 <jsonl 이름>.meta.json(doc_type_mode, 데이터셋 sha256, git sha, 시딩 청크 수/임베딩 토큰 등)을
  함께 저장합니다. --dump-ranks를 쓰지 않으면 케이스별 레코드 형태는 바뀌지 않습니다.

사용법:
    RUN_LIVE_LLM=1 PYTHONPATH=. python3 scripts/eval/rag_eval.py --live [--limit N] [--top-k 5]
        [--manifest PATH] [--cases PATH] [--force-doc-type VALUE]
        [--rerank] [--query-transform] [--rerank-interval SEC] [--rerank-retries N] [--dump-ranks [N]] [--no-access-filter]
        [--embed-retries N]
    PYTHONPATH=. python3 scripts/eval/rag_eval.py --preserve-report [--manifest PATH] [--cases PATH] [--force-doc-type VALUE]
    PYTHONPATH=. python3 scripts/eval/rag_eval.py --from-cache data/eval/rag-....jsonl [--pool-sim [--include-holdout]]
    PYTHONPATH=. python3 scripts/eval/rag_eval.py --structure-report [--verbose] [--manifest PATH] [--force-doc-type VALUE]
    PYTHONPATH=. python3 scripts/eval/rag_eval.py --bm25-only [--manifest PATH] [--cases PATH] [--top-k N] [--out PATH]
        [--include-holdout] [--fuse-with data/eval/rag-....jsonl] [--tokenizer current|bigram_all|josa_strip|kiwi]
    PYTHONPATH=. python3 scripts/eval/rag_eval.py --tokenizer-bench [--manifest PATH] [--cases PATH] [--force-doc-type VALUE]

자세한 내용은 docs/rag-eval.md 를 참고하세요.
"""

import argparse
import asyncio
import contextlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from scripts.eval.rag_docset import (
    DEFAULT_CASES,
    DEFAULT_MANIFEST,
    access_filter_for,
    dataset_sha256,
    doc_group_of,
    load_cases,
    load_manifest,
    chunk_corpus,
    preserve_report,
    seed_docset_async,
    structure_report,
)
from scripts.eval.chunk_structure_metrics import render_structure_markdown
from scripts.eval.rag_eval_metrics import (
    compute_metrics,
    has_reranked,
    has_transformed,
    render_diff_markdown,
    render_markdown,
    substring_hits_for_chunk,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CACHE_DIR = _REPO_ROOT / "data" / "eval"


def load_cache(path: Path) -> list[dict]:
    """--live로 생성된 jsonl을 읽습니다. 파싱 실패한 줄은 건너뜁니다."""
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def save_cache(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _live_enabled() -> bool:
    """RUN_LIVE_LLM=1 AND settings.gms_api_key 비어있지 않음(grounding_eval과 동일 게이트).

    embedding_provider=local이면 임베딩에 API 키가 필요 없으므로 RUN_LIVE_LLM=1만 확인합니다.
    """
    import os

    if os.environ.get("RUN_LIVE_LLM") != "1":
        return False
    from app.config import get_settings

    settings = get_settings()
    return settings.embedding_provider == "local" or bool(settings.gms_api_key)


# 임베딩 429 재시도의 기본 대기 초(15, 30, 60, 60...). 테스트에서 0으로 바꿔 실제 대기를 피한다.
_EMBED_RETRY_BASE_SECONDS = 15.0


def _quota_info(response) -> tuple[str, bool]:
    """429 응답 본문에서 걸린 한도를 읽어 (표시 문자열, 하루 한도 여부)를 돌려줍니다.

    본문이 JSON이 아니거나 한도 정보가 없으면 ("", False)입니다. 하루 한도는 몇십 초 기다려도 풀리지 않으므로
    호출 쪽이 재시도 여부를 가르는 데 씁니다.
    """
    try:
        details = response.json().get("error", {}).get("details", [])
    except (ValueError, AttributeError):
        return "", False
    parts: list[str] = []
    daily = False
    for detail in details if isinstance(details, list) else []:
        for violation in detail.get("violations", []) if isinstance(detail, dict) else []:
            quota_id = str(violation.get("quotaId", ""))
            parts.append(f"{quota_id}={violation.get('quotaValue')}")
            daily = daily or "PerDay" in quota_id
    return ", ".join(parts), daily


@contextlib.contextmanager
def _embed_retry_patch(embed_retries: int, counter: dict):
    """평가 전용: 임베딩 호출의 429를 백오프 후 재시도하도록 embed_texts를 임시로 감쌉니다.

    live 경로가 쓰는 세 곳(retriever, document_ingestion, git_ingestion)의 embed_texts를 호출 시점에 바인딩된
    객체 그대로 감싸고, 종료 시 원래 객체로 복원합니다. 429가 아닌 오류와 재시도 소진 후의 오류는 그대로 다시 던집니다.
    응답이 하루 한도(quotaId에 PerDay)를 가리키면 기다려도 풀리지 않으므로 재시도하지 않고 바로 던집니다.
    실제 재시도 횟수는 counter["count"]에 누적합니다. embed_retries<=0이면 아무것도 바꾸지 않습니다.
    """
    if embed_retries <= 0:
        yield
        return

    import importlib

    import httpx

    def wrap(original):
        async def wrapped(*args, **kwargs):
            attempt = 0
            while True:
                try:
                    return await original(*args, **kwargs)
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code != 429:
                        raise
                    quota, daily = _quota_info(exc.response)
                    suffix = f" [{quota}]" if quota else ""
                    if daily:
                        print(f"임베딩 429: 하루 한도라 재시도하지 않음{suffix}", file=sys.stderr)
                        raise
                    if attempt >= embed_retries:
                        raise
                    wait = min(_EMBED_RETRY_BASE_SECONDS * 2**attempt, 60)
                    attempt += 1
                    counter["count"] = counter.get("count", 0) + 1
                    print(
                        f"임베딩 429: {wait:g}초 대기 후 재시도 ({attempt}/{embed_retries}){suffix}",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(wait)

        return wrapped

    sites = [
        importlib.import_module(name)
        for name in (
            "app.core.rag.retriever",
            "app.pipelines.document_ingestion",
            "app.pipelines.git_ingestion",
        )
    ]
    originals = [(module, module.embed_texts) for module in sites]
    try:
        for module, original in originals:
            module.embed_texts = wrap(original)
        yield
    finally:
        for module, original in originals:
            module.embed_texts = original


async def _collect_records(
    limit: int | None,
    top_k: int,
    manifest_path: Path = DEFAULT_MANIFEST,
    cases_path: Path = DEFAULT_CASES,
    rerank: bool = False,
    rerank_interval: float = 0.0,
    rerank_retries: int = 0,
    query_transform: bool = False,
    force_doc_type: str | None = None,
    seeding_stats: dict | None = None,
    dump_ranks: int = 0,
    no_access_filter: bool = False,
    embed_retries: int = 0,
) -> list[dict]:
    """tmp 워크스페이스를 시드하고 케이스마다 retrieve를 호출합니다. 게이트는 main의 책임입니다.

    rerank=True면 후보 max(top_k, rerank_candidates)건을 가져와 리랭크하고 reranked 필드를 추가합니다.
    rerank_interval은 케이스 간 대기 초(리랭크 모델의 분당 요청 제한 회피용). rerank_retries는
    리랭크가 fallback:http_429로 끝났을 때 15초·30초·60초... 백오프 후 다시 시도하는 최대 횟수이며,
    재시도해도 실패하면 마지막 결과를 기록합니다(앱 경로는 재시도 없이 fail-open).
    query_transform=True면 케이스마다 query_transform.transform으로 변환 질의를 만들어 같은 retrieve_k·접근 필터로
    다시 검색하고 transformed, query_transform_stage, query_transform_latency_ms, query_variants를 추가합니다
    (rerank도 켜져 있으면 리랭커는 transformed 후보를 받음). 꺼져 있으면 레코드 형태는 그대로입니다.
    force_doc_type은 seed_docset_async로 전달됩니다. seeding_stats(dict)를 주면 시딩 직후 소스별 청크 수와
    임베딩 토큰 합계(chunks_by_source_type, embedding_provider_tokens)를 채워 줍니다(레코드에는 넣지 않음).
    dump_ranks>0이면 벡터·BM25 후보 순위 목록(접근 제어 필터 이전, 각 dump_ranks건)과 retrieve_k, acl_restricted,
    retrieved/reranked 항목의 chunk_index를 레코드에 추가합니다. 0이면 기존 레코드 형태 그대로입니다.
    no_access_filter=True면 케이스의 access 대신 전체 권한으로 검색하고 레코드에 access_filter=False를 추가합니다
    (forbidden_doc_keys는 케이스 값 그대로 기록해 채점 기준은 바뀌지 않음).
    embed_retries>0이면 시딩과 케이스 루프 동안 임베딩 호출이 429로 실패할 때 15초·30초·60초... 백오프 후 호출당 최대
    embed_retries번 다시 시도합니다(앱 경로는 재시도 없음). seeding_stats를 주면 실제 재시도 횟수를
    embed_retry_count로 채웁니다(embed_retries>0일 때만, 레코드에는 넣지 않음).
    """
    import os

    from app.config import effective_chunk_context_mode, get_settings
    from app.core.rag import query_transform as query_transform_mod, reranker, retriever
    from app.db.vector_store import get_vector_store

    cases = load_cases(cases_path)
    if limit is not None:
        cases = cases[:limit]
    group_of_key = {e.doc_key: doc_group_of(e) for e in load_manifest(manifest_path)}

    def case_doc_group(case) -> str | None:
        groups = {group_of_key.get(key) for key in case.expected_doc_keys}
        if not groups or len(groups) != 1:
            return None
        return next(iter(groups))

    retry_counter: dict = {}
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
        _embed_retry_patch(embed_retries, retry_counter),
    ):
        tmp_path = Path(tmp)
        vector_store_path = tmp_path / "vector_store"
        metrics_dir = tmp_path / "metrics"
        vector_store_path.mkdir(parents=True, exist_ok=True)
        metrics_dir.mkdir(parents=True, exist_ok=True)

        os.environ["VECTOR_STORE_PATH"] = str(vector_store_path)
        os.environ["METRICS_DIR"] = str(metrics_dir)
        get_settings.cache_clear()
        get_vector_store.cache_clear()

        db, workspace_id, doc_ids = await seed_docset_async(tmp_path, manifest_path, force_doc_type)
        id_to_key = {str(v): k for k, v in doc_ids.items()}
        try:
            if seeding_stats is not None:
                seeding_stats.update(_seeding_stats(db, workspace_id, metrics_dir))
            records = []
            full_access = retriever.AccessFilter(accessible_task_ids=None, can_view_restricted=True)
            retrieve_k = max(top_k, get_settings().rerank_candidates) if rerank else top_k

            def to_items(case, chunks, chunk_index_of: dict[int, int] | None = None) -> list[dict]:
                items = []
                for rank, c in enumerate(chunks, start=1):
                    # 청크 원문은 저장하지 않고 포함된 정답 문구의 인덱스만 기록합니다(공백 정규화 후 비교).
                    hits = substring_hits_for_chunk(c.content, case.expected_substrings)
                    item = {
                        "doc_key": id_to_key.get(str(c.source_id), f"unknown:{c.source_id}"),
                        "similarity": c.similarity_score,
                        "rank": rank,
                        "substring_hit": bool(hits),
                        "substring_hits": hits,
                    }
                    if chunk_index_of is not None:
                        item["chunk_index"] = chunk_index_of[c.chunk_id]
                    items.append(item)
                return items

            for case in cases:
                access = full_access if no_access_filter else access_filter_for(case)
                dump_fields: dict = {}
                chunk_index_of: dict[int, int] | None = None
                if dump_ranks > 0:
                    # 케이스당 임베딩 호출은 기존과 같은 1회이며 retrieve에 그대로 넘겨 재사용합니다.
                    emb = await retriever._get_query_embedding(case.question)
                    chunks = await retriever.retrieve(
                        case.question, workspace_id, db, retrieve_k, access=access, query_embedding=emb
                    )
                else:
                    chunks = await retriever.retrieve(
                        case.question, workspace_id, db, retrieve_k, access=access
                    )
                if dump_ranks > 0:
                    dump_fields, chunk_index_of = _dump_rank_fields(
                        case, emb, chunks, access, db, workspace_id, retrieve_k, dump_ranks, id_to_key
                    )
                retrieved = to_items(case, chunks, chunk_index_of)
                transform_fields: dict = {}
                if query_transform:
                    tr = await query_transform_mod.transform(case.question)
                    if tr.hyde_text is not None:
                        hyde_emb = await retriever._get_query_embedding(tr.hyde_text)
                        tchunks = await retriever.retrieve(
                            case.question, workspace_id, db, retrieve_k, access=access, query_embedding=hyde_emb
                        )
                        variants = [tr.hyde_text]
                    else:
                        tchunks = await retriever.retrieve_multi(
                            tr.queries, workspace_id, db, retrieve_k, access=access
                        )
                        variants = tr.queries[1:]
                    if chunk_index_of is not None:
                        # 변환 검색에서만 나온 청크의 chunk_index를 보충한다.
                        from sqlalchemy import select

                        from app.db.models import DocumentChunk

                        missing = {c.chunk_id for c in tchunks} - chunk_index_of.keys()
                        if missing:
                            for cid, meta_ in db.execute(
                                select(DocumentChunk.id, DocumentChunk.chunk_metadata).where(
                                    DocumentChunk.id.in_(missing)
                                )
                            ).all():
                                index = (meta_ or {}).get("chunk_index")
                                if index is None:
                                    raise RuntimeError(f"chunk_metadata에 chunk_index가 없습니다: chunk_id={cid}")
                                chunk_index_of[cid] = int(index)
                    transform_fields = {
                        "transformed": to_items(case, tchunks, chunk_index_of),
                        "query_transform_stage": tr.stage,
                        "query_transform_latency_ms": tr.latency_ms,
                        "query_variants": variants,
                    }
                    # 이후 리랭크는 변환 검색의 후보를 받는다.
                    chunks = tchunks
                rerank_fields: dict = {}
                if rerank:
                    if rerank_interval > 0 and records:
                        await asyncio.sleep(rerank_interval)
                    rr = await reranker.rerank(case.question, chunks, top_k=top_k)
                    for attempt in range(rerank_retries):
                        if rr.stage != "fallback:http_429":
                            break
                        await asyncio.sleep(15 * (2**attempt))
                        rr = await reranker.rerank(case.question, chunks, top_k=top_k)
                    rerank_fields = {
                        "reranked": to_items(case, rr.chunks, chunk_index_of),
                        "rerank_stage": rr.stage,
                        "rerank_latency_ms": rr.latency_ms,
                        "rerank_scores": rr.scores,
                    }
                records.append(
                    {
                        "id": case.id,
                        "category": case.category,
                        "expected_doc_keys": case.expected_doc_keys,
                        "forbidden_doc_keys": case.forbidden_doc_keys,
                        "expected_substrings": case.expected_substrings,
                        "split": case.split,
                        "origin": case.origin,
                        "seed_id": case.seed_id,
                        # 정답 문서들이 모두 같은 그룹일 때만 그 그룹(manifest note 접두사), 아니면 None
                        "doc_group": case_doc_group(case),
                        # 2: retrieved 항목이 substring_hits를 가짐(청크 recall 지표 채점 가능)
                        "substring_format": 2,
                        "retrieved": retrieved,
                        # 1위와 2위 청크 유사도 차이(결과가 2건 미만이면 None)
                        "margin": (
                            retrieved[0]["similarity"] - retrieved[1]["similarity"]
                            if len(retrieved) >= 2
                            else None
                        ),
                        "top_similarity": max((r["similarity"] for r in retrieved), default=0.0),
                        # 시딩 조건 기록(CHUNK_CONTEXT_ENABLED/CHUNK_CONTEXT_BM25): 파일만 봐도 조건을 알 수 있게 한다.
                        "chunk_context": effective_chunk_context_mode(get_settings()) == "llm",
                        "chunk_context_mode": effective_chunk_context_mode(get_settings()),
                        "chunk_context_bm25": bool(get_settings().chunk_context_bm25),
                        "git_chunk_context_body": bool(get_settings().git_chunk_context_body),
                        # 필터를 끈 실행만 표시해 기본 실행의 레코드 형태를 유지한다.
                        **({"access_filter": False} if no_access_filter else {}),
                        **transform_fields,
                        **rerank_fields,
                        **dump_fields,
                    }
                )
            if seeding_stats is not None and embed_retries > 0:
                seeding_stats["embed_retry_count"] = retry_counter.get("count", 0)
            return records
        finally:
            db.close()
            get_settings.cache_clear()
            get_vector_store.cache_clear()


def _dump_rank_fields(
    case,
    query_embedding: list[float],
    chunks,
    access,
    db,
    workspace_id: str,
    retrieve_k: int,
    depth: int,
    id_to_key: dict[str, str],
) -> tuple[dict, dict[int, int]]:
    """접근 제어 필터 이전의 벡터·BM25 후보 순위 목록(depth건)과 레코드에 더할 추가 필드를 만듭니다.

    반환: (레코드에 병합할 필드, 검색된 청크의 chunk_id -> chunk_index).
    청크 원문은 저장하지 않고 substring_hits만 기록합니다. 벡터 검색은 retrieve와 같은 임베딩을 사용합니다.
    """
    from sqlalchemy import select

    from app.config import get_settings
    from app.core.rag import retriever
    from app.db.models import DocumentChunk
    from app.db.vector_store import get_vector_store

    vector_raw = get_vector_store().search(query_embedding, workspace_id=workspace_id, top_k=depth)
    bm25_raw = retriever._search_bm25_sync(case.question, workspace_id, db, depth)

    candidate_ids = {r["chunk_id"] for r in vector_raw} | {r.chunk_id for r in bm25_raw}
    restricted = access is not None and not access.is_unrestricted
    allowed_ids = retriever._allowed_chunk_ids(candidate_ids, access, db) if restricted else candidate_ids

    wanted = candidate_ids | {c.chunk_id for c in chunks}
    rows = (
        {
            row.id: row
            for row in db.execute(
                select(
                    DocumentChunk.id,
                    DocumentChunk.source_id,
                    DocumentChunk.content,
                    DocumentChunk.chunk_metadata,
                ).where(DocumentChunk.id.in_(wanted))
            ).all()
        }
        if wanted
        else {}
    )

    def chunk_index(chunk_id: int) -> int:
        index = (rows[chunk_id].chunk_metadata or {}).get("chunk_index")
        if index is None:
            raise RuntimeError(f"chunk_metadata에 chunk_index가 없습니다: chunk_id={chunk_id}")
        return int(index)

    def ranked_item(chunk_id: int) -> dict:
        row = rows[chunk_id]
        return {
            "doc_key": id_to_key.get(str(row.source_id), f"unknown:{row.source_id}"),
            "chunk_index": chunk_index(chunk_id),
            "allowed": chunk_id in allowed_ids,
            "substring_hits": substring_hits_for_chunk(row.content, case.expected_substrings),
        }

    fields = {
        "retrieve_k": retrieve_k,
        # 이 실행의 하이브리드 풀 배수(HYBRID_OVERFETCH_FACTOR). 오프라인 모의가 같은 풀로 재현하는 데 쓴다.
        "hybrid_overfetch_factor": getattr(get_settings(), "hybrid_overfetch_factor", 3),
        "acl_restricted": restricted,
        "vector_ranked": [{**ranked_item(r["chunk_id"]), "score": r["score"]} for r in vector_raw],
        "bm25_ranked": [{**ranked_item(r.chunk_id), "rank": r.bm25_rank} for r in bm25_raw],
    }
    return fields, {c.chunk_id: chunk_index(c.chunk_id) for c in chunks}


def _seeding_stats(db, workspace_id: str, metrics_dir: Path) -> dict:
    """tmp DB의 source_type별 청크 수와 tmp METRICS_DIR의 임베딩 실측 토큰 합계를 반환합니다.

    토큰은 문서(event "ingestion")·Git("git_ingestion") 인덱싱 레코드의 embedding_provider_tokens 합입니다.
    레코드가 없거나 하나라도 값이 None(실측 없음)이면 추정하지 않고 None으로 둡니다.
    """
    from sqlalchemy import func, select

    from app.db.models import DocumentChunk
    from scripts.metrics_report import load_records

    rows = db.execute(
        select(DocumentChunk.source_type, func.count())
        .where(DocumentChunk.workspace_id == workspace_id)
        .group_by(DocumentChunk.source_type)
    ).all()
    chunks = {getattr(st, "value", st): n for st, n in rows}

    by_event = load_records(Path(metrics_dir))
    tokens = [
        r.get("embedding_provider_tokens")
        for event in ("ingestion", "git_ingestion")
        for r in by_event.get(event, [])
        if r.get("workspace_id") == workspace_id
    ]
    total = None if not tokens or any(t is None for t in tokens) else sum(tokens)
    return {"chunks_by_source_type": chunks, "embedding_provider_tokens": total}


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _meta_path(jsonl_path: Path) -> Path:
    return jsonl_path.with_name(f"{jsonl_path.stem}.meta.json")


def _fmt_rate(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def render_preserve_markdown(report: dict) -> str:
    """preserve_report 결과를 markdown 표(전체·카테고리·split)와 보존 실패 케이스 id 목록으로 렌더링합니다."""
    lines = [f"doc_type_mode: {report['doc_type_mode']}"]
    if report.get("chunker_version"):
        lines.append(f"chunker_version: {report['chunker_version']}")
    lines.append("")
    lines += [
        "| 구분 | 정답 문구 수 | 보존 수 | 보존율 | 케이스 보존율 |",
        "|---|---|---|---|---|",
    ]

    def row(label: str, r: dict) -> str:
        return (
            f"| {label} | {r['n_substrings']} | {r['n_preserved']} | {_fmt_rate(r['substring_rate'])} "
            f"| {_fmt_rate(r['case_rate'])} ({r['n_cases_preserved']}/{r['n_cases']}) |"
        )

    lines.append(row("overall", report["overall"]))
    for name, r in report["categories"].items():
        lines.append(row(f"category:{name}", r))
    for name, r in report["splits"].items():
        lines.append(row(f"split:{name}", r))
    counts = report["chunk_counts"]
    lines += ["", "청크 수: " + ", ".join(f"{k}={v}" for k, v in counts["by_source_kind"].items())]
    failed = [c["id"] for c in report["cases"] if not c["preserved_all"]]
    lines += ["", f"보존되지 않은 케이스 ({len(failed)}건): " + (", ".join(failed) if failed else "없음")]
    return "\n".join(lines)


def _render_report(records: list[dict], k: int) -> str:
    """reranked·transformed가 있으면 기준선과의 비교 표를, 없으면 기존 단일 표를 반환합니다."""
    with_rerank = has_reranked(records)
    with_transform = has_transformed(records)
    if not (with_rerank or with_transform):
        return render_markdown(compute_metrics(records, k=k))
    # 기준선은 retrieved 상위 k건만 사용해 비교 대상(top_k건)과 같은 조건으로 비교한다.
    truncated = [
        {**r, "retrieved": [i for i in r["retrieved"] if i["rank"] <= k]} for r in records
    ]
    baseline = compute_metrics(truncated, k=k)
    lines = ["기준선 (retrieved)", render_markdown(baseline)]
    variants = []
    if with_transform:
        variants.append(("변환 (transformed)", "변환", "transformed"))
    if with_rerank:
        variants.append(("리랭크 (reranked)", "리랭크", "reranked"))
    for title, short, source in variants:
        metrics = compute_metrics(records, k=k, source=source)
        lines += [
            "",
            title,
            render_markdown(metrics),
            "",
            f"차이 ({short} - 기준선)",
            render_diff_markdown(baseline, metrics),
        ]
    return "\n".join(lines)


def _chunk_settings_meta() -> dict:
    """메타 파일에 적는 청킹·색인·임베딩 관련 설정값(CHUNKER_VERSION, CHUNK_CONTEXT_MODE, CHUNK_CONTEXT_BM25, GIT_CHUNK_CONTEXT_BODY, BM25_TOKENIZER, EMBEDDING_PROVIDER, EMBEDDING_MODEL)."""
    from app.config import effective_chunk_context_mode, get_settings

    settings = get_settings()
    return {
        "chunker_version": settings.chunker_version,
        "chunk_context_mode": effective_chunk_context_mode(settings),
        "chunk_context_bm25": bool(settings.chunk_context_bm25),
        "git_chunk_context_body": bool(settings.git_chunk_context_body),
        "bm25_tokenizer": settings.bm25_tokenizer,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
    }


def _rerank_settings_meta() -> dict:
    """--rerank 실행의 메타 필드(rerank_provider, 실제 쓰인 리랭크 모델, rerank_candidates)."""
    from app.config import get_settings

    settings = get_settings()
    local = settings.rerank_provider == "local"
    return {
        "rerank_provider": settings.rerank_provider,
        "rerank_model": settings.local_rerank_model if local else settings.rerank_model,
        "rerank_candidates": settings.rerank_candidates,
    }


def _query_transform_settings_meta() -> dict:
    """--query-transform 실행의 메타 필드(query_transform_mode, query_transform_model, query_transform_variants)."""
    from app.config import get_settings

    settings = get_settings()
    return {
        "query_transform_mode": settings.query_transform_mode,
        "query_transform_model": settings.query_transform_model,
        "query_transform_variants": settings.query_transform_variants,
    }


def _query_transform_file_meta(path: Path, stats) -> dict:
    """--query-transform-file 실행의 메타 필드. 설정 모델은 호출되지 않았으므로 파일의 모델 라벨로 덮어씁니다."""
    models = stats.sorted_models
    return {
        "query_transform_source": "file",
        "query_transform_file": str(path),
        "query_transform_file_sha256": stats.sha256,
        "query_transform_file_models": models,
        "query_transform_model": ",".join(models),
    }


def _bm25_tokenizer_name(args) -> str:
    """--bm25-only에서 실제로 쓰는 토크나이저 이름(--tokenizer가 있으면 그 값, 없으면 설정값)."""
    from app.config import get_settings

    return args.tokenizer or get_settings().bm25_tokenizer


def _write_bm25_meta(out_path: Path, args, corpus_chunks: int, mode: str) -> None:
    """--bm25-only 결과의 메타 파일을 씁니다(--live 메타와 같은 형식에 mode 등을 더하고 시딩 통계는 없음)."""
    meta = {
        "mode": mode,
        "doc_type_mode": f"forced:{args.force_doc_type}" if args.force_doc_type else "manifest",
        "manifest": str(args.manifest),
        "cases": str(args.cases),
        "dataset_sha256": dataset_sha256(args.manifest, args.cases),
        "git_sha": _git_sha(),
        **{**_chunk_settings_meta(), "bm25_tokenizer": _bm25_tokenizer_name(args)},
        "top_k": args.top_k,
        "rerank": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus_chunks": corpus_chunks,
        "include_holdout": bool(args.include_holdout),
    }
    if args.fuse_with:
        meta["fuse_with"] = str(args.fuse_with)
    _meta_path(out_path).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run_bm25_only(args) -> int:
    """--bm25-only(+--fuse-with) 실행. API 호출 없이 BM25 단독 또는 저장된 벡터 순위와의 병합 결과를 저장·출력합니다."""
    from scripts.eval import rag_bm25_eval

    entries = load_manifest(args.manifest)
    all_cases = load_cases(args.cases)
    reason = rag_bm25_eval.acl_violation(entries, all_cases)
    if reason:
        print(rag_bm25_eval.ACL_ERROR.format(reason=reason), file=sys.stderr)
        return 1
    cases = rag_bm25_eval.select_cases(all_cases, args.include_holdout)
    corpus = chunk_corpus(entries, args.force_doc_type)

    if args.fuse_with:
        cached = load_cache(args.fuse_with)
        if not cached or not all("vector_ranked" in r for r in cached):
            print(
                "이 캐시에는 벡터 순위 목록이 없습니다. --live --dump-ranks로 다시 수집하세요.",
                file=sys.stderr,
            )
            return 2
        meta_file = _meta_path(args.fuse_with)
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        error = rag_bm25_eval.validate_fuse_cache(cached, corpus, meta.get("corpus_chunks"))
        if error:
            print(error, file=sys.stderr)
            return 1
        try:
            records = rag_bm25_eval.collect_fused_records(
                cases, entries, corpus, cached, args.top_k, _bm25_tokenizer_name(args)
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        mode = "bm25_fused"
    else:
        records = rag_bm25_eval.collect_bm25_records(
            cases, entries, corpus, args.top_k, _bm25_tokenizer_name(args)
        )
        mode = "bm25_only"

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = args.out or _DEFAULT_CACHE_DIR / f"rag-bm25-{stamp}.jsonl"
    save_cache(out_path, records)
    _write_bm25_meta(out_path, args, len(corpus), mode)
    print(f"수집 완료: {len(records)}건 (mode={mode}) -> {out_path}\n")
    print(_render_report(records, args.top_k))
    return 0


_BENCH_CHUNKS = 1000
_BENCH_QUERIES = 100


def render_tokenizer_bench(rows: list[dict]) -> str:
    """benchmark_tokenizers 결과를 markdown 표로 만듭니다(색인 구축은 current 대비 배율, kiwi 워밍업은 표 아래 한 줄)."""
    base = next((r["build_s"] for r in rows if r["name"] == "current"), None)
    lines = [
        "| 토큰화 | 색인 구축(s) | current 대비 | 질의 토큰화 평균(ms) | 질의 토큰화 p95(ms) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        ratio = f"{r['build_s'] / base:.1f}x" if base else "-"
        lines.append(
            f"| {r['name']} | {r['build_s']:.3f} | {ratio} | {r['query_mean_ms']:.3f} | {r['query_p95_ms']:.3f} |"
        )
    for r in rows:
        if r["name"] == "kiwi":
            lines.append("")
            lines.append(f"kiwi 워밍업(모델 로딩 포함 첫 호출): {r['warmup_s']:.2f}s")
    for r in rows:
        if r.get("rebuild_s") is not None:
            ratio = f" (current 대비 {r['rebuild_s'] / base:.1f}x)" if base else ""
            lines.append(f"{r['name']} 토큰 재사용 후 색인 재구축: {r['rebuild_s']:.3f}s{ratio}")
    return "\n".join(lines)


def _run_tokenizer_bench(args) -> int:
    """--tokenizer-bench 실행. 코퍼스 청크 1,000건·tune 질문 100건을 순환해 토크나이저별 시간을 출력합니다."""
    from itertools import cycle, islice

    from scripts.eval import rag_bm25_eval

    entries = load_manifest(args.manifest)
    corpus = chunk_corpus(entries, args.force_doc_type)
    cases = [c for c in load_cases(args.cases) if c.split == "tune"]
    if not corpus or not cases:
        print("코퍼스 청크 또는 tune 케이스가 없어 측정할 수 없습니다.", file=sys.stderr)
        return 1
    texts = [rag_bm25_eval.bm25_index_text(c) for c in islice(cycle(corpus), _BENCH_CHUNKS)]
    queries = [c.question for c in islice(cycle(cases), _BENCH_QUERIES)]
    rows = rag_bm25_eval.benchmark_tokenizers(texts, queries)
    print(f"청크 {len(texts)}건(코퍼스 {len(corpus)}건 순환), 질의 {len(queries)}건(tune 케이스 {len(cases)}건 순환)\n")
    print(render_tokenizer_bench(rows))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "RAG 검색 품질/접근 제어 평가(X2). --live로 실 임베딩 API를 호출해 결과를 저장하거나, "
            "--from-cache로 저장된 결과를 집계합니다(API 호출 없음)."
        )
    )
    parser.add_argument("--live", action="store_true", help="RUN_LIVE_LLM=1 필요(임베딩 비용 발생).")
    parser.add_argument("--from-cache", type=Path, default=None, help="--live로 생성된 jsonl 경로.")
    parser.add_argument("--limit", type=int, default=None, help="--live 시 처리할 케이스 수 제한.")
    parser.add_argument("--top-k", type=int, default=5, help="검색 top_k 및 recall@k의 k (기본 5).")
    parser.add_argument(
        "--manifest", type=Path, default=DEFAULT_MANIFEST, help="--live 시 사용할 문서 manifest.json 경로."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="--live 시 사용할 케이스 jsonl 경로.")
    parser.add_argument(
        "--out", type=Path, default=None, help="--live 결과 저장 경로 (기본: data/eval/rag-{ts}.jsonl)"
    )
    parser.add_argument(
        "--force-doc-type",
        default=None,
        help="manifest의 ingest_doc_type을 무시하고 모든 문서를 이 doc_type으로 인덱싱/청킹(예: md).",
    )
    parser.add_argument(
        "--preserve-report",
        action="store_true",
        help="API 없이 청킹만으로 정답 문구 보존율을 출력합니다(게이트 불필요).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="--live 시 리랭크 결과(reranked)도 수집. RERANK_ENABLED=true 필요(RERANK_PROVIDER=llm이면 LLM 호출 발생, local이면 API 호출 없음).",
    )
    parser.add_argument(
        "--query-transform",
        action="store_true",
        help="--live 시 질의 변환 검색 결과(transformed)도 수집. QUERY_TRANSFORM_MODE=multi_query|hyde 필요(케이스당 LLM 호출 1회 추가).",
    )
    parser.add_argument(
        "--query-transform-file",
        type=Path,
        default=None,
        help="--query-transform 시 질의 변환 모델 호출 대신 미리 만든 모델 출력 파일(JSONL)에서 읽습니다(API 호출 없음).",
    )
    parser.add_argument(
        "--rerank-interval",
        type=float,
        default=0.0,
        help="--rerank 시 케이스 간 대기 초 (리랭크 모델의 분당 요청 제한 회피, 기본 0).",
    )
    parser.add_argument(
        "--rerank-retries",
        type=int,
        default=0,
        help="--rerank 시 429(요청 제한)로 fallback한 케이스를 백오프 후 다시 시도하는 최대 횟수 (기본 0).",
    )
    parser.add_argument(
        "--embed-retries",
        type=int,
        default=0,
        help="--live 시 임베딩 호출이 429(요청 제한)로 실패하면 백오프 후 다시 시도하는 최대 횟수 (기본 0, 평가 전용).",
    )
    parser.add_argument(
        "--no-access-filter",
        action="store_true",
        help="--live 시 모든 케이스를 전체 권한으로 검색합니다(채점은 케이스의 forbidden_doc_keys 그대로).",
    )
    parser.add_argument(
        "--dump-ranks",
        type=int,
        nargs="?",
        const=60,
        default=0,
        help="--live 시 벡터·BM25 후보 순위 목록을 접근 제어 필터 이전 기준으로 N건까지 저장 (값 없이 쓰면 60).",
    )
    parser.add_argument(
        "--pool-sim",
        action="store_true",
        help="--from-cache 시 순위 목록(--dump-ranks 캐시)으로 후보 풀·병합 변형을 오프라인 모의합니다.",
    )
    parser.add_argument(
        "--include-holdout",
        action="store_true",
        help="--pool-sim 시 holdout 케이스도 집계에 포함합니다(기본은 tune/split 없음만).",
    )
    parser.add_argument(
        "--structure-report",
        action="store_true",
        help="API 없이 청크 구조 지표(블록 절단율, 원문 일치율, Git 문맥 보유율, 청크 통계)를 출력합니다.",
    )
    parser.add_argument("--verbose", action="store_true", help="--structure-report 시 문서별 행과 잘린 블록 목록도 출력.")
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="임베딩 없이 BM25 단독 평가(접근 제한이 없는 케이스 전용, 홀드아웃은 기본 제외).",
    )
    parser.add_argument(
        "--fuse-with",
        type=Path,
        default=None,
        help="--bm25-only 시 --dump-ranks 캐시의 벡터 순위에 지금 코드의 BM25 목록을 병합해 하이브리드 결과를 만듭니다.",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["current", "bigram_all", "josa_strip", "kiwi"],
        default=None,
        help="--bm25-only 시 BM25 토크나이저를 설정(BM25_TOKENIZER) 대신 지정합니다.",
    )
    parser.add_argument(
        "--tokenizer-bench",
        action="store_true",
        help="API 없이 토크나이저 네 가지의 색인 구축·질의 토큰화 시간을 측정해 markdown 표로 출력합니다.",
    )
    args = parser.parse_args(argv)

    if args.tokenizer_bench:
        if args.live or args.from_cache or args.bm25_only or args.structure_report or args.preserve_report:
            parser.error(
                "--tokenizer-bench는 --live/--from-cache/--bm25-only/--structure-report/--preserve-report와 함께 쓸 수 없습니다."
            )
    if args.tokenizer and not args.bm25_only:
        parser.error("--tokenizer는 --bm25-only와 함께만 사용할 수 있습니다.")

    if args.structure_report:
        if args.live or args.from_cache:
            parser.error("--structure-report는 --live/--from-cache와 함께 쓸 수 없습니다.")
    elif args.verbose:
        parser.error("--verbose는 --structure-report와 함께만 사용할 수 있습니다.")
    if args.bm25_only:
        if args.live or args.from_cache or args.rerank or args.query_transform or args.dump_ranks:
            parser.error("--bm25-only는 --live/--from-cache/--rerank/--query-transform/--dump-ranks와 함께 쓸 수 없습니다.")
    elif args.fuse_with:
        parser.error("--fuse-with는 --bm25-only와 함께만 사용할 수 있습니다.")
    if sum([args.structure_report, args.preserve_report, args.bm25_only]) > 1:
        parser.error("--structure-report, --preserve-report, --bm25-only는 동시에 지정할 수 없습니다.")

    if args.live and args.from_cache:
        parser.error("--live와 --from-cache는 동시에 지정할 수 없습니다.")
    if args.rerank and not args.live:
        parser.error("--rerank는 --live와 함께만 사용할 수 있습니다.")
    if args.query_transform and not args.live:
        parser.error("--query-transform은 --live와 함께만 사용할 수 있습니다.")
    if args.query_transform_file and not args.query_transform:
        parser.error("--query-transform-file은 --query-transform과 함께만 사용할 수 있습니다.")
    if args.no_access_filter and not args.live:
        parser.error("--no-access-filter는 --live와 함께만 사용할 수 있습니다.")
    if args.embed_retries < 0:
        parser.error("--embed-retries는 0 이상이어야 합니다.")
    if args.embed_retries > 0 and not args.live:
        parser.error("--embed-retries는 --live와 함께만 사용할 수 있습니다.")
    if args.pool_sim and not args.from_cache:
        parser.error("--pool-sim은 --from-cache와 함께만 사용할 수 있습니다.")
    if args.include_holdout and not (args.pool_sim or args.bm25_only):
        parser.error("--include-holdout은 --pool-sim 또는 --bm25-only(--fuse-with 포함)와 함께만 사용할 수 있습니다.")
    if args.dump_ranks and not args.live:
        parser.error("--dump-ranks는 --live와 함께만 사용할 수 있습니다.")
    if args.dump_ranks < 0:
        parser.error("--dump-ranks는 0 이상이어야 합니다.")
    if args.dump_ranks:
        from app.config import get_settings

        retrieve_k = max(args.top_k, get_settings().rerank_candidates) if args.rerank else args.top_k
        # 접근 제어 재조회가 풀 배수를 2배(상한 12)로 늘리므로 그 최대 깊이만큼 기록해야 한다.
        max_factor = min(get_settings().hybrid_overfetch_factor * 2, 12)
        if args.dump_ranks < retrieve_k * max_factor:
            parser.error(
                f"--dump-ranks는 retrieve_k x {max_factor} = {retrieve_k * max_factor} 이상이어야 합니다 "
                f"(접근 제어 재조회가 후보 풀을 retrieve_k x {max_factor}까지 늘리기 때문)."
            )

    if args.structure_report:
        report = structure_report(load_manifest(args.manifest), args.force_doc_type)
        print(render_structure_markdown(report, verbose=args.verbose))
        return 0

    if args.tokenizer_bench:
        return _run_tokenizer_bench(args)

    if args.bm25_only:
        return _run_bm25_only(args)

    if args.preserve_report:
        report = preserve_report(load_manifest(args.manifest), load_cases(args.cases), args.force_doc_type)
        print(render_preserve_markdown(report))
        return 0

    if args.from_cache:
        meta_file = _meta_path(args.from_cache)
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else None
        cached = load_cache(args.from_cache)
        if args.pool_sim and not any("vector_ranked" in r for r in cached):
            print(
                "이 캐시에는 벡터·BM25 순위 목록이 없습니다. --live --dump-ranks로 다시 수집하세요.",
                file=sys.stderr,
            )
            return 2
        if meta is not None:
            seeding = meta.get("seeding") or {}
            print(
                f"실행 조건: doc_type_mode={meta.get('doc_type_mode')}, "
                f"청크 수={seeding.get('chunks_by_source_type')}, "
                f"임베딩 토큰={seeding.get('embedding_provider_tokens')}\n"
            )
        if args.pool_sim:
            from scripts.eval.rag_pool_sim import record_depth, render_pool_sim_markdown

            depth = (meta or {}).get("dump_ranks") or max(
                (record_depth(r) for r in cached if "vector_ranked" in r), default=0
            )
            print(
                render_pool_sim_markdown(
                    cached,
                    depth=depth,
                    corpus_chunks=(meta or {}).get("corpus_chunks"),
                    include_holdout=args.include_holdout,
                )
            )
            return 0
        print(_render_report(cached, args.top_k))
        return 0

    if args.live:
        if args.rerank:
            from app.config import get_settings

            if not get_settings().rerank_enabled:
                print(
                    "--rerank는 RERANK_ENABLED=true 설정이 필요합니다(settings.rerank_enabled가 꺼져 있음).",
                    file=sys.stderr,
                )
                return 1
        if args.query_transform:
            from app.config import get_settings

            if get_settings().query_transform_mode == "off":
                print(
                    "--query-transform은 QUERY_TRANSFORM_MODE=multi_query 또는 hyde 설정이 필요합니다"
                    "(settings.query_transform_mode가 off임).",
                    file=sys.stderr,
                )
                return 1
        if args.dump_ranks:
            from app.config import get_settings

            if not get_settings().bm25_enabled:
                print(
                    "--dump-ranks는 하이브리드 검색 경로만 기록하므로 BM25_ENABLED=true 설정이 필요합니다.",
                    file=sys.stderr,
                )
                return 1
        if not _live_enabled():
            print(
                "RUN_LIVE_LLM=1 과 비어있지 않은 GMS_API_KEY가 필요합니다 (docs/rag-eval.md 참고). "
                "임베딩 API를 실제 호출합니다. EMBEDDING_PROVIDER=local이면 GMS_API_KEY는 필요 없습니다.",
                file=sys.stderr,
            )
            return 1
        seeding_stats: dict = {}
        replay_stats = None
        with contextlib.ExitStack() as stack:
            if args.query_transform_file:
                from scripts.eval.rag_offline_llm import patch_query_transform_from_file

                replay_stats = stack.enter_context(patch_query_transform_from_file(args.query_transform_file))
            records = asyncio.run(
                _collect_records(
                    args.limit,
                    args.top_k,
                    args.manifest,
                    args.cases,
                    rerank=args.rerank,
                    rerank_interval=args.rerank_interval,
                    rerank_retries=args.rerank_retries,
                    query_transform=args.query_transform,
                    force_doc_type=args.force_doc_type,
                    seeding_stats=seeding_stats,
                    dump_ranks=args.dump_ranks,
                    no_access_filter=args.no_access_filter,
                    embed_retries=args.embed_retries,
                )
            )
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_path = args.out or _DEFAULT_CACHE_DIR / f"rag-{stamp}.jsonl"
        save_cache(out_path, records)
        meta = {
            "doc_type_mode": f"forced:{args.force_doc_type}" if args.force_doc_type else "manifest",
            "manifest": str(args.manifest),
            "cases": str(args.cases),
            "dataset_sha256": dataset_sha256(args.manifest, args.cases),
            "git_sha": _git_sha(),
            **_chunk_settings_meta(),
            "top_k": args.top_k,
            "rerank": bool(args.rerank),
            **(_rerank_settings_meta() if args.rerank else {}),
            **(_query_transform_settings_meta() if args.query_transform else {}),
            **(_query_transform_file_meta(args.query_transform_file, replay_stats) if replay_stats else {}),
            "access_filter": not args.no_access_filter,
            "embed_retries": args.embed_retries,
            "embed_retry_count": seeding_stats.get("embed_retry_count", 0),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seeding": {
                "chunks_by_source_type": seeding_stats.get("chunks_by_source_type"),
                "embedding_provider_tokens": seeding_stats.get("embedding_provider_tokens"),
            },
        }
        if args.dump_ranks:
            by_type = seeding_stats.get("chunks_by_source_type")
            meta["dump_ranks"] = args.dump_ranks
            meta["retrieve_k"] = retrieve_k
            meta["hybrid_overfetch_factor"] = get_settings().hybrid_overfetch_factor
            meta["corpus_chunks"] = sum(by_type.values()) if by_type else None
        _meta_path(out_path).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if replay_stats is not None:
            print(
                f"질의 변환 파일 조회: 적중 {replay_stats.hits}건, 없음 {replay_stats.misses}건",
                file=sys.stderr,
            )
        print(f"수집 완료: {len(records)}건 -> {out_path}\n")
        print(_render_report(records, args.top_k))
        return 0

    parser.error("--live, --from-cache, --bm25-only, --structure-report, --preserve-report 중 하나를 지정하세요.")
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
