"""
RAG 답변 품질 평가 CLI.

- --live: 조직 문서 셋(기본 ORG_MANIFEST)을 임시 sqlite DB와 임시 벡터 저장소에 시딩하고(rag_eval.py --live와 같은 방식),
  선택한 케이스마다 실제 답변 경로 app/core/chat_pipeline.py::run을 한 번 끝까지 소비합니다(단일 턴, 빈 히스토리, 전체 권한).
  리랭크(RERANK_*), 질의 변환(QUERY_TRANSFORM_MODE), 청킹, 임베딩 제공자는 실행 시점의 설정을 그대로 따릅니다.
  임베딩·메인 LLM·그라운딩 LLM(설정에 따라 리랭크·질의 변환 호출 포함)을 실제로 호출하므로 비용이 듭니다. RUN_LIVE_LLM=1과 GMS_API_KEY가 필요합니다.
  레코드는 data/eval/rag-answer-{YYYYmmdd-HHMMSS}.jsonl(또는 --out)과 같은 이름의 .meta.json으로 저장하고 markdown 리포트를 출력합니다.
- --from-cache PATH [--include-holdout]: 저장된 레코드의 답변·기준 사실로 사실/거절 점수를 다시 계산하고, 청크 원문이 필요한
  점수(context_hit, citation_doc_hit, 미지원 숫자)는 저장된 값을 읽어 리포트를 출력합니다. app/DB/네트워크에 접근하지 않습니다.

오프라인 생성 (--live, API 호출 없음, scripts/eval/rag_offline_llm.py)
- --export-prompts PATH: 케이스마다 파이프라인을 끝까지 돌리되 메인 LLM 호출 자리에서 프롬프트만 기록해 PATH(JSONL)에 씁니다
  (id, key, system_prompt, messages, max_tokens). 메인 LLM까지 가지 못한 케이스는 줄이 없습니다. 이 모드에서는 --out 레코드와
  리포트를 만들지 않습니다(자리표시 답변은 채점 대상이 아님). 메타 파일은 PATH 옆에 <이름>.meta.json으로 씁니다.
- --answers-file PATH: 메인 LLM 호출을 모델 출력 파일({"key","answer","model"})의 프롬프트 키 조회로 대체해 평소처럼 채점합니다.
  키가 없는 케이스는 오류 레코드가 됩니다.
- --query-transform-file PATH: 질의 변환 모델 호출을 모델 출력 파일 조회로 대체합니다(QUERY_TRANSFORM_MODE가 off가 아니어야 함).
- 두 모드 모두 그라운딩 판정 LLM은 꺼서 유사도 fallback 경로를 씁니다(임계치 검사는 그대로 수행).

격리 (--live)
1. 실 DB: 파이프라인에는 임시 sqlite 세션만 넘기며, 실행 중에는 SessionLocal(app.db.session과 인덱싱 파이프라인 3곳)을
   예외를 던지는 함수로 바꿔 어떤 경로든 실 DB를 열면 실패하게 합니다.
2. 시맨틱 캐시: settings.semantic_cache_enabled가 켜져 있으면 시작하지 않습니다(캐시된 답변이 케이스별 측정을 오염시킴).
3. 메트릭 파일: METRICS_DIR을 임시 디렉터리로 돌리고(rag_eval.py와 같은 방식) 종료 시 환경 변수와 설정 캐시를 되돌립니다.
4. Spring: 답변 경로에는 Spring 호출이 없습니다(작성자 조회는 인덱싱 경로에만 있고 seed_docset_async가 대체).

사용법:
    RUN_LIVE_LLM=1 PYTHONPATH=. python3 scripts/eval/rag_answer_eval.py --live [--limit N] [--origin seed|all]
        [--split tune|holdout|all] [--categories a,b] [--role developer] [--embed-retries N]
        [--manifest PATH] [--cases PATH] [--answers PATH] [--out PATH]
        [--query-transform-file PATH] [--export-prompts PATH | --answers-file PATH]
    PYTHONPATH=. python3 scripts/eval/rag_answer_eval.py --from-cache data/eval/rag-answer-....jsonl [--include-holdout]

지표 정의와 한계는 docs/rag-eval-org-dataset.md 의 "답변 품질 평가"를 참고하세요.
"""

import argparse
import asyncio
import contextlib
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # 파일 경로로 직접 실행할 때 레포 루트를 import 경로에 추가합니다.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.eval.rag_answer_metrics import (  # noqa: E402
    SCORE_KEYS,
    compute_answer_metrics,
    render_markdown,
    rescore_records,
    score_record,
    unsupported_numbers,
)
from scripts.eval.rag_docset import (  # noqa: E402
    ORG_ANSWERS,
    ORG_CASES,
    ORG_MANIFEST,
    GoldAnswer,
    RagCase,
    dataset_sha256,
    load_answers,
    load_cases,
    seed_docset_async,
)
from scripts.eval.rag_eval import (  # noqa: E402
    _DEFAULT_CACHE_DIR,
    _chunk_settings_meta,
    _embed_retry_patch,
    _git_sha,
    _meta_path,
    _query_transform_settings_meta,
    _rerank_settings_meta,
    _seeding_stats,
    load_cache,
    save_cache,
)
from scripts.eval.rag_eval_metrics import substring_hits_for_chunk  # noqa: E402

# 기본 역할. 여섯 직무 프롬프트는 모두 관점이 있으며(app/core/llm/persona_prompts.py), 이 가운데 developer는
# 구체적인 값·스펙을 먼저 제시하라는 지시라 배경 설명과 학습 경로를 덧붙이는 newcomer나 비즈니스 영향을 강조하는 planner보다
# 답변이 짧고 값 중심입니다. 평가 문서가 팀 문서 전반이라 어느 역할도 완전히 중립은 아니며 --role로 바꿀 수 있습니다.
DEFAULT_ROLE = "developer"
_SESSION_ID = "answer-eval-session"
_USER_ID = "answer-eval-user"
_SPLIT_CHOICES = ("tune", "holdout", "all")
_ORIGIN_CHOICES = ("seed", "all")


def _live_enabled(offline: bool = False) -> bool:
    """RUN_LIVE_LLM=1 이고 settings.gms_api_key가 비어 있지 않을 때만 True.

    메인 LLM·그라운딩 LLM이 항상 호출되므로 임베딩 제공자와 무관하게 키를 요구합니다.
    offline=True(--export-prompts/--answers-file)는 LLM API를 호출하지 않으므로 임베딩 제공자가 local이면 키 없이도 허용합니다.
    """
    import os

    if os.environ.get("RUN_LIVE_LLM") != "1":
        return False
    from app.config import get_settings

    settings = get_settings()
    if offline and settings.embedding_provider == "local":
        return True
    return bool(settings.gms_api_key)


def _offline_api_blockers(has_transform_file: bool) -> list[str]:
    """오프라인 모드인데도 API를 호출하게 되는 설정. 키가 비어 있을 때만 의미가 있어 호출부가 조건을 건다."""
    from app.config import get_settings

    settings = get_settings()
    blockers = []
    if settings.rerank_enabled and settings.rerank_provider == "llm":
        blockers.append("RERANK_ENABLED=true 와 RERANK_PROVIDER=llm 은 리랭크 모델 API를 호출합니다(RERANK_PROVIDER=local 사용).")
    if settings.query_transform_mode != "off" and not has_transform_file:
        blockers.append("QUERY_TRANSFORM_MODE가 off가 아니면 질의 변환 모델 API를 호출합니다(--query-transform-file 사용).")
    return blockers


def select_cases(
    cases: list[RagCase],
    origin: str = "seed",
    split: str = "tune",
    categories: list[str] | None = None,
    limit: int | None = None,
) -> list[RagCase]:
    """수집할 케이스를 고릅니다. id 순으로 정렬한 뒤 앞에서 limit건(결정적)."""
    picked = [
        c
        for c in cases
        if (origin == "all" or c.origin == "seed")
        and (split == "all" or c.split == split)
        and (not categories or c.category in categories)
    ]
    picked.sort(key=lambda c: c.id)
    return picked[:limit] if limit is not None else picked


def gold_for(case: RagCase, answers: dict[str, GoldAnswer]) -> GoldAnswer | None:
    """케이스의 기준 답변. 증강 질문은 씨앗(seed_id)의 기준 답변을 씁니다."""
    return answers.get(case.seed_id or case.id)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextlib.contextmanager
def _forbid_session_local():
    """실행 중 SessionLocal로 실 DB를 여는 코드를 막습니다(호출 시 RuntimeError). 종료 시 원래 객체로 복원합니다."""
    import importlib

    def _blocked(*args, **kwargs):
        raise RuntimeError("답변 평가 중에는 SessionLocal(실 DB)을 열 수 없습니다.")

    modules = [
        importlib.import_module(name)
        for name in (
            "app.db.session",
            "app.pipelines.document_ingestion",
            "app.pipelines.git_ingestion",
            "app.pipelines.owner_answer_ingestion",
        )
    ]
    originals = [(m, m.SessionLocal) for m in modules]
    try:
        for module, _ in originals:
            module.SessionLocal = _blocked
        yield
    finally:
        for module, original in originals:
            module.SessionLocal = original


def _load_chunks(db, chunk_ids: list[int]) -> dict[int, dict]:
    """document_chunks(AI 도메인 테이블)에서 청크 content와 chunk_index를 읽습니다."""
    from sqlalchemy import select

    from app.db.models import DocumentChunk

    if not chunk_ids:
        return {}
    rows = db.execute(
        select(DocumentChunk.id, DocumentChunk.content, DocumentChunk.chunk_metadata).where(
            DocumentChunk.id.in_(set(chunk_ids))
        )
    ).all()
    return {
        row.id: {"content": row.content, "chunk_index": (row.chunk_metadata or {}).get("chunk_index")} for row in rows
    }


async def _answer_one(case: RagCase, role, workspace_id: str, db, id_to_key: dict[str, str], gold: GoldAnswer | None) -> dict:
    """케이스 하나를 chat_pipeline.run으로 답하게 하고 레코드를 만듭니다(청크 원문은 저장하지 않음)."""
    from app.core import chat_pipeline
    from app.schemas.chat import ChatRequest

    request = ChatRequest(
        session_id=_SESSION_ID,
        content=case.question,
        conversation_history=[],
        workspace_id=workspace_id,
        user_id=_USER_ID,
        role=role,
        accessible_task_ids=None,
        can_view_restricted=True,
    )
    parts: list[str] = []
    done: dict | None = None
    first_token_at: float | None = None
    start = time.perf_counter()
    async for event in chat_pipeline.run(request, db):
        if event.event == "token":
            if first_token_at is None:
                first_token_at = time.perf_counter()
            parts.append(event.data["text"])
        elif event.event == "done":
            done = event.data
    latency_ms = (time.perf_counter() - start) * 1000
    if done is None:
        raise RuntimeError("done 이벤트 없이 스트림이 끝났습니다.")

    answer = "".join(parts)
    chunks = _load_chunks(db, [c["chunk_id"] for c in done["citations"]])
    citations = []
    context_parts: list[str] = []
    for c in done["citations"]:
        chunk = chunks.get(c["chunk_id"], {"content": "", "chunk_index": None})
        citations.append(
            {
                "doc_key": id_to_key.get(str(c["source_id"]), f"unknown:{c['source_id']}"),
                "chunk_id": c["chunk_id"],
                "chunk_index": chunk["chunk_index"],
                "similarity": c["similarity_score"],
                "substring_hit": bool(substring_hits_for_chunk(chunk["content"], case.expected_substrings)),
            }
        )
        # 모델이 본 컨텍스트에는 제목도 들어 있으므로(chat_pipeline._format_context) 제목의 숫자도 근거로 인정합니다.
        context_parts.append(f"{c['title']}\n{chunk['content']}")
    cited_context = "\n\n".join(context_parts)
    unsupported = unsupported_numbers(answer, cited_context, case.question)

    record = {
        "id": case.id,
        "category": case.category,
        "split": case.split,
        "origin": case.origin,
        "seed_id": case.seed_id,
        "question": case.question,
        "expected_doc_keys": case.expected_doc_keys,
        "expected_substrings": case.expected_substrings,
        "answer": answer,
        "is_groundable": done["is_groundable"],
        "confidence": done["confidence"],
        "citations": citations,
        "answer_facts": list(gold.answer_facts) if gold else None,
        "cited_context_chars": len(cited_context),
        "unsupported_numbers": unsupported,
        "latency_ms": latency_ms,
        "ttft_ms": (first_token_at - start) * 1000 if first_token_at is not None else None,
        "token_usage": done["token_usage"],
    }
    record["scores"] = score_record(record, unsupported)
    return record


def _error_record(case: RagCase, gold: GoldAnswer | None, exc: Exception) -> dict:
    return {
        "id": case.id,
        "category": case.category,
        "split": case.split,
        "origin": case.origin,
        "seed_id": case.seed_id,
        "question": case.question,
        "expected_doc_keys": case.expected_doc_keys,
        "expected_substrings": case.expected_substrings,
        "answer_facts": list(gold.answer_facts) if gold else None,
        "error": f"{type(exc).__name__}: {exc}",
        "scores": dict.fromkeys(SCORE_KEYS),
    }


async def _collect_records(
    cases: list[RagCase],
    answers: dict[str, GoldAnswer],
    manifest_path: Path,
    role,
    seeding_stats: dict | None = None,
    embed_retries: int = 0,
    transform_file: Path | None = None,
    answers_file: Path | None = None,
    export_prompts: bool = False,
    offline_info: dict | None = None,
) -> list[dict]:
    """tmp 워크스페이스를 시드하고 케이스마다 chat_pipeline.run을 호출합니다. 게이트는 main의 책임입니다.

    transform_file/answers_file/export_prompts는 모델 호출을 파일 조회·프롬프트 기록으로 대체합니다
    (scripts/eval/rag_offline_llm.py). offline_info(dict)를 주면 exports(프롬프트 줄 목록), answer_stats,
    transform_stats를 채웁니다. 내보내기 모드의 레코드는 자리표시 답변이므로 호출부가 저장·채점하지 않습니다.
    """
    import os

    from scripts.eval import rag_offline_llm as offline

    from app.config import get_settings
    from app.db.vector_store import get_vector_store

    env_keys = ("VECTOR_STORE_PATH", "METRICS_DIR")
    saved_env = {key: os.environ.get(key) for key in env_keys}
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
        db = None
        try:
            if get_settings().semantic_cache_enabled:
                raise RuntimeError("SEMANTIC_CACHE_ENABLED가 켜져 있으면 답변 평가를 실행할 수 없습니다.")
            db, workspace_id, doc_ids = await seed_docset_async(tmp_path, manifest_path)
            id_to_key = {str(v): k for k, v in doc_ids.items()}
            if seeding_stats is not None:
                seeding_stats.update(_seeding_stats(db, workspace_id, metrics_dir))
            records = []
            export = answer_stats = transform_stats = None
            with contextlib.ExitStack() as stack:
                stack.enter_context(_forbid_session_local())
                if transform_file:
                    transform_stats = stack.enter_context(offline.patch_query_transform_from_file(transform_file))
                if export_prompts:
                    export = stack.enter_context(offline.export_prompts_patch())
                elif answers_file:
                    answer_stats = stack.enter_context(offline.replay_answers_patch(answers_file))
                exports: list[dict] = []
                for case in cases:
                    gold = gold_for(case, answers)
                    before = len(export.records) if export is not None else 0
                    try:
                        record = await _answer_one(case, role, workspace_id, db, id_to_key, gold)
                    except Exception as exc:  # 한 케이스의 실패가 긴 실행 전체를 버리지 않게 기록하고 계속합니다.
                        print(f"{case.id}: {type(exc).__name__}: {exc}", file=sys.stderr)
                        record = _error_record(case, gold, exc)
                    if answers_file:
                        main_usage = (record.get("token_usage") or {}).get("main") or {}
                        record["answer_source"] = "file"
                        record["answer_model"] = main_usage.get("model")
                    if export is not None and not record.get("error") and len(export.records) > before:
                        exports.append({"id": case.id, **export.records[before]})
                    records.append(record)
            if offline_info is not None:
                offline_info.update(exports=exports, answer_stats=answer_stats, transform_stats=transform_stats)
            if seeding_stats is not None and embed_retries > 0:
                seeding_stats["embed_retry_count"] = retry_counter.get("count", 0)
            return records
        finally:
            if db is not None:
                db.close()
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            get_settings.cache_clear()
            get_vector_store.cache_clear()


def _build_parser() -> argparse.ArgumentParser:
    from app.core.llm.persona_prompts import PersonaRole

    p = argparse.ArgumentParser(
        description=(
            "RAG 답변 품질 평가. --live로 실제 답변 경로(chat_pipeline.run)를 호출해 저장하거나(LLM·임베딩 비용 발생), "
            "--from-cache로 저장된 결과를 다시 집계합니다(API 호출 없음)."
        )
    )
    p.add_argument("--live", action="store_true", help="RUN_LIVE_LLM=1 필요(LLM·임베딩 비용 발생).")
    p.add_argument("--from-cache", type=Path, default=None, help="--live로 생성된 jsonl 경로.")
    p.add_argument("--include-holdout", action="store_true", help="--from-cache 리포트에 holdout도 포함합니다.")
    p.add_argument("--manifest", type=Path, default=ORG_MANIFEST)
    p.add_argument("--cases", type=Path, default=ORG_CASES)
    p.add_argument("--answers", type=Path, default=ORG_ANSWERS)
    p.add_argument("--out", type=Path, default=None, help="--live 결과 저장 경로 (기본: data/eval/rag-answer-{ts}.jsonl)")
    p.add_argument("--origin", choices=_ORIGIN_CHOICES, default="seed", help="수집할 케이스의 출처 (기본 seed).")
    p.add_argument(
        "--split", choices=_SPLIT_CHOICES, default="tune", help="수집할 split (기본 tune, 답변 생성이 비싸므로 holdout은 요청할 때만)."
    )
    p.add_argument("--categories", default=None, help="쉼표 구분 카테고리 목록(기본 전체).")
    p.add_argument("--limit", type=int, default=None, help="선택한 케이스를 id 순으로 정렬한 뒤 앞에서 N건.")
    p.add_argument(
        "--role",
        choices=[r.value for r in PersonaRole],
        default=DEFAULT_ROLE,
        help=f"답변 페르소나 역할 (기본 {DEFAULT_ROLE}).",
    )
    p.add_argument("--embed-retries", type=int, default=0, help="임베딩 429 재시도 최대 횟수 (기본 0, 평가 전용).")
    p.add_argument(
        "--query-transform-file",
        type=Path,
        default=None,
        help="질의 변환 모델 호출 대신 모델 출력 파일(JSONL)에서 읽습니다. QUERY_TRANSFORM_MODE가 off가 아니어야 합니다.",
    )
    p.add_argument(
        "--export-prompts",
        type=Path,
        default=None,
        help="--live 시 메인 LLM을 호출하지 않고 케이스별 프롬프트만 이 경로(JSONL)에 씁니다(--out 레코드·리포트 없음).",
    )
    p.add_argument(
        "--answers-file",
        type=Path,
        default=None,
        help="--live 시 메인 LLM 대신 모델 출력 파일(JSONL: key, answer, model)의 답변으로 채점합니다.",
    )
    return p


def _report(records: list[dict], include_holdout: bool) -> str:
    return render_markdown(compute_answer_metrics(records, include_holdout=include_holdout))


def _run_meta(args, cases, categories, records, seeding_stats, offline_info, answer_source) -> dict:
    """결과 옆에 저장하는 실행 조건 메타. answer_source가 None이면 일반 --live 실행입니다."""
    from app.config import get_settings

    settings = get_settings()
    meta = {
        "manifest": str(args.manifest),
        "cases": str(args.cases),
        "answers": str(args.answers),
        "dataset_sha256": dataset_sha256(args.manifest, args.cases),
        "answers_sha256": _file_sha256(args.answers),
        "git_sha": _git_sha(),
        **_chunk_settings_meta(),
        "rerank_enabled": bool(settings.rerank_enabled),
        **_rerank_settings_meta(),
        "query_transform_mode": settings.query_transform_mode,
        **_query_transform_settings_meta(),
        "main_model": settings.main_model,
        "grounding_model": settings.grounding_model,
        "role": args.role,
        "selection": {
            "origin": args.origin,
            "split": args.split,
            "categories": categories,
            "limit": args.limit,
        },
        "counts": {
            "cases": len(cases),
            "records": len(records),
            "errors": sum(1 for r in records if r.get("error")),
            "with_gold": sum(1 for r in records if r.get("answer_facts")),
        },
        "semantic_cache_enabled": False,
        "embed_retries": args.embed_retries,
        "embed_retry_count": seeding_stats.get("embed_retry_count", 0),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seeding": {
            "chunks_by_source_type": seeding_stats.get("chunks_by_source_type"),
            "embedding_provider_tokens": seeding_stats.get("embedding_provider_tokens"),
        },
    }
    if args.query_transform_file:
        from scripts.eval.rag_eval import _query_transform_file_meta

        meta.update(_query_transform_file_meta(args.query_transform_file, offline_info["transform_stats"]))
    if answer_source:
        stats = offline_info.get("answer_stats")
        meta["answer_source"] = answer_source
        meta["grounding_judge"] = "disabled(fail-open)"
        if answer_source == "file":
            meta["answers_file_sha256"] = stats.sha256
            meta["answer_models"] = stats.sorted_models
        else:
            meta["answer_models"] = []
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.live == bool(args.from_cache):
        parser.error("--live 또는 --from-cache 중 하나만 지정하세요.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit은 1 이상이어야 합니다.")
    if args.embed_retries < 0:
        parser.error("--embed-retries는 0 이상이어야 합니다.")
    if args.export_prompts and args.answers_file:
        parser.error("--export-prompts와 --answers-file은 동시에 지정할 수 없습니다.")
    for flag, value in (
        ("--query-transform-file", args.query_transform_file),
        ("--export-prompts", args.export_prompts),
        ("--answers-file", args.answers_file),
    ):
        if value and not args.live:
            parser.error(f"{flag}는 --live와 함께만 사용할 수 있습니다.")

    if args.from_cache:
        records = rescore_records(load_cache(args.from_cache))
        if not records:
            print(f"읽을 수 있는 레코드가 없습니다: {args.from_cache}", file=sys.stderr)
            return 1
        print(_report(records, args.include_holdout))
        return 0

    if args.include_holdout:
        parser.error("--include-holdout은 --from-cache와 함께만 사용할 수 있습니다(수집 범위는 --split).")
    offline_mode = bool(args.export_prompts or args.answers_file)
    if not _live_enabled(offline=offline_mode):
        if offline_mode:
            print(
                "RUN_LIVE_LLM=1 과 (EMBEDDING_PROVIDER=local 또는 비어있지 않은 GMS_API_KEY)가 필요합니다 "
                "(docs/rag-eval-org-dataset.md 참고).",
                file=sys.stderr,
            )
        else:
            print(
                "RUN_LIVE_LLM=1 과 비어있지 않은 GMS_API_KEY가 필요합니다 (docs/rag-eval-org-dataset.md 참고). "
                "임베딩과 메인·그라운딩 LLM을 실제 호출합니다.",
                file=sys.stderr,
            )
        return 1
    from app.config import get_settings

    if args.query_transform_file and get_settings().query_transform_mode == "off":
        print(
            "--query-transform-file은 QUERY_TRANSFORM_MODE=multi_query 또는 hyde 설정이 필요합니다(settings.query_transform_mode가 off임).",
            file=sys.stderr,
        )
        return 1
    if offline_mode and not get_settings().gms_api_key:
        blockers = _offline_api_blockers(bool(args.query_transform_file))
        if blockers:
            print("GMS_API_KEY가 비어 있는데 다음 설정이 API를 호출합니다:\n- " + "\n- ".join(blockers), file=sys.stderr)
            return 1

    if get_settings().semantic_cache_enabled:
        print(
            "SEMANTIC_CACHE_ENABLED가 켜져 있어 실행하지 않습니다. 캐시된 답변이 케이스별 측정을 오염시키므로 끄고 다시 실행하세요.",
            file=sys.stderr,
        )
        return 1

    from app.core.llm.persona_prompts import PersonaRole

    categories = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    all_cases = load_cases(args.cases)
    answers = load_answers(args.answers)
    cases = select_cases(all_cases, args.origin, args.split, categories, args.limit)
    if not cases:
        print("선택된 케이스가 없습니다(--origin/--split/--categories 확인).", file=sys.stderr)
        return 1

    seeding_stats: dict = {}
    offline_info: dict = {}
    records = asyncio.run(
        _collect_records(
            cases,
            answers,
            args.manifest,
            PersonaRole(args.role),
            seeding_stats,
            embed_retries=args.embed_retries,
            transform_file=args.query_transform_file,
            answers_file=args.answers_file,
            export_prompts=bool(args.export_prompts),
            offline_info=offline_info,
        )
    )
    if offline_info.get("transform_stats") is not None:
        t_stats = offline_info["transform_stats"]
        print(f"질의 변환 파일 조회: 적중 {t_stats.hits}건, 없음 {t_stats.misses}건", file=sys.stderr)
    if args.export_prompts:
        exports = offline_info["exports"]
        args.export_prompts.parent.mkdir(parents=True, exist_ok=True)
        args.export_prompts.write_text(
            "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in exports), encoding="utf-8"
        )
        errors = sum(1 for r in records if r.get("error"))
        print(
            f"프롬프트 내보내기: {len(exports)}건 -> {args.export_prompts} "
            f"(프롬프트 없음 {len(records) - len(exports)}건, 그중 오류 {errors}건)",
            file=sys.stderr,
        )
        _meta_path(args.export_prompts).write_text(
            json.dumps(
                _run_meta(args, cases, categories, records, seeding_stats, offline_info, "export"),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return 0
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = args.out or _DEFAULT_CACHE_DIR / f"rag-answer-{stamp}.jsonl"
    save_cache(out_path, records)

    meta = _run_meta(
        args, cases, categories, records, seeding_stats, offline_info, "file" if args.answers_file else None
    )
    if args.answers_file:
        stats = offline_info["answer_stats"]
        missing = sum(1 for r in records if str(r.get("error", "")).startswith("LookupError: no offline answer"))
        print(
            f"답변 파일 조회: 적중 {stats.hits}건, 키 없음 {stats.misses}건 (오류 레코드 {missing}건)",
            file=sys.stderr,
        )
    _meta_path(out_path).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"수집 완료: {len(records)}건 -> {out_path}\n")
    print(_report(records, include_holdout=args.split != "tune"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
