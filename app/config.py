"""
앱 전역 설정.

환경 변수(.env)를 로드하여 DB, 벡터스토어, 임베딩, LLM provider, Spring 연동 등에
필요한 설정값을 제공합니다. pydantic-settings의 BaseSettings를 사용합니다.
"""

from functools import lru_cache
from typing import Literal, get_args

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Gemini batchEmbedContents가 받는 taskType 값. embedder.py와 scripts/eval/cache_eval.py가
# 같은 정의를 재사용합니다(embedder → config 단방향 import 유지를 위해 여기에 정의).
EmbeddingTaskType = Literal[
    "RETRIEVAL_QUERY",
    "RETRIEVAL_DOCUMENT",
    "SEMANTIC_SIMILARITY",
    "CLASSIFICATION",
    "CLUSTERING",
    "QUESTION_ANSWERING",
    "FACT_VERIFICATION",
    "CODE_RETRIEVAL_QUERY",
]
EMBEDDING_TASK_TYPES: tuple[str, ...] = get_args(EmbeddingTaskType)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "local"
    log_level: str = "INFO"

    # Internal API 인증
    # Spring Backend -> FastAPI AI Engine 호출 시 X-Internal-Api-Key 헤더로 검증
    internal_api_key: str = "changeme"

    # Database
    database_url: str = "mysql+pymysql://ai_engine_user:changeme@localhost:3306/devbridge_ai"

    # Vector store
    vector_store_provider: str = "chroma"
    vector_store_path: str = "./data/vector_store"

    # GMS 통합 API Key
    # Claude / GPT / Gemini 호출에 공통으로 사용
    gms_api_key: str = ""

    # GMS Provider Base URLs
    # provider.py가 모델명 prefix로 provider를 자동 감지하여 해당 URL을 사용합니다.
    anthropic_base_url: str = "https://gms.ssafy.io/gmsapi/api.anthropic.com"
    openai_base_url: str = "https://gms.ssafy.io/gmsapi/api.openai.com/v1"
    gemini_base_url: str = "https://gms.ssafy.io/gmsapi/generativelanguage.googleapis.com/v1beta"

    # Embeddings
    # Gemini Embedding via GMS
    embedding_model: str = "gemini-embedding-2"
    embedding_model_version: str = "v1"
    # 임베딩 제공자. local이면 sentence-transformers로 이 프로세스 안에서 임베딩을 만들고 API를 호출하지 않으며,
    # 모델 이름은 embedding_model(예: BAAI/bge-m3)을 쓴다. 벡터 차원이 달라지므로 기존 벡터스토어와 섞어 쓸 수 없다(재임베딩 필요).
    # 선택 의존성(local-embed 그룹)이 필요하다.
    embedding_provider: Literal["gemini", "local"] = "gemini"
    # local 제공자의 실행 장치(cpu/mps/cuda 등). None이면 라이브러리가 자동 선택한다.
    local_embedding_device: str | None = None
    local_embedding_batch_size: int = 16

    # Gemini Embedding API는 응답에 실측 토큰 수를 포함하지 않으므로, GMS 과금 단위
    # 기준으로 텍스트 1건당 0.2 토큰을 고정 추정치로 사용합니다(usage_logs 누적용).
    # 실측이 아닌 추정치이며, embedder.EmbedResult.token_source="estimate_per_text"로 표시됩니다.
    embedding_tokens_per_text: float = 0.2

    # 질의 측 임베딩(채팅 질의 / 시맨틱 캐시 / 리트리버 질의)에만 적용되는 Gemini taskType.
    # 문서 인덱싱은 taskType 없이 수행되므로, 값을 바꾸면 검색 유사도 분포가 달라질 수 있습니다.
    # 반드시 평가(docs/semantic-cache-eval.md) 후에만 변경하세요. None이면 taskType을 보내지 않습니다(현행).
    embedding_query_task_type: EmbeddingTaskType | None = None

    # LLM provider
    main_model: str = "claude-sonnet-4-6"
    # 기본값 근거: docs/rewrite-model-eval.md (A5 평가, 품질 동률·지연 약 2.1배 단축)
    rewrite_model: str = "claude-haiku-4-5-20251001"
    grounding_model: str = "gemini-2.5-flash-lite"

    # 메인 답변 생성 스트리밍 호출의 max_tokens (chat_pipeline.run() → call_main_stream()).
    # provider.call_main_stream()의 기본값(4096)과 동일하므로 기본 동작은 변하지 않습니다.
    # 라이브 검증 하네스(tests/live)는 비용 상한을 위해 이 값을 낮춰 override합니다.
    main_max_tokens: int = 4096

    # Day 2 document analysis mode
    # fallback: 실제 모델 API 호출 없이 규칙 기반 분석
    # llm: provider.py의 GMS LLM 호출 구조 사용
    ai_analysis_mode: str = "fallback"

    # Day 2 document analysis model
    # fallback 모드에서는 표시용 모델명으로 사용
    # llm 모드에서는 실제 호출 모델명으로 사용
    document_analysis_model: str = "fallback-v1"

    # push 1회(배치)당 커밋 분석 LLM 호출 상한 (AI_ANALYSIS_MODE=llm일 때만 의미 있음)
    # 0 = 무제한(현행 동작), 양수 = 배치 순서상 앞의 N개 커밋만 LLM 분석,
    # 초과분은 LLM 호출 없이 fallback 휴리스틱(_fallback_analyze_commit)으로 처리
    # (임베딩/인덱싱은 모든 커밋에 대해 그대로 수행)
    commit_analysis_max_per_batch: int = Field(0, ge=0)

    # 상한(commit_analysis_max_per_batch > 0)이 적용될 때 LLM 슬롯을 받을 커밋 선정 기준
    # (AI_ANALYSIS_MODE=llm이고 상한 > 0일 때만 의미 있음. 커밋 처리/인덱싱 순서는 항상 배치 순서 그대로)
    # order: 배치 순서상 앞의 N개(현행 동작), size: 변경 규모가 큰 상위 N개
    # (변경 라인 수 -> 변경 파일 수 -> diff 길이 순, 동률은 배치 순서 유지)
    commit_analysis_cap_priority: Literal["order", "size"] = "order"

    # 커밋 분석 LLM 호출 동시성(push 1회 배치 내). 1 = 순차(현행 동작), N = 최대 N건 동시 호출
    # (DB 접근은 항상 순차. 429가 늘면 값을 낮춘다)
    commit_analysis_concurrency: int = Field(1, ge=1)

    # provider.py 컨텍스트 길이 가드
    max_context_tokens: int = 30000

    # 그라운딩 유사도 1차 필터 임계치
    grounding_similarity_threshold: float = 0.35

    # 그라운딩 2차 판정 시스템 프롬프트 버전 (app/core/rag/grounding_prompts.py의 키)
    # 오타 시 기동 단계에서 실패하도록 Literal로 제한 (키 목록은 GROUNDING_PROMPTS와 동기화)
    grounding_prompt_version: Literal["v1", "v2-strict"] = "v2-strict"
    # 기본값 v2-strict / top-3은 오프라인 평가 2회차(docs/grounding-eval.md) 결과 반영 (이전 동작: v1 / 5)
    # 2차 판정 프롬프트에 넣는 청크 수 (retrieve top_k와 별개, 앞에서부터 사용, 1 이상)
    grounding_judge_top_k: int = Field(3, ge=1)
    # 0이면 제한 없음. 양수면 판정 프롬프트의 청크 content를 이 길이로 자름
    grounding_judge_max_chunk_chars: int = Field(0, ge=0)

    # 리랭커 (기본 off). 켜면 후보 rerank_candidates건을 재정렬해 상위 5건만 사용
    rerank_enabled: bool = False
    # 리랭크 제공자. llm이면 경량 LLM(rerank_model)을 API로 호출하고, local이면 sentence-transformers
    # CrossEncoder를 이 프로세스 안에서 돌려 API를 호출하지 않는다(선택 의존성 local-embed 그룹 필요).
    rerank_provider: Literal["llm", "local"] = "llm"
    rerank_model: str = "gemini-2.5-flash-lite"
    # 리랭크 입력 후보 수 (retrieve top_k, 1 이상)
    rerank_candidates: int = Field(10, ge=1)
    # 하이브리드 검색에서 벡터·BM25 각각 top_k의 몇 배를 가져와 병합할지. 기본 3은 기존 동작.
    # 리랭크를 켜면 top_k가 RERANK_CANDIDATES라 풀이 그 3배가 되는데, 1로 두면 풀과 후보 수가 같아진다.
    hybrid_overfetch_factor: int = Field(3, ge=1, le=12)
    rerank_timeout_seconds: float = Field(2.0, gt=0)
    # 리랭크 프롬프트에 넣는 청크 content 최대 길이
    rerank_max_chunk_chars: int = Field(600, ge=100)
    # local 제공자 전용. 모델 이름, 실행 장치(None이면 자동 선택), 배치 크기, 토크나이저 최대 길이
    local_rerank_model: str = "BAAI/bge-reranker-v2-m3"
    local_rerank_device: str | None = None
    local_rerank_batch_size: int = Field(16, ge=1)
    local_rerank_max_length: int = Field(512, ge=16)

    # 질의 변환 (기본 off). 켜면 검색 직전에 경량 LLM을 1회 호출한다. 시맨틱 캐시 hit 시에는 호출하지 않는다.
    # multi_query=원래 질의에 표현만 바꾼 질의를 더해 각각 검색한 뒤 RRF로 합침,
    # hyde=질문에 답하는 가상 문서 단락을 만들어 그 임베딩으로 벡터 검색(BM25는 원래 질문 사용)
    query_transform_mode: Literal["off", "multi_query", "hyde"] = "off"
    query_transform_model: str = "gemini-2.5-flash-lite"
    # multi_query 모드에서 추가로 만드는 질의 수
    query_transform_variants: int = Field(3, ge=1, le=5)
    # 초과 시 원래 질의로만 검색(fail-open)
    query_transform_timeout_seconds: float = 3.0
    query_transform_max_tokens: int = 256

    # 청크 문맥 보강 임베딩 (기본 off). 켜면 문서 인덱싱 시 청크마다 LLM이 문맥 1~2문장을 생성해
    # 임베딩 입력 앞에만 붙인다(document_chunks.content 원문은 불변). 청크 수만큼 LLM 호출이 추가된다.
    chunk_context_enabled: bool = False
    # 청크 문맥 모드. off=없음, llm=LLM 생성(chunk_context_enabled=True와 같음), rule=문서 제목과 섹션 경로를
    # LLM 호출 없이 붙임. None이면 chunk_context_enabled를 따른다(effective_chunk_context_mode 참고).
    chunk_context_mode: Literal["off", "llm", "rule"] | None = None
    chunk_context_model: str = "gemini-2.5-flash-lite"
    # 문맥 생성 프롬프트에 넣는 문서 전문 최대 길이(초과분은 잘라냄)
    chunk_context_max_doc_chars: int = Field(12000, ge=1000)
    chunk_context_concurrency: int = Field(4, ge=1)
    # True면 BM25 색인에도 chunk_metadata.context를 앞에 붙인다(기본은 content만)
    chunk_context_bm25: bool = False
    # 청커 버전. v2면 Git 커밋을 파일 경계(hunk 단위)로 나누고 청크마다 커밋·파일 문맥을 임베딩 입력 앞에 붙인다.
    # 문서는 포맷을 판별해 마크다운은 헤더 섹션·표·코드 블록 경계로, 일반 텍스트는 원문의 연속 구간으로 나눈다.
    # 기본 v1은 기존 동작을 그대로 유지한다.
    chunker_version: Literal["v1", "v2"] = "v1"
    # Git 커밋 청킹 v2에서 diff 청크의 문맥에 커밋 메시지 본문까지 넣을지. 기본 False는 제목 줄만(기존 동작).
    git_chunk_context_body: bool = False
    # BM25 토크나이저. current(기본)는 기존 동작 그대로이며, bigram_all/josa_strip/kiwi는 한국어 토큰화 비교용 후보다.
    # kiwi는 선택 의존성(kiwipiepy)이 필요하고 없으면 current로 되돌아간다.
    bm25_tokenizer: Literal["current", "bigram_all", "josa_strip", "kiwi"] = "current"
    # 문맥 생성 호출이 429를 받았을 때 백오프(15·30·60초) 재시도 최대 횟수
    chunk_context_max_retries: int = Field(3, ge=0)

    # BM25 하이브리드 검색
    bm25_enabled: bool = True
    bm25_cache_ttl_seconds: int = 600

    # 시맨틱 캐시 (app/core/cache/semantic_cache.py)
    # 의미가 같은 질문이 이미 답변된 경우 그라운딩·메인 LLM을 건너뛰고 저장된 답변을 재생합니다.
    semantic_cache_enabled: bool = False
    # 쿼리 임베딩 코사인 유사도가 이 값 이상이면 hit
    semantic_cache_threshold: float = 0.95
    # 엔트리 유효 시간(초)
    semantic_cache_ttl_seconds: int = 3600
    # 워크스페이스당 최대 엔트리 수 (초과 시 가장 오래 쓰이지 않은 것부터 제거)
    semantic_cache_max_entries: int = 500
    # LLM 재검증(기본 off): 켜지면 candidate_threshold <= 유사도 < semantic_cache_threshold 구간의
    # 최선 후보 1건만 REWRITE_MODEL로 "같은 질문인가"를 확인하고, YES일 때만 hit로 처리합니다.
    # 유사도 >= semantic_cache_threshold는 기존처럼 검증 없이 즉시 hit입니다.
    # 꺼져 있으면 동작이 기존과 완전히 같습니다.
    semantic_cache_verify_enabled: bool = False
    # 재검증 후보 하한 유사도. verify 활성 시에만 사용하며, semantic_cache_threshold보다 크면
    # 후보 구간이 없는 것으로 간주해 재검증을 건너뜁니다(기동 오류 대신 경고 로그).
    semantic_cache_candidate_threshold: float = Field(default=0.86, ge=0, le=1)
    # 재검증 LLM 호출 타임아웃(초). 초과/오류/파싱 실패는 모두 miss로 처리합니다(fail-closed).
    semantic_cache_verify_timeout_seconds: float = Field(default=3.0, gt=0)
    # 재검증 LLM 호출 일일 상한(비용 가드). 0이면 무제한(기존 동작).
    # 프로세스 로컬 카운터라 멀티 워커에서는 워커별로 적용됩니다(실효 상한 = N × 워커 수).
    # 날짜(로컬)가 바뀌면 초기화되며, 소진되면 후보 구간 조회는 LLM 호출 없이 miss로 처리합니다(fail-closed).
    # 유사도 >= semantic_cache_threshold인 즉시 hit는 영향받지 않습니다.
    semantic_cache_verify_daily_limit: int = Field(default=0, ge=0)
    # 재검증 프롬프트 버전(app/core/cache/verifier.py).
    # 기본값 근거: docs/semantic-cache-eval.md 3회차 — 홀드아웃 검증기 정확도 70% → 90%(false YES 0 유지).
    # v1은 "애매하면 NO" 규칙의 과보수 프롬프트로, 비교·회귀 확인용으로 유지합니다.
    semantic_cache_verify_prompt_version: Literal["v1", "v2"] = "v2"

    # Spring backend 연동
    spring_backend_base_url: str = "http://localhost:8080"
    spring_user_lookup_path: str = "/internal/users/lookup"

    # Observability metrics (app/core/metrics.py)
    # 요청/인덱싱 1건당 JSONL 1줄을 {metrics_dir}/{event}.jsonl에 append합니다.
    # 파일 쓰기 실패는 요청 흐름에 영향을 주지 않도록 경고 로그만 남기고 무시합니다.
    metrics_enabled: bool = True
    metrics_dir: str = "./data/metrics"

    # 인덱싱 파싱 판정: read_text(errors="replace") 치환 문자(�) 비율이 이 값을
    # 초과하면 메트릭상 result=PARSE_WARN으로 구분합니다(analysis_status는 불변).
    ingestion_parse_warn_ratio: float = 0.05

    # LoRA 학습데이터 export 출력 루트 ({dir}/{workspace_id}/{dataset_version}.jsonl)
    training_data_dir: str = "./data/training"


def effective_chunk_context_mode(settings) -> str:
    """청크 문맥 모드를 "off" / "llm" / "rule" 중 하나로 정합니다.

    chunk_context_mode가 명시되면 그 값이 우선하고, 없으면 chunk_context_enabled=True를 "llm"으로,
    아니면 "off"로 해석합니다(하위 호환). 속성이 없는 가짜 설정 객체에도 안전합니다.
    """
    mode = getattr(settings, "chunk_context_mode", None)
    if mode in ("off", "llm", "rule"):
        return mode
    return "llm" if getattr(settings, "chunk_context_enabled", False) else "off"


@lru_cache
def get_settings() -> Settings:
    """Settings 싱글톤 인스턴스를 반환합니다."""
    return Settings()