"""
질의 변환 (multi_query / HyDE).

검색 직전에 질의를 경량 LLM으로 바꿉니다. 기본 off(query_transform_mode="off").
- multi_query: 원래 질의의 표현만 바꾼 질의를 query_transform_variants개 만들어 원래 질의 뒤에 붙입니다.
  retriever.retrieve_multi가 질의별 검색 결과를 RRF로 합칩니다.
- hyde: 질문에 답하는 문서 단락(가상 문서)을 만듭니다. 호출부가 이 단락의 임베딩으로 벡터 검색을 하고
  BM25는 원래 질문을 씁니다.

원칙:
- fail-open: 타임아웃·HTTP 오류·응답 파싱 실패는 모두 원래 질의만 쓰도록 대체하고,
  사유를 QueryTransformResult.stage("fallback:<reason>")에 남깁니다.
- 토큰 사용량은 QueryTransformResult.usage로만 돌려주며 Spring 응답(token_usage)에는 포함하지 않습니다.
  호출 1건은 llm_calls(purpose="query_transform")에도 기록됩니다.
- 검색 대상·접근 제어는 바꾸지 않습니다. 변환된 질의도 retriever의 접근 제어 필터를 그대로 거칩니다.
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass

import httpx

from app.config import get_settings
from app.core.llm.provider import LLMUsage, call_with_model

logger = logging.getLogger(__name__)

# 생성 질의 한 줄, 가상 문서 단락의 최대 길이(초과분은 잘라냄)
_MAX_VARIANT_CHARS = 300
_MAX_HYDE_CHARS = 600

MULTI_QUERY_SYSTEM_PROMPT = (
    "너는 사내 문서 검색용 질의를 다시 쓰는 역할이다. "
    "주어진 질문과 같은 것을 찾는 대체 검색 질의를 {n}개 한국어로 만들어라. "
    "원래 질문에 있는 숫자, 식별자, 코드명, 고유명사는 하나도 빠뜨리거나 바꾸지 말고 그대로 포함하고, "
    "표현과 어순만 달리 하라. 새로운 사실이나 조건을 덧붙이지 마라. "
    "한 줄에 질의 하나만 쓰고, 번호·기호·따옴표·설명은 쓰지 마라."
)

HYDE_SYSTEM_PROMPT = (
    "너는 사내 문서 작성자다. 주어진 질문에 답하는 사내 문서의 한 단락을 한국어로 써라. "
    "3문장 이하로 쓰고, 질문에 있는 숫자, 식별자, 코드명, 고유명사는 그대로 사용하라. "
    "단락 본문만 출력하고 제목, 머리말, 설명, 따옴표는 쓰지 마라."
)

_LEADING_MARK = re.compile(r"^\s*(?:[-*•·▪‣>]+|\(?\d{1,2}[.)]|\d{1,2}\s*[:：]|[①-⑩])\s*")
_QUOTES = "\"'`“”‘’「」『』"


@dataclass
class QueryTransformResult:
    queries: list[str]  # 검색에 쓸 질의. 항상 원래 질의가 첫 번째. multi_query가 적용되면 뒤에 생성 질의가 붙는다
    hyde_text: str | None  # hyde가 적용된 경우의 가상 문서 단락, 그 외 None
    stage: str  # "disabled" | "applied" | "fallback:<reason>" (예: fallback:timeout, fallback:http_429, fallback:parse)
    latency_ms: float
    usage: LLMUsage | None


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def parse_variants(text: str, original: str, max_variants: int) -> list[str]:
    """LLM 응답에서 생성 질의 목록을 추출합니다.

    줄 단위로 나눠 앞의 글머리·번호와 양끝 따옴표를 벗기고, 빈 줄·원래 질의와 같은 줄(공백·대소문자 무시)·
    중복을 버립니다. 한 줄은 최대 300자로 자르고 결과는 max_variants개까지만 반환합니다.
    """
    seen = {_normalize(original)}
    variants: list[str] = []
    for raw in (text or "").splitlines():
        line = _LEADING_MARK.sub("", raw).strip().strip(_QUOTES).strip()
        if not line:
            continue
        line = line[:_MAX_VARIANT_CHARS].strip()
        key = _normalize(line)
        if not key or key in seen:
            continue
        seen.add(key)
        variants.append(line)
        if len(variants) >= max_variants:
            break
    return variants


def parse_hyde_text(text: str) -> str | None:
    """LLM 응답에서 가상 문서 단락을 추출합니다. 양끝 공백·따옴표를 벗기고 600자로 자르며, 비면 None."""
    cleaned = (text or "").strip().strip(_QUOTES).strip()[:_MAX_HYDE_CHARS].strip()
    return cleaned or None


async def transform(query: str) -> QueryTransformResult:
    """settings.query_transform_mode에 따라 질의를 변환합니다. 실패하면 원래 질의만 담아 돌려줍니다."""
    settings = get_settings()
    mode = settings.query_transform_mode
    if mode == "off":
        return QueryTransformResult([query], None, "disabled", 0.0, None)

    start = time.perf_counter()

    def _fallback(reason: str, usage: LLMUsage | None = None) -> QueryTransformResult:
        return QueryTransformResult(
            [query], None, f"fallback:{reason}", (time.perf_counter() - start) * 1000, usage
        )

    if mode == "multi_query":
        system = MULTI_QUERY_SYSTEM_PROMPT.format(n=settings.query_transform_variants)
    else:
        system = HYDE_SYSTEM_PROMPT

    try:
        text, usage = await asyncio.wait_for(
            call_with_model(
                settings.query_transform_model,
                [{"role": "user", "content": query}],
                system,
                max_tokens=settings.query_transform_max_tokens,
                purpose="query_transform",
                timeout=settings.query_transform_timeout_seconds,
            ),
            timeout=settings.query_transform_timeout_seconds,
        )
    except asyncio.TimeoutError:
        logger.warning("query_transform: 타임아웃, 원래 질의 사용")
        return _fallback("timeout")
    except httpx.HTTPStatusError as exc:
        reason = f"http_{exc.response.status_code}"
        logger.warning("query_transform: 호출 실패(%s), 원래 질의 사용", reason)
        return _fallback(reason)
    except Exception as exc:  # CancelledError는 BaseException이라 그대로 전파된다
        logger.warning("query_transform: 호출 실패(%s), 원래 질의 사용", type(exc).__name__)
        return _fallback(type(exc).__name__)

    latency_ms = (time.perf_counter() - start) * 1000
    if mode == "multi_query":
        variants = parse_variants(text, query, settings.query_transform_variants)
        if not variants:
            logger.warning("query_transform: 응답 파싱 실패, 원래 질의 사용")
            return _fallback("parse", usage)
        return QueryTransformResult([query, *variants], None, "applied", latency_ms, usage)

    hyde_text = parse_hyde_text(text)
    if hyde_text is None:
        logger.warning("query_transform: 응답 파싱 실패, 원래 질의 사용")
        return _fallback("parse", usage)
    return QueryTransformResult([query], hyde_text, "applied", latency_ms, usage)
