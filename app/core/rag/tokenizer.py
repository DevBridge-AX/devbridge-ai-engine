"""
BM25용 텍스트 토크나이저.

Korean + English 혼합 텍스트를 BM25 입력 토큰 리스트로 변환합니다.
설정 BM25_TOKENIZER(settings.bm25_tokenizer)로 아래 네 가지 중 하나를 고릅니다(get_tokenizer).

- current (기본): 한글/영숫자 연속을 토큰으로, 4자 이상 한글은 문자 bigram을 추가합니다. 외부 의존성 없음.
- bigram_all: current와 같되 2자 이상 한글 토큰에 bigram을 추가합니다(자기 자신과 같은 bigram은 제외).
- josa_strip: current 결과에 더해, 고정 조사/어미 목록으로 끝나는 한글 토큰의 어간(2자 이상)을 추가합니다.
- kiwi: Kiwi 형태소 분석기로 명사류 형태소를 추출하고 영숫자는 정규식으로 따로 뽑습니다.
  선택 의존성(kiwipiepy)이며, 설치되어 있지 않으면 경고를 한 번 남기고 current로 되돌아갑니다.
"""

import hashlib
import logging
import re
import threading
from collections import OrderedDict
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Tokenizer(Protocol):
    def __call__(self, text: str) -> list[str]: ...


_TOKEN_PATTERN = re.compile(r"[가-힣]+|[a-zA-Z0-9_]+")
_ASCII_PATTERN = re.compile(r"[a-zA-Z0-9_]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """텍스트를 BM25용 토큰 리스트로 변환합니다.

    - 한글 연속 → 토큰 (예: "인증흐름" → ["인증흐름"])
    - 4자 이상 한글 → bigram 추가 (복합어 recall 향상)
    - 영문 → 소문자 변환
    - 구두점/특수문자 → 자연 탈락
    """
    raw_tokens = _TOKEN_PATTERN.findall(text)
    result: list[str] = []
    for token in raw_tokens:
        lower = token.lower()
        result.append(lower)
        if len(token) >= 4 and _is_korean(token):
            for i in range(len(token) - 1):
                result.append(token[i : i + 2])
    return result


def _is_korean(s: str) -> bool:
    return all("가" <= c <= "힣" for c in s)


def _bigrams(token: str) -> list[str]:
    return [token[i : i + 2] for i in range(len(token) - 1)]


def tokenize_bigram_all(text: str) -> list[str]:
    """current와 같되 2자 이상 한글 토큰에도 문자 bigram을 추가합니다(토큰 자신과 같은 bigram은 건너뜀)."""
    result: list[str] = []
    for token in _TOKEN_PATTERN.findall(text):
        result.append(token.lower())
        if len(token) >= 2 and _is_korean(token):
            for gram in _bigrams(token):
                if gram != token:
                    result.append(gram)
    return result


# 조사/어미 접미사(고정 목록). 긴 것부터 비교해 첫 일치에서 멈춘다.
_JOSA_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        (
            "에서는", "으로는", "에게서", "으로써", "으로서", "이라는",
            "에서", "에게", "으로", "부터", "까지", "처럼", "보다", "에는", "에도",
            "이나", "이며", "이고", "하고", "와는", "과는",
            "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만",
        ),
        key=len,
        reverse=True,
    )
)


def tokenize_josa_strip(text: str) -> list[str]:
    """current 결과에 더해, 조사로 끝나는 한글 토큰의 어간(2자 이상)을 추가합니다.

    어간이 4자 이상이면 어간의 bigram도 current와 같은 규칙으로 추가합니다.
    """
    result = tokenize_for_bm25(text)
    for token in _TOKEN_PATTERN.findall(text):
        if not _is_korean(token):
            continue
        for suffix in _JOSA_SUFFIXES:
            if token.endswith(suffix):
                stem = token[: -len(suffix)]
                if len(stem) >= 2:
                    result.append(stem)
                    if len(stem) >= 4:
                        result.extend(_bigrams(stem))
                break
    return result


# kiwi가 만들어 내는 형태소 중 색인에 쓰는 품사(명사·수사·어근·접두사·한자).
_KIWI_TAGS = frozenset({"NNG", "NNP", "NR", "XR", "XPN", "SH"})

_kiwi: Any = None
_kiwi_lock = threading.Lock()
_kiwi_unavailable = False


def _kiwi_tokenize_morphs(text: str) -> list[str] | None:
    """Kiwi로 명사류 형태소를 뽑습니다. kiwipiepy가 없으면 None(경고는 프로세스당 한 번)."""
    global _kiwi, _kiwi_unavailable
    with _kiwi_lock:
        if _kiwi_unavailable:
            return None
        if _kiwi is None:
            try:
                from kiwipiepy import Kiwi
            except ImportError:
                _kiwi_unavailable = True
                logger.warning("kiwipiepy를 불러올 수 없어 BM25 토크나이저를 current로 대체합니다.")
                return None
            _kiwi = Kiwi()
        tokens = _kiwi.tokenize(text)
    return [t.form for t in tokens if t.tag in _KIWI_TAGS and _is_korean(t.form)]


def tokenize_kiwi(text: str) -> list[str]:
    """영숫자는 정규식(소문자), 한글은 Kiwi 명사류 형태소로 토큰화합니다. Kiwi가 없으면 current로 대체합니다."""
    morphs = _kiwi_tokenize_morphs(text)
    if morphs is None:
        return tokenize_for_bm25(text)
    result = [m.lower() for m in _ASCII_PATTERN.findall(text)]
    result.extend(morphs)
    return result


TOKENIZERS: dict[str, Tokenizer] = {
    "current": tokenize_for_bm25,
    "bigram_all": tokenize_bigram_all,
    "josa_strip": tokenize_josa_strip,
    "kiwi": tokenize_kiwi,
}


def get_tokenizer(name: str | None = None) -> Tokenizer:
    """이름으로 토크나이저를 고릅니다. None이면 설정(bm25_tokenizer, 없으면 current)을 씁니다."""
    if name is None:
        from app.config import get_settings

        name = getattr(get_settings(), "bm25_tokenizer", "current")
    try:
        return TOKENIZERS[name]
    except KeyError:
        raise ValueError(f"알 수 없는 BM25 토크나이저: {name!r} (허용: {', '.join(TOKENIZERS)})") from None


# ---------------------------------------------------------------------------
# 색인용 토큰 재사용
# ---------------------------------------------------------------------------
# BM25 색인은 캐시가 만료될 때마다 워크스페이스의 모든 청크를 다시 토큰화한다. 형태소 분석처럼 느린
# 토크나이저는 이 비용이 크므로, 같은 텍스트의 토큰을 프로세스 안에서 재사용한다.
# 빠른 토크나이저는 다시 토큰화하는 편이 싸서 대상에서 뺀다(기본 설정의 동작·메모리는 그대로).
TOKEN_CACHE_TOKENIZERS = frozenset({"kiwi"})
TOKEN_CACHE_MAX_ENTRIES = 50_000

_token_cache: OrderedDict[tuple[str, bytes], tuple[str, ...]] = OrderedDict()
_token_cache_lock = threading.Lock()
_token_cache_stats = {"hits": 0, "misses": 0}


def tokenize_for_index(name: str, text: str) -> list[str]:
    """색인 구축용 토큰화. TOKEN_CACHE_TOKENIZERS에 든 토크나이저는 텍스트 해시로 결과를 재사용합니다.

    키는 (토크나이저 이름, 텍스트 SHA-1)이라 청크 내용이나 문맥이 바뀌면 새로 토큰화합니다.
    항목 수가 TOKEN_CACHE_MAX_ENTRIES를 넘으면 가장 오래 쓰지 않은 것부터 버립니다.
    """
    tokenize = get_tokenizer(name)
    if name not in TOKEN_CACHE_TOKENIZERS:
        return tokenize(text)
    if name == "kiwi" and _kiwi_unavailable:
        # 형태소 분석기가 없어 현행 방식으로 대신한 결과는 저장하지 않는다.
        return tokenize(text)
    key = (name, hashlib.sha1(text.encode("utf-8")).digest())
    with _token_cache_lock:
        cached = _token_cache.get(key)
        if cached is not None:
            _token_cache.move_to_end(key)
            _token_cache_stats["hits"] += 1
            return list(cached)
    tokens = tokenize(text)
    if name == "kiwi" and _kiwi_unavailable:
        return tokens
    with _token_cache_lock:
        _token_cache_stats["misses"] += 1
        _token_cache[key] = tuple(tokens)
        _token_cache.move_to_end(key)
        while len(_token_cache) > TOKEN_CACHE_MAX_ENTRIES:
            _token_cache.popitem(last=False)
    return tokens


def token_cache_info() -> dict[str, int]:
    """토큰 재사용 현황(항목 수, 적중, 미적중)."""
    with _token_cache_lock:
        return {"entries": len(_token_cache), **_token_cache_stats}


def clear_token_cache() -> None:
    with _token_cache_lock:
        _token_cache.clear()
        _token_cache_stats["hits"] = 0
        _token_cache_stats["misses"] = 0
