"""
RAG 평가 질문 증강(바꿔 쓰기) 후보의 자동 필터와 유형 배정(순수 함수).

- scripts/eval/rag_augment.py 가 쓰는 규칙만 모았습니다. 파일·네트워크·LLM 접근이 없고 표준 라이브러리만 import합니다.
- styles_for: 씨앗 순번마다 바꿔 쓰기 유형 2개를 돌려가며 배정합니다.
- check_candidate: 후보 한 건의 탈락 사유 목록을 REASONS 순서로 반환합니다(빈 목록이면 통과).
- target_terms / missing_target_terms: 정답 섹션 제목의 대상 이름이 후보에 남았는지 검수 표시용으로 봅니다.
"""

import re
import unicodedata
from collections.abc import Iterable

STYLES = ("colloquial", "keyword", "synonym")
REASONS = ("multiline", "length", "duplicate", "near_identical", "digits", "identifiers", "answer_leak")

MIN_CHARS = 8
MAX_CHARS = 200
# bigram 자카드가 이 값을 넘으면 원래 질문과 거의 같은 문장으로 봅니다.
NEAR_IDENTICAL_THRESHOLD = 0.9

_DIGITS_RE = re.compile(r"\d+")
_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9_./-]{2,}")
_LETTER_RE = re.compile(r"[A-Za-z]")
_TERM_SPLIT_RE = re.compile(r"[^0-9A-Za-z가-힣]+")
_NUMERIC_ONLY_RE = re.compile(r"\d+")


def styles_for(seed_index: int) -> tuple[str, str]:
    """씨앗 순번(0부터)에 배정된 바꿔 쓰기 유형 2개를 반환합니다.

    순번 % 3이 0이면 (colloquial, keyword), 1이면 (keyword, synonym), 2이면 (synonym, colloquial)입니다.
    """
    k = seed_index % len(STYLES)
    return STYLES[k], STYLES[(k + 1) % len(STYLES)]


def normalize(text: str) -> str:
    """공백과 문장부호(유니코드 범주 P*, Z*)를 모두 지우고 소문자로 바꿉니다. 중복 비교용입니다."""
    kept = (ch for ch in text if not ch.isspace() and unicodedata.category(ch)[0] not in "PZ")
    return "".join(kept).lower()


def _bigrams(text: str) -> set[str]:
    compact = "".join(text.split())
    return {compact[i : i + 2] for i in range(len(compact) - 1)}


def bigram_jaccard(a: str, b: str) -> float:
    """공백을 뺀 글자 bigram 집합의 자카드 유사도입니다.

    둘 다 bigram이 없으면 공백을 뺀 두 문자열이 같을 때 1.0, 아니면 0.0입니다.
    """
    grams_a, grams_b = _bigrams(a), _bigrams(b)
    if not grams_a and not grams_b:
        return 1.0 if "".join(a.split()) == "".join(b.split()) else 0.0
    return len(grams_a & grams_b) / len(grams_a | grams_b)


def digit_set(text: str) -> frozenset[str]:
    """텍스트에서 연속된 숫자 덩어리(\\d+)의 집합을 반환합니다."""
    return frozenset(_DIGITS_RE.findall(text))


def identifier_set(text: str) -> frozenset[str]:
    """영문 식별자 토큰의 소문자 집합을 반환합니다.

    [A-Za-z0-9_./-]{2,} 토큰에서 앞뒤의 '.', '/', '-'를 떼고 소문자로 바꿉니다.
    뗀 뒤 2자 미만이거나 영문자가 하나도 없는 토큰(150, 3.5, 2026-12-11)은 버립니다(숫자는 digit_set이 봅니다).
    """
    found = set()
    for token in _IDENTIFIER_RE.findall(text):
        token = token.strip("./-").lower()
        if len(token) >= 2 and _LETTER_RE.search(token):
            found.add(token)
    return frozenset(found)


def _squash_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def check_candidate(
    seed_question: str,
    candidate: str,
    expected_substrings: list[str],
    others: Iterable[str],
) -> list[str]:
    """후보 질문의 탈락 사유 목록을 REASONS 순서로 반환합니다(빈 목록이면 통과).

    - multiline: 줄바꿈 포함
    - length: strip한 길이가 8자 미만 또는 200자 초과
    - duplicate: normalize 결과가 씨앗 질문 또는 others 중 하나와 같음
    - near_identical: 씨앗 질문과 bigram 자카드가 0.9 초과
    - digits / identifiers: 숫자 집합 / 영문 식별자 집합이 씨앗과 다름
    - answer_leak: 공백 정규화한 후보가 공백 정규화한 정답 문구를 포함
    """
    reasons = set()
    if "\n" in candidate or "\r" in candidate:
        reasons.add("multiline")
    if not MIN_CHARS <= len(candidate.strip()) <= MAX_CHARS:
        reasons.add("length")
    key = normalize(candidate)
    if key == normalize(seed_question) or any(key == normalize(other) for other in others):
        reasons.add("duplicate")
    if bigram_jaccard(seed_question, candidate) > NEAR_IDENTICAL_THRESHOLD:
        reasons.add("near_identical")
    if digit_set(candidate) != digit_set(seed_question):
        reasons.add("digits")
    if identifier_set(candidate) != identifier_set(seed_question):
        reasons.add("identifiers")
    squashed = _squash_ws(candidate)
    if any(sub_norm and sub_norm in squashed for sub_norm in map(_squash_ws, expected_substrings)):
        reasons.add("answer_leak")
    return [r for r in REASONS if r in reasons]


def target_terms(seed_question: str, heading: str) -> list[str]:
    """정답 섹션 제목(heading)에서 씨앗 질문에 실제로 들어 있는 대상 낱말을 뽑습니다.

    heading을 한글·영문·숫자가 아닌 문자로 쪼갠 낱말 중 2자 이상이고 숫자만이 아니며
    seed_question에 부분 문자열로 있는 것만 순서를 유지해 중복 없이 반환합니다.
    """
    terms: list[str] = []
    for word in _TERM_SPLIT_RE.split(heading):
        if len(word) >= 2 and not _NUMERIC_ONLY_RE.fullmatch(word) and word in seed_question and word not in terms:
            terms.append(word)
    return terms


def missing_target_terms(candidate: str, terms: list[str]) -> list[str]:
    """후보에 부분 문자열로 들어 있지 않은 대상 낱말을 반환합니다.

    탈락 판정에는 쓰지 않고, 검수 표의 flags(target-term-missing)에 표시하는 용도로만 씁니다.
    """
    return [term for term in terms if term not in candidate]
