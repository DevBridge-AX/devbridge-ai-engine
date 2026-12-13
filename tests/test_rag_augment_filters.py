"""
질문 증강 자동 필터(scripts/eval/rag_augment_filters.py)의 오프라인 단위 테스트.
"""

from collections import Counter
from pathlib import Path

import pytest

from scripts.eval import rag_augment_filters as flt
from scripts.eval.rag_augment_filters import (
    REASONS,
    STYLES,
    bigram_jaccard,
    check_candidate,
    digit_set,
    identifier_set,
    missing_target_terms,
    normalize,
    styles_for,
    target_terms,
)

_SEED = "결제 서비스의 p99 지연이 150ms를 넘으면 어떻게 하나요?"
_ANSWER = ["알람을 보내고 on-call 담당자에게 전달한다"]
_CHARS = "가나다라마바사아자차카타파하거너더러머버"


def _check(candidate, seed=_SEED, answers=None, others=()):
    return check_candidate(seed, candidate, _ANSWER if answers is None else answers, others)


# ---------------------------------------------------------------------------
# styles_for
# ---------------------------------------------------------------------------


def test_styles_for_cycle():
    assert styles_for(0) == ("colloquial", "keyword")
    assert styles_for(1) == ("keyword", "synonym")
    assert styles_for(2) == ("synonym", "colloquial")
    assert styles_for(3) == styles_for(0)
    assert styles_for(71) == styles_for(2)


def test_styles_for_72_seeds_balanced():
    counts = Counter(style for i in range(72) for style in styles_for(i))
    assert counts == {style: 48 for style in STYLES}
    assert all(styles_for(i)[0] != styles_for(i)[1] for i in range(72))


# ---------------------------------------------------------------------------
# normalize / bigram_jaccard / digit_set / identifier_set
# ---------------------------------------------------------------------------


def test_normalize_drops_space_punct_and_case():
    assert normalize("  Hello,  World! ?") == "helloworld"
    assert normalize("결제 서비스는…  언제?") == "결제서비스는언제"
    assert normalize("A_b-C.d") == "abcd"


def test_bigram_jaccard_basics():
    assert bigram_jaccard("가나다", "가나다") == 1.0
    assert bigram_jaccard("가 나 다", "가나다") == 1.0
    assert bigram_jaccard("가나", "다라") == 0.0
    assert bigram_jaccard("가", "가") == 1.0
    assert bigram_jaccard("가", "나") == 0.0
    assert bigram_jaccard("", "") == 1.0
    assert bigram_jaccard("", "가나") == 0.0


def test_digit_set():
    assert digit_set("2회 재시도, 150초, 3.5배") == frozenset({"2", "150", "3", "5"})
    assert digit_set("숫자 없음") == frozenset()


def test_identifier_set_examples():
    assert identifier_set("p99가 높다") == {"p99"}
    assert identifier_set("호출은 API.") == {"api"}
    assert identifier_set("/me/points 조회") == {"me/points"}
    assert identifier_set("코드 NR_410 확인") == {"nr_410"}


def test_identifier_set_drops_numeric_only_tokens():
    assert identifier_set("150 3.5 2026-12-11 99") == frozenset()
    assert identifier_set("2026-12-11 에 p99") == {"p99"}
    assert identifier_set("a 한 글자 -x- ") == frozenset()


# ---------------------------------------------------------------------------
# check_candidate: 사유별 경계
# ---------------------------------------------------------------------------


def test_clean_candidate_passes():
    assert _check("p99 지연이 150ms 넘을 때 결제 서비스는 뭘 하는지 알려주세요") == []


def test_multiline():
    assert "multiline" in _check("결제 서비스의 p99 지연이\n150ms 넘으면 뭘 하나요")
    assert "multiline" in _check("결제 서비스의 p99 지연이\r150ms 넘으면 뭘 하나요")


def test_length_boundaries():
    seed = "가나다라마바사"
    assert "length" in check_candidate(seed, "나" * 7, [], [])
    assert "length" not in check_candidate(seed, "나" * 8, [], [])
    assert "length" not in check_candidate(seed, "나" * 200, [], [])
    assert "length" in check_candidate(seed, "나" * 201, [], [])
    # 앞뒤 공백은 길이에 세지 않는다.
    assert "length" in check_candidate(seed, "  " + "나" * 7 + "  ", [], [])


def test_duplicate_of_seed_and_others():
    assert "duplicate" in _check("결제  서비스의 P99 지연이 150ms를 넘으면, 어떻게 하나요")
    other = "전혀 다른 질문입니다 정말로요"
    assert "duplicate" not in _check("또 다른 문장 p99 150ms 결제 서비스")
    assert "duplicate" in check_candidate(_SEED, "전혀  다른 질문입니다, 정말로요!", [], [other])


def test_bigram_jaccard_threshold_boundary():
    base11 = _CHARS[:11]  # bigram 10개
    above = base11 + _CHARS[11]  # 11개 중 10개 공유
    assert bigram_jaccard(base11, above) == pytest.approx(10 / 11)
    assert 10 / 11 > 0.9
    assert "near_identical" in check_candidate(base11, above, [], [])

    base9 = _CHARS[:9]  # bigram 8개
    below = base9 + _CHARS[9]  # 9개 중 8개 공유
    assert bigram_jaccard(base9, below) == pytest.approx(8 / 9)
    assert 8 / 9 < 0.9
    assert "near_identical" not in check_candidate(base9, below, [], [])

    base10 = _CHARS[:10]  # 정확히 0.9는 통과
    exact = base10 + _CHARS[10]
    assert bigram_jaccard(base10, exact) == pytest.approx(0.9)
    assert "near_identical" not in check_candidate(base10, exact, [], [])


def test_digits_changes_rejected():
    seed = "재시도는 2회까지 하나요 아니면 더 하나요"
    assert "digits" in check_candidate(seed, "재시도는 두 번까지 하나요 아니면 더 하나요", [], [])
    assert "digits" in check_candidate(seed, "재시도는 2회에서 3회까지 하나요 아니면 더 하나요", [], [])
    assert "digits" not in check_candidate(seed, "재시도를 2회 하는 게 맞나요 혹시 더 하나요", [], [])


def test_identifiers_boundaries():
    seed = "p99 지연은 /me/points 호출과 NR_410 오류에서 몇 ms인가요 API."
    ok = "NR_410 오류와 /me/points 호출에서 p99 지연이 몇 ms인지 api 기준으로 알려줘"
    assert "identifiers" not in check_candidate(seed, ok, [], [])
    # 대소문자만 다르면 통과
    assert "identifiers" not in check_candidate(seed, ok.replace("NR_410", "nr_410"), [], [])
    # 조사가 붙은 p99가, 문장 끝 API.
    assert "identifiers" not in check_candidate(seed, ok.replace("p99 지연", "p99가 느린데 지연"), [], [])
    # 변경·누락·추가는 탈락
    assert "identifiers" in check_candidate(seed, ok.replace("NR_410", "NR_411"), [], [])
    assert "identifiers" in check_candidate(seed, ok.replace("/me/points", "/me/point"), [], [])
    assert "identifiers" in check_candidate(seed, ok.replace("p99", "p95"), [], [])
    assert "identifiers" in check_candidate(seed, ok + " sdk", [], [])
    assert "identifiers" in check_candidate(seed, ok.replace(" api 기준으로", ""), [], [])


def test_answer_leak_ignores_whitespace_differences():
    candidate = "혹시 알람을   보내고 on-call\n담당자에게 전달한다 는 게 맞나요 p99 150ms 결제 서비스"
    assert "answer_leak" in _check(candidate.replace("\n", " "))
    assert "answer_leak" in _check("알람을 보내고  on-call 담당자에게 전달한다 p99 150ms 결제 서비스 같이 알려줘요")
    assert "answer_leak" not in _check("p99 150ms 결제 서비스는 어떻게 대응하나요 알려줘요")
    # 정답 문구가 비어 있으면 누출로 보지 않는다.
    assert "answer_leak" not in check_candidate(_SEED, "p99 150ms 결제 서비스는 어떻게 하나요 알려줘", [""], [])


def test_reasons_follow_declared_order():
    seed = "가나다라마바사 2회 foo"
    candidate = "알람\n2회 b"  # multiline, length, digits 아님, identifiers 변경
    reasons = check_candidate(seed, candidate, [], [])
    assert reasons == [r for r in REASONS if r in reasons]
    assert reasons[:2] == ["multiline", "length"]
    assert "identifiers" in reasons

    everything = check_candidate("abcdefgh 1", "abcdefgh 1", ["abcdefgh 1"], ["abcdefgh 1"])
    assert everything == ["duplicate", "near_identical", "answer_leak"]
    assert flt.REASONS == (
        "multiline",
        "length",
        "duplicate",
        "near_identical",
        "digits",
        "identifiers",
        "answer_leak",
    )


# ---------------------------------------------------------------------------
# target_terms / missing_target_terms
# ---------------------------------------------------------------------------


def test_target_terms_strips_numbers_and_symbols():
    heading = "3. 용인 센터 > 3.2 동기화 정책"
    question = "용인 센터는 동기화를 몇 초마다 돌리나요?"
    assert target_terms(question, heading) == ["용인", "센터", "동기화"]


def test_target_terms_dedup_order_and_numeric_only():
    heading = "10 결제 서비스 > 결제 서비스 한도 (v2) 2026"
    question = "결제 서비스 한도를 알려주세요 v2"
    assert target_terms(question, heading) == ["결제", "서비스", "한도", "v2"]


def test_missing_target_terms_accepts_particles():
    terms = ["용인", "센터", "동기화"]
    assert missing_target_terms("용인센터에서는 동기화가 몇 초마다 도나요", terms) == []
    assert missing_target_terms("부산 센터는 동기화를 하나요", terms) == ["용인"]
    assert missing_target_terms("아무 말", terms) == terms


# ---------------------------------------------------------------------------
# 표준 라이브러리만 import
# ---------------------------------------------------------------------------


def test_filters_module_imports_only_stdlib():
    source = (Path(flt.__file__)).read_text(encoding="utf-8")
    assert "import app" not in source
    assert "from app" not in source
    assert "from scripts" not in source
    assert "import scripts" not in source
