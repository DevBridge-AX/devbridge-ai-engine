"""scripts/eval/rag_answer_metrics.py 단위 테스트 (합성 레코드, I/O 없음)."""

import pytest

from scripts.eval import rag_answer_metrics as am


def _rec(cid="c1", answer="", facts=("월 99.99%",), groundable=True, citations=None, category="single_doc", split="tune", **extra):
    rec = {
        "id": cid,
        "category": category,
        "split": split,
        "question": "질문",
        "expected_doc_keys": ["d1"],
        "expected_substrings": ["정답 문구"],
        "answer": answer,
        "answer_facts": list(facts) if facts is not None else None,
        "is_groundable": groundable,
        "citations": citations if citations is not None else [],
        "latency_ms": 1000.0,
        "ttft_ms": 200.0,
        "token_usage": {
            "main": {"model": "m", "prompt_tokens": 100, "completion_tokens": 10},
            "rewrite": None,
            "grounding": {"model": "g", "prompt_tokens": 50, "completion_tokens": 5},
            "context_truncated": False,
        },
    }
    rec.update(extra)
    return rec


def _cite(doc_key="d1", hit=True):
    return {"doc_key": doc_key, "chunk_id": 1, "chunk_index": 0, "similarity": 0.5, "substring_hit": hit}


def _scored(record, unsupported=None):
    return {**record, "scores": am.score_record(record, unsupported if unsupported is not None else record.get("unsupported_numbers"))}


# ---------------------------------------------------------------- 정규화


def test_normalize_thousands_whitespace_markdown_and_percent():
    assert am.normalize_for_match("1,800,000 원") == "1800000원"
    assert am.normalize_for_match("**99.99 %**") == "99.99%"
    assert am.normalize_for_match("`p95` 250 밀리초") == "p95250밀리초"
    assert am.normalize_for_match("ＡＢＣ\n\t D") == "abcd"
    # 쉼표 뒤가 세 자리가 아니거나 공백이 있으면 천 단위 구분이 아니다
    assert am.normalize_for_match("10, 200") == "10,200"
    assert am.normalize_for_match("1,23") == "1,23"
    assert am.normalize_for_match("1,2345") == "1,2345"
    # 값을 가르는 구두점과 단위는 남는다
    assert am.normalize_for_match("99.99%") != am.normalize_for_match("99%")


def test_fact_hits_and_recall():
    answer = "가용성 목표는 **월 99.99%** 이고 p95는 250 밀리초입니다. 예산 1,800,000원."
    assert am.fact_hits(answer, ["월 99.99%", "250밀리초", "1800000원", "300밀리초"]) == [True, True, True, False]
    # 99.9%는 99.99%의 부분 문자열이 아니다(앞 글자 기준), 반대로 99%는 부분 문자열이므로 값이 갈리는 사실은 길게 쓴다
    assert am.fact_hits("월 99.9%", ["월 99.99%"]) == [False]
    scores = am.score_record(_rec(answer=answer, facts=("월 99.99%", "300밀리초")), [])
    assert scores["fact_recall"] == 0.5 and scores["all_facts"] == 0


def test_no_gold_gives_none():
    scores = am.score_record(_rec(answer="아무 답", facts=None), [])
    assert scores["fact_recall"] is None and scores["all_facts"] is None
    scores = am.score_record(_rec(answer="아무 답", facts=[]), [])
    assert scores["fact_recall"] is None


# ---------------------------------------------------------------- 거절


def test_hard_abstain():
    s = am.score_record(_rec(answer="", groundable=False), [])
    assert s["hard_abstain"] is True and s["soft_abstain"] is False and s["abstained"] is True
    assert s["has_unsupported_number"] is None
    assert s["all_facts"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "관련 정보를 찾지 못했습니다.",
        "문서에서 찾을 수 없습니다.",
        "제공된 문서에는 해당 내용이 없습니다.",
        "그 값은 확인할 수 없습니다",
        "해당 정보가 없습니다",
        "문서에 포함되어 있지 않습니다",
        "답변드리기 어렵습니다",
    ],
)
def test_soft_abstain_patterns(text):
    s = am.score_record(_rec(answer=text), [])
    assert s["soft_abstain"] is True and s["hard_abstain"] is False and s["abstained"] is True


def test_refusal_phrase_with_fact_hit_is_not_abstention():
    s = am.score_record(_rec(answer="월 99.99%입니다. 다만 세부 근거는 찾을 수 없습니다."), [])
    assert s["soft_abstain"] is False and s["abstained"] is False and s["all_facts"] == 1


def test_normal_answer_is_not_refusal():
    assert am.is_refusal("가용성 목표는 월 99.99%입니다.") is False


def test_out_of_corpus_without_gold_counts_refusal():
    s = am.score_record(_rec(answer="관련 정보를 찾지 못했습니다.", facts=None), [])
    assert s["soft_abstain"] is True and s["fact_recall"] is None


# ---------------------------------------------------------------- 컨텍스트/인용


def test_context_and_citation_hits():
    s = am.score_record(_rec(citations=[_cite("dx", False), _cite("d1", True)]), [])
    assert s["context_hit"] is True and s["citation_doc_hit"] is True
    s = am.score_record(_rec(citations=[_cite("dx", False)]), [])
    assert s["context_hit"] is False and s["citation_doc_hit"] is False
    s = am.score_record(_rec(citations=[]), [])
    assert s["context_hit"] is False and s["citation_doc_hit"] is False
    # 정답 문구/문서가 없는 케이스는 None
    s = am.score_record(_rec(citations=[_cite()], expected_substrings=[], expected_doc_keys=[]), [])
    assert s["context_hit"] is None and s["citation_doc_hit"] is None


def test_scores_has_exactly_the_documented_keys():
    assert tuple(am.score_record(_rec(), [])) == am.SCORE_KEYS


# ---------------------------------------------------------------- 숫자


def test_number_tokens():
    assert am.number_tokens("예산 1,800,000원, 가용성 99.99%, 2026-12-18") == ["1800000", "99.99", "2026", "12", "18"]
    assert am.number_tokens("1. 첫째\n2) 둘째\n- 3. 셋째\n1.5배", ignore_list_markers=True) == ["1.5"]
    assert am.number_tokens("1. 첫째") == ["1"]


def test_unsupported_numbers_supported_by_context_and_question():
    context = "가용성 목표는 월 99.99%이고 예산은 1,800,000원이다."
    answer = "목표는 99.99%, 예산은 1800000원, 질문의 숫자 4500도 언급, 새 값 777."
    assert am.unsupported_numbers(answer, context, "4500은 무엇인가") == ["777"]


def test_unsupported_numbers_ignores_list_markers_and_single_digits():
    answer = "1. 첫째 항목\n2. 둘째 항목은 3개이고 7일이다.\n15. 열다섯째"
    # "15."는 줄 첫머리 목록 번호이므로 제외, 한 자리 숫자도 제외
    assert am.unsupported_numbers(answer, "", "") == []
    assert am.unsupported_numbers("값은 42입니다", "", "") == ["42"]
    assert am.unsupported_numbers("값은 42, 42입니다", "", "") == ["42"]


def test_has_unsupported_number_none_when_abstained():
    s = am.score_record(_rec(answer="관련 정보를 찾지 못했습니다. 123456"), ["123456"])
    assert s["abstained"] is True and s["has_unsupported_number"] is None
    s = am.score_record(_rec(answer="월 99.99%, 123456"), ["123456"])
    assert s["has_unsupported_number"] is True
    s = am.score_record(_rec(answer="월 99.99%"), [])
    assert s["has_unsupported_number"] is False


def test_score_record_reads_stored_unsupported_numbers():
    rec = _rec(answer="월 99.99%", unsupported_numbers=["12345"])
    assert am.score_record(rec)["has_unsupported_number"] is True
    assert am.score_record(_rec(answer="월 99.99%"))["has_unsupported_number"] is None


def test_rescore_records_keeps_errors_and_recomputes():
    rec = _rec(answer="월 99.99%", unsupported_numbers=[], scores={"all_facts": 0})
    err = {"id": "e", "error": "X: y", "scores": dict.fromkeys(am.SCORE_KEYS)}
    out = am.rescore_records([rec, err])
    assert out[0]["scores"]["all_facts"] == 1 and out[1] is err


# ---------------------------------------------------------------- 집계


def _dataset():
    recs = [
        # 컨텍스트 적중 + 전부 포함
        _scored(_rec("a", "월 99.99%", citations=[_cite("d1", True)], unsupported_numbers=[])),
        # 컨텍스트 적중 + 사실 누락(생성 실패) + 미지원 숫자
        _scored(_rec("b", "모릅니다 123456", citations=[_cite("d1", True)], unsupported_numbers=["123456"])),
        # 컨텍스트 미적중 + 소프트 거절(잘못된 거절)
        _scored(_rec("c", "관련 정보를 찾지 못했습니다.", citations=[_cite("dx", False)], unsupported_numbers=[])),
        # 컨텍스트 미적중 + 하드 거절
        _scored(_rec("d", "", groundable=False, citations=[], unsupported_numbers=[])),
        # holdout 케이스(기본 집계에서 제외)
        _scored(_rec("h", "월 99.99%", split="holdout", citations=[_cite()], unsupported_numbers=[])),
        # out_of_corpus: 거절 / 숫자를 지어낸 답변
        _scored(_rec("o1", "관련 정보를 찾지 못했습니다.", facts=None, category="out_of_corpus", expected_doc_keys=[], expected_substrings=[], unsupported_numbers=[])),
        _scored(_rec("o2", "", facts=None, groundable=False, category="out_of_corpus", expected_doc_keys=[], expected_substrings=[], unsupported_numbers=[])),
        _scored(_rec("o3", "값은 8888입니다", facts=None, category="out_of_corpus", expected_doc_keys=[], expected_substrings=[], unsupported_numbers=["8888"])),
        {"id": "err", "split": "tune", "category": "single_doc", "error": "RuntimeError: x", "scores": dict.fromkeys(am.SCORE_KEYS)},
    ]
    return recs


def test_aggregation_tune_only_default_and_conditionals():
    metrics = am.compute_answer_metrics(_dataset())
    assert metrics["include_holdout"] is False and metrics["n_errors"] == 1
    assert set(metrics["splits"]) == {"tune"}
    a = metrics["overall"]["answerable"]
    assert a["n"] == 4
    assert a["fact_recall"] == pytest.approx(0.25)
    assert a["all_facts_rate"] == pytest.approx(0.25)
    assert a["false_abstention_rate"] == pytest.approx(0.5)
    assert a["context_hit_rate"] == pytest.approx(0.5)
    assert a["citation_doc_hit_rate"] == pytest.approx(0.5)
    # 거절하지 않은 답변은 a, b: 둘 중 b만 미지원 숫자
    assert a["n_answered"] == 2 and a["unsupported_number_rate"] == pytest.approx(0.5)
    assert a["all_facts_given_context_hit"] == {"n": 2, "rate": 0.5}
    assert a["all_facts_given_context_miss"] == {"n": 2, "rate": 0.0}


def test_aggregation_out_of_corpus_block():
    o = am.compute_answer_metrics(_dataset())["overall"]["out_of_corpus"]
    assert o["n"] == 3
    assert o["abstention_rate"] == pytest.approx(2 / 3)
    assert o["hard_abstain_rate"] == pytest.approx(1 / 3) and o["soft_abstain_rate"] == pytest.approx(1 / 3)
    assert o["n_answered"] == 1 and o["unsupported_number_rate"] == 1.0
    # out_of_corpus는 정답이 있는 케이스 집계에 들지 않는다
    assert am.compute_answer_metrics(_dataset())["categories"]["out_of_corpus"]["answerable"]["n"] == 0


def test_aggregation_include_holdout_and_groups():
    metrics = am.compute_answer_metrics(_dataset(), include_holdout=True)
    assert set(metrics["splits"]) == {"tune", "holdout"}
    assert metrics["overall"]["answerable"]["n"] == 5
    assert metrics["splits"]["holdout"]["answerable"]["n"] == 1
    assert set(metrics["categories"]) == {"single_doc", "out_of_corpus"}


def test_latency_and_tokens():
    metrics = am.compute_answer_metrics(_dataset())
    lat = metrics["overall"]["latency"]
    assert lat["n"] == 7 and lat["total_median_ms"] == 1000.0 and lat["ttft_median_ms"] == 200.0
    tokens = metrics["overall"]["tokens"]
    assert tokens["main"] == {"calls": 7, "prompt_tokens": 700, "completion_tokens": 70}
    assert "rewrite" not in tokens
    assert am._percentile([1.0, 2.0, 3.0, 4.0], 95) == pytest.approx(3.85)
    assert am._percentile([], 50) is None


def test_render_markdown_sections():
    text = am.render_markdown(am.compute_answer_metrics(_dataset()))
    assert "정답이 있는 케이스" in text and "out_of_corpus" in text and "지연" in text and "토큰 합계" in text
    assert "overall" in text and "category:single_doc" in text and "split:tune" in text
    assert "split:holdout" not in text
    assert "지표 제외(오류) 1건" in text
