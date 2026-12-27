"""
RAG 답변 품질 평가 지표 (순수 모듈, I/O 없음).

app, DB, 네트워크에 접근하지 않으며 scripts.eval.rag_eval_metrics / scripts.eval.rag_pool_sim의 순수 함수만 import합니다.
입력은 scripts/eval/rag_answer_eval.py가 저장하는 레코드입니다(필드는 docs/rag-eval-org-dataset.md의 "답변 품질 평가").

케이스별 점수(record["scores"], 키는 SCORE_KEYS 그대로)
- fact_recall / all_facts: 기준 답변의 answer_facts가 답변에 들어 있는 비율 / 전부 들어 있는지(1/0). 기준이 없으면 None.
- hard_abstain: 파이프라인이 그라운딩 실패(is_groundable=False)로 답변 생성 없이 끝냄.
- soft_abstain: 파이프라인은 답변을 냈지만 본문이 거절 문구이고 기준 사실이 하나도 들어 있지 않음.
- abstained = hard_abstain 또는 soft_abstain.
- context_hit: 인용된 청크 가운데 정답 문구(expected_substrings)를 담은 청크가 있는지. 정답 문구가 없으면 None.
- citation_doc_hit: 인용된 문서 가운데 정답 문서(expected_doc_keys)가 있는지. 정답 문서가 없으면(out_of_corpus) None.
- has_unsupported_number: 답변의 숫자 가운데 인용 청크와 질문 어디에도 없는 것이 있는지. 거절한 케이스는 None.

검색 실패와 생성 실패의 구분
컨텍스트에 정답 문구가 들어 있었는데도 사실이 빠졌다면(context_hit=True 중 all_facts=0) 생성 단계의 문제이고,
컨텍스트에 정답이 없었다면(context_hit=False) 검색(또는 리랭크)이 놓친 것이므로 생성을 탓할 수 없습니다.
그래서 집계는 all_facts를 context_hit별로 나눈 조건부 비율을 함께 보여 줍니다.

집계 대상: 기본은 split이 tune이거나 없는 레코드만이며 include_holdout이면 holdout도 포함합니다(rag_pool_sim.select_records).
error 필드가 있는 레코드(파이프라인 예외)는 지표에서 빼고 건수만 셉니다.
"""

import re
import unicodedata

from scripts.eval.rag_eval_metrics import OUT_OF_CORPUS
from scripts.eval.rag_pool_sim import select_records

SCORE_KEYS = (
    "fact_recall",
    "all_facts",
    "abstained",
    "hard_abstain",
    "soft_abstain",
    "context_hit",
    "citation_doc_hit",
    "has_unsupported_number",
)

_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

# 거절 문구 패턴. 정규화된 답변(공백 제거, 소문자, NFKC)에 적용하므로 공백 없이 적습니다.
# 모델이 "찾지 못했습니다"처럼 쓰도록 시스템 프롬프트가 지시하는 문구와 흔한 변형을 담았습니다.
REFUSAL_PATTERNS = (
    r"찾을수없",
    r"찾지못",
    r"확인할수없",
    r"확인되지않",
    r"확인이어렵",
    r"정보가없",
    r"정보는없",
    r"포함되어있지않",
    r"언급되어있지않",
    r"기재되어있지않",
    r"답변드리기어렵",
    r"답변하기어렵",
    r"알수없",
    r"제공된(?:문서|컨텍스트|자료|내용)(?:에는|에서는|에)[^.]{0,40}(?:없|않)",
)
_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS))

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
# 줄 첫머리의 목록 번호("1.", "2)", "- 3.")는 숫자로 세지 않습니다. 뒤에 공백이 있어야 목록 표시로 봅니다(1.5 같은 소수는 제외).
_LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*(?:[-*>][ \t]+)?\d+[.)](?=[ \t])")


def normalize_for_match(text: str) -> str:
    """사실 문자열 비교용 정규화.

    NFKC 정규화, casefold, 숫자 사이 천 단위 쉼표 제거(1,800,000 -> 1800000), 모든 공백 제거,
    마크다운 강조 `*`와 백틱 제거. 단위와 구두점(99.99%의 `.`과 `%` 등)은 값을 가르므로 남깁니다.
    쉼표 제거는 공백 제거보다 먼저 하므로 "10, 200"처럼 쉼표 뒤에 공백이 있으면 합치지 않습니다.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _THOUSANDS_RE.sub("", text)
    text = text.replace("*", "").replace("`", "")
    return re.sub(r"\s+", "", text)


def fact_hits(answer: str, facts: list[str]) -> list[bool]:
    """facts 각각의 정규화 문자열이 정규화한 답변의 부분 문자열인지."""
    normalized = normalize_for_match(answer)
    return [normalize_for_match(fact) in normalized for fact in facts]


def is_refusal(answer: str) -> bool:
    """정규화한 답변에 REFUSAL_PATTERNS 가운데 하나가 있으면 True(패턴 기반이라 놓치거나 잘못 잡을 수 있음)."""
    return bool(_REFUSAL_RE.search(normalize_for_match(answer)))


def number_tokens(text: str, ignore_list_markers: bool = False) -> list[str]:
    """숫자 토큰 목록(등장 순서, 중복 포함).

    숫자 토큰은 정규식 `\\d+(?:\\.\\d+)?` — 숫자열과 선택적 소수부입니다. 먼저 NFKC로 정규화하고 숫자 사이 천 단위 쉼표를
    지우므로 1,800,000은 1800000 하나이고 99.99%는 99.99입니다. 날짜 2026-12-18은 2026, 12, 18 세 토큰입니다.
    ignore_list_markers=True면 줄 첫머리의 목록 번호("1. ", "2) ")를 먼저 지웁니다.
    """
    text = _THOUSANDS_RE.sub("", unicodedata.normalize("NFKC", text))
    if ignore_list_markers:
        text = _LIST_MARKER_RE.sub("", text)
    return _NUMBER_RE.findall(text)


def unsupported_numbers(answer: str, context: str, question: str) -> list[str]:
    """답변의 숫자 가운데 컨텍스트(인용 청크)와 질문 어디에도 같은 토큰이 없는 것(중복 제거, 등장 순서).

    답변 쪽은 목록 번호와 한 글자 토큰(0~9)을 제외합니다(열거 번호가 만드는 잡음 방지). 컨텍스트와 질문 쪽은 거르지 않고
    모든 토큰을 인정합니다. 토큰이 문자열로 같을 때만 같은 숫자로 보므로 단위 변환(1.8백만 vs 1800000)이나 계산한 값은
    지원되지 않는 것으로 잡힙니다. 충실성 판정이 아니라 근사 지표입니다.
    """
    supported = set(number_tokens(context)) | set(number_tokens(question))
    found: list[str] = []
    for token in number_tokens(answer, ignore_list_markers=True):
        if len(token) == 1 or token in supported or token in found:
            continue
        found.append(token)
    return found


def _gold_facts(record: dict) -> list[str]:
    return list(record.get("answer_facts") or [])


def score_record(record: dict, unsupported: list[str] | None = None) -> dict:
    """레코드 하나의 scores(SCORE_KEYS 전부)를 계산합니다.

    사실·거절 점수는 record["answer"]와 answer_facts에서, context_hit은 citations[].substring_hit에서,
    citation_doc_hit은 citations[].doc_key에서 계산합니다. 미지원 숫자 목록은 인자로 주거나(수집 시점, 청크 원문이 있을 때)
    없으면 record["unsupported_numbers"]를 씁니다(청크 원문을 저장하지 않으므로 --from-cache는 저장된 값을 씁니다).
    둘 다 없으면 has_unsupported_number는 None입니다.
    """
    answer = record.get("answer") or ""
    facts = _gold_facts(record)
    hits = fact_hits(answer, facts) if facts else []
    fact_recall = (sum(hits) / len(hits)) if hits else None
    all_facts = (1 if all(hits) else 0) if hits else None

    hard = record.get("is_groundable") is False
    soft = (not hard) and is_refusal(answer) and not any(hits)
    abstained = hard or soft

    citations = record.get("citations") or []
    expected_subs = record.get("expected_substrings") or []
    context_hit = any(c.get("substring_hit") for c in citations) if expected_subs else None
    expected_docs = record.get("expected_doc_keys") or []
    citation_doc_hit = any(c.get("doc_key") in expected_docs for c in citations) if expected_docs else None

    if unsupported is None:
        unsupported = record.get("unsupported_numbers")
    has_unsupported = None if (abstained or unsupported is None) else bool(unsupported)

    return {
        "fact_recall": fact_recall,
        "all_facts": all_facts,
        "abstained": abstained,
        "hard_abstain": hard,
        "soft_abstain": soft,
        "context_hit": context_hit,
        "citation_doc_hit": citation_doc_hit,
        "has_unsupported_number": has_unsupported,
    }


def rescore_records(records: list[dict]) -> list[dict]:
    """저장된 필드만으로 scores를 다시 계산한 레코드 사본 목록(--from-cache용). error 레코드는 그대로 둡니다."""
    return [r if r.get("error") else {**r, "scores": score_record(r)} for r in records]


# ---------------------------------------------------------------- 집계


def _rate(values: list[bool]) -> float | None:
    return sum(1 for v in values if v) / len(values) if values else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    """선형 보간 분위수(pct는 0~100). 값이 없으면 None."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _scored(records: list[dict], key: str) -> list:
    return [r["scores"][key] for r in records if r["scores"][key] is not None]


def _answerable_block(records: list[dict]) -> dict:
    n_hit = [r for r in records if r["scores"]["context_hit"] is True]
    n_miss = [r for r in records if r["scores"]["context_hit"] is False]
    answered = [r for r in records if r["scores"]["has_unsupported_number"] is not None]
    return {
        "n": len(records),
        "fact_recall": _mean(_scored(records, "fact_recall")),
        "all_facts_rate": _rate([bool(v) for v in _scored(records, "all_facts")]),
        "false_abstention_rate": _rate([r["scores"]["abstained"] for r in records]),
        "context_hit_rate": _rate(_scored(records, "context_hit")),
        "citation_doc_hit_rate": _rate(_scored(records, "citation_doc_hit")),
        "unsupported_number_rate": _rate([r["scores"]["has_unsupported_number"] for r in answered]),
        "n_answered": len(answered),
        "all_facts_given_context_hit": {
            "n": len(n_hit),
            "rate": _rate([bool(r["scores"]["all_facts"]) for r in n_hit]),
        },
        "all_facts_given_context_miss": {
            "n": len(n_miss),
            "rate": _rate([bool(r["scores"]["all_facts"]) for r in n_miss]),
        },
    }


def _ooc_block(records: list[dict]) -> dict:
    answered = [r for r in records if not r["scores"]["abstained"]]
    return {
        "n": len(records),
        "abstention_rate": _rate([r["scores"]["abstained"] for r in records]),
        "hard_abstain_rate": _rate([r["scores"]["hard_abstain"] for r in records]),
        "soft_abstain_rate": _rate([r["scores"]["soft_abstain"] for r in records]),
        "n_answered": len(answered),
        "unsupported_number_rate": _rate(
            [r["scores"]["has_unsupported_number"] for r in answered if r["scores"]["has_unsupported_number"] is not None]
        ),
    }


def _latency_block(records: list[dict]) -> dict:
    total = [r["latency_ms"] for r in records if r.get("latency_ms") is not None]
    ttft = [r["ttft_ms"] for r in records if r.get("ttft_ms") is not None]
    return {
        "n": len(total),
        "total_median_ms": _percentile(total, 50),
        "total_p95_ms": _percentile(total, 95),
        "ttft_n": len(ttft),
        "ttft_median_ms": _percentile(ttft, 50),
        "ttft_p95_ms": _percentile(ttft, 95),
    }


def _token_totals(records: list[dict]) -> dict:
    """단계(main/rewrite/grounding)별 prompt/completion 토큰 합. 단계가 하나도 없으면 그 단계는 빠집니다."""
    totals: dict[str, dict] = {}
    for record in records:
        usage = record.get("token_usage") or {}
        for stage in ("main", "rewrite", "grounding"):
            item = usage.get(stage)
            if not item:
                continue
            slot = totals.setdefault(stage, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            slot["calls"] += 1
            slot["prompt_tokens"] += item.get("prompt_tokens") or 0
            slot["completion_tokens"] += item.get("completion_tokens") or 0
    return totals


def _summarize(records: list[dict]) -> dict:
    answerable = [r for r in records if r["scores"]["fact_recall"] is not None]
    ooc = [r for r in records if r.get("category") == OUT_OF_CORPUS]
    return {
        "n": len(records),
        "answerable": _answerable_block(answerable),
        "out_of_corpus": _ooc_block(ooc),
        "latency": _latency_block(records),
        "tokens": _token_totals(records),
    }


def compute_answer_metrics(records: list[dict], include_holdout: bool = False) -> dict:
    """전체/카테고리별/split별 답변 품질 집계.

    answerable: 기준 답변이 있는 케이스(fact_recall이 None이 아닌 것). n, 사실 recall 평균, 전부 포함 비율(all_facts_rate),
    잘못된 거절 비율(false_abstention_rate), context_hit/citation_doc_hit 비율, 미지원 숫자 비율(거절 안 한 답변 기준),
    그리고 all_facts를 context_hit 참/거짓으로 나눈 조건부 비율(검색 실패와 생성 실패를 가름).
    out_of_corpus: category가 out_of_corpus인 케이스의 거절 비율(올바른 동작)과 hard/soft 구분, 거절하지 않은 답변 중 미지원 숫자 비율.
    latency: 전체 소요와 첫 토큰까지의 중앙값/p95(ms). tokens: 단계별 토큰 합.
    기본은 tune(또는 split 없음)만 집계하고 include_holdout이면 holdout도 포함합니다. error 레코드는 제외하고 n_errors로 셉니다.
    """
    selected = select_records(records, include_holdout)
    errors = [r for r in selected if r.get("error")]
    scored = [r for r in selected if not r.get("error")]
    categories = sorted({r.get("category") or "-" for r in scored})
    splits = sorted({r.get("split") or "-" for r in scored})
    return {
        "include_holdout": include_holdout,
        "n_errors": len(errors),
        "overall": _summarize(scored),
        "categories": {c: _summarize([r for r in scored if (r.get("category") or "-") == c]) for c in categories},
        "splits": {s: _summarize([r for r in scored if (r.get("split") or "-") == s]) for s in splits},
    }


# ---------------------------------------------------------------- 렌더링


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def _cond(block: dict) -> str:
    return f"{_pct(block['rate'])} (n={block['n']})"


def render_markdown(metrics: dict) -> str:
    """compute_answer_metrics 결과를 markdown 표로 렌더링합니다."""
    groups = [("overall", metrics["overall"])]
    groups += [(f"category:{name}", s) for name, s in metrics["categories"].items()]
    groups += [(f"split:{name}", s) for name, s in metrics["splits"].items()]
    scope = "tune + holdout" if metrics["include_holdout"] else "tune(split 없음 포함)"
    lines = [f"집계 대상: {scope}, 지표 제외(오류) {metrics['n_errors']}건", ""]

    lines += [
        "정답이 있는 케이스",
        "",
        "| 구분 | n | 사실 recall | 전부 포함 | 잘못된 거절 | 컨텍스트 적중 | 인용 문서 적중 | 미지원 숫자 | 전부 포함 (컨텍스트 적중 시) | 전부 포함 (컨텍스트 미적중 시) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, summary in groups:
        a = summary["answerable"]
        if not a["n"]:
            continue
        lines.append(
            f"| {label} | {a['n']} | {_pct(a['fact_recall'])} | {_pct(a['all_facts_rate'])} | {_pct(a['false_abstention_rate'])} "
            f"| {_pct(a['context_hit_rate'])} | {_pct(a['citation_doc_hit_rate'])} | {_pct(a['unsupported_number_rate'])} "
            f"| {_cond(a['all_facts_given_context_hit'])} | {_cond(a['all_facts_given_context_miss'])} |"
        )

    lines += [
        "",
        "정답이 없는 케이스 (out_of_corpus)",
        "",
        "| 구분 | n | 거절 | hard | soft | 답변한 수 | 미지원 숫자(답변 중) |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, summary in groups:
        o = summary["out_of_corpus"]
        if not o["n"]:
            continue
        lines.append(
            f"| {label} | {o['n']} | {_pct(o['abstention_rate'])} | {_pct(o['hard_abstain_rate'])} | {_pct(o['soft_abstain_rate'])} "
            f"| {o['n_answered']} | {_pct(o['unsupported_number_rate'])} |"
        )

    lat = metrics["overall"]["latency"]
    lines += [
        "",
        "지연 (ms)",
        "",
        "| 구분 | n | 전체 중앙값 | 전체 p95 | 첫 토큰 중앙값 | 첫 토큰 p95 |",
        "|---|---|---|---|---|---|",
        f"| overall | {lat['n']} | {_ms(lat['total_median_ms'])} | {_ms(lat['total_p95_ms'])} "
        f"| {_ms(lat['ttft_median_ms'])} | {_ms(lat['ttft_p95_ms'])} |",
    ]
    tokens = metrics["overall"]["tokens"]
    if tokens:
        lines += ["", "토큰 합계", "", "| 단계 | 호출 수 | prompt | completion |", "|---|---|---|---|"]
        for stage, t in tokens.items():
            lines.append(f"| {stage} | {t['calls']} | {t['prompt_tokens']} | {t['completion_tokens']} |")
    return "\n".join(lines)

