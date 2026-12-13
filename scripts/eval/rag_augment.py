"""
RAG 평가 데이터셋의 질문 증강(바꿔 쓰기) 도구.

이 스크립트는 LLM, 임베딩, 네트워크를 호출하지 않습니다. 질문을 새로 쓰는 일은 스크립트 밖에서 하고,
이 스크립트는 입력 내보내기, 후보 가져오기, 자동 필터, 검수 표 만들기, 검수 결과 반영만 맡습니다.

전체 절차
1. 씨앗 검수: 씨앗 질문이 문서의 정답 문구로 답할 수 있는 좋은 질문인지 사람이 먼저 확인합니다.
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --export-seed-review
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --check-seed-review data/eval/rag-seed-review-<ts>.csv
2. 생성 입력 내보내기: 씨앗당 바꿔 쓸 유형 2개를 배정해 묶음(기본 24건)별 입력과 프롬프트를 만듭니다.
   입력에는 seed_id, question, styles만 들어가며 정답·문서·분류 정보는 들어가지 않습니다.
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --export-input
3. 외부에서 생성: 프롬프트(.prompt.txt)대로 질문을 바꿔 써서 줄마다 JSON 객체 하나인 파일로 저장합니다.
4. 후보 가져오기·필터: 길이, 중복, 숫자·식별자 보존, 정답 누출 등을 자동으로 거릅니다.
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --import-candidates out-b1.jsonl out-b2.jsonl --generator <이름>
   모자란 유형만 다시 생성하려면
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --export-input --only-missing data/eval/rag-augment-candidates-<ts>.jsonl
   재생성분은 --merge <기존 후보 파일>로 합칩니다(탈락해 있던 항목만 바뀌고 attempt가 늘어납니다).
5. 1차 판정(선택): 씨앗 질문과 후보가 같은 것을 묻는지 외부에서 판정받아 후보 파일에 기록합니다.
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --export-precheck-input data/eval/rag-augment-candidates-<ts>.jsonl
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --set-precheck verdicts.jsonl --candidates data/eval/rag-augment-candidates-<ts>.jsonl
6. 검수: 필터를 통과한 후보를 사람이 ok/ng로 판정합니다.
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --export-review data/eval/rag-augment-candidates-<ts>.jsonl
7. 반영: ok로 판정한 후보만 케이스 파일 끝에 paraphrase 케이스로 덧붙입니다(--out이 없으면 --cases 파일을 갱신).
   PYTHONPATH=. python3 scripts/eval/rag_augment.py --apply-review reviewed.csv --candidates data/eval/rag-augment-candidates-<ts>.jsonl

출력 파일은 --out을 주지 않으면 data/eval/ 아래에 타임스탬프 이름으로 만들어집니다.
오류가 나면 stderr에 한국어 메시지를 쓰고 종료 코드 1을 반환합니다.
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from scripts.eval.rag_augment_filters import (
    REASONS,
    check_candidate,
    missing_target_terms,
    styles_for,
    target_terms,
)
from scripts.eval.rag_docset import (
    STRUCT_CASES,
    STRUCT_MANIFEST,
    DocEntry,
    RagCase,
    load_cases,
    load_manifest,
    source_texts,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = _REPO_ROOT / "data" / "eval"

DEFAULT_BATCH_SIZE = 24
CONTEXT_CHARS = 150
JOIN_SEP = " ‖ "
NEWLINE_MARK = " ⏎ "
ANSWER_OPEN = "【"
ANSWER_CLOSE = "】"
HEADER_ONLY_FLAG = "header-only-clue"
ANSWER_NOT_FOUND_FLAG = "answer-not-found"
PRECHECK_VERDICTS = ("same", "different", "unsure")
REVIEW_VERDICTS = ("ok", "ng")

SEED_REVIEW_COLUMNS = (
    "seed_id",
    "category",
    "split",
    "doc_key",
    "question",
    "expected_substring",
    "section_path",
    "answer_context",
    "flags",
    "verdict",
    "comment",
)
AUGMENT_REVIEW_COLUMNS = (
    "seed_id",
    "style",
    "category",
    "split",
    "seed_question",
    "candidate",
    "expected_substring",
    "flags",
    "precheck",
    "verdict",
    "comment",
)
CANDIDATE_KEYS = (
    "seed_id",
    "style",
    "question",
    "generator",
    "attempt",
    "filter_reasons",
    "precheck",
    "precheck_reason",
)
CASE_KEYS = (
    "id",
    "category",
    "question",
    "expected_doc_keys",
    "forbidden_doc_keys",
    "access",
    "note",
    "expected_substrings",
    "split",
    "origin",
    "seed_id",
)

SEED_REVIEW_GUIDE = """\
씨앗 질문 검수 안내

각 행의 verdict 칸에 ok 또는 ng를 적습니다. 빈칸은 허용되지 않습니다.
기준은 다음 4가지이며 모두 만족하면 ok입니다.
1) 실제 직원이 물을 법한 질문이다.
2) expected_substring이 그 질문의 답이다.
3) 문서의 다른 곳에서는 답할 수 없다.
4) 질문이 답을 미리 말하지 않는다.

ng이면 comment 칸에 이유나 고칠 문장을 적습니다.
answer_context는 정답 문구 앞뒤 150자이며, 정답 문구는 【 】로 감싸 표시했습니다. 줄바꿈은 ⏎로 바꿨습니다.
flags의 header-only-clue는 대상 이름이 섹션 제목에만 있는 질문이라는 표시입니다.
"""

AUGMENT_REVIEW_GUIDE = """\
증강 질문 검수 안내

각 행의 verdict 칸에 ok 또는 ng를 적습니다. 빈칸은 허용되지 않습니다.
기준은 다음 5가지이며 모두 만족하면 ok입니다.
1) 씨앗과 같은 정답 문구로 답할 수 있다.
2) 대상(서비스, 센터, 환경, 커밋의 변경 대상)이 유지됐다.
3) 숫자와 식별자가 유지됐다.
4) 실제 직원이 쓸 법한 문장이다.
5) 정답을 미리 말하고 있지 않다.

flags에 header-only-clue가 있는 줄은 대상 이름이 그대로인지 먼저 봅니다.
flags의 target-term-missing:<낱말>은 정답 섹션 제목의 낱말이 후보에서 빠졌다는 표시입니다.
candidate를 직접 고쳐 써도 됩니다. 고친 문장은 반영할 때 자동 필터를 다시 통과해야 합니다.
precheck는 1차 판정이며 참고용입니다. 이 값만으로 탈락시키지 않습니다.
ng이면 comment 칸에 이유를 적습니다.
"""

_GENERATION_ROLE = """\
당신은 사내 문서 검색 시스템의 평가용 질문을 바꿔 쓰는 작업을 합니다.
아래 입력의 각 줄에는 원래 질문(question)과 만들어야 할 유형(styles)이 있습니다.
styles에 적힌 유형마다 원래 질문을 그 유형의 문체로 바꿔 쓰세요."""

_GENERATION_RULES = """\
규칙
- 원래 질문과 같은 것을 묻습니다.
- 대상 이름(서비스, 센터, 환경, 기능, 큐, API 이름 등 고유한 이름)은 글자 그대로 유지합니다.
- 숫자와 영문 식별자(p99, 경로, 코드 등)는 바꾸거나 빼거나 더하지 않습니다. 숫자를 한글 수사로 바꾸지 않습니다.
- 답을 추측해 넣지 않습니다.
- 질문 하나를 한 줄로 씁니다(8자 이상 200자 이하).
- 원래 질문과 거의 같은 문장은 안 됩니다.
- 어떤 파일도 열거나 검색하지 않고 주어진 질문만 보고 씁니다."""

_GENERATION_STYLES = """\
유형
- colloquial: 사내 메신저에서 동료에게 묻듯 구어체 한 문장으로 씁니다.
- keyword: 검색창에 넣듯 핵심어만 나열하고 종결어미를 쓰지 않습니다.
- synonym: 대상 이름, 숫자, 식별자가 아닌 일반 낱말을 다른 말로 바꾼 한 문장으로 씁니다.

예시(이 작업과 무관한 소재)
원문: 사내 식당 점심 운영 시간은 몇 시부터 몇 시까지인가요?
- colloquial: 식당 점심 몇 시부터 몇 시까지 해요?
- keyword: 사내 식당 점심 운영 시간
- synonym: 사내 식당의 점심 영업은 몇 시에 시작해서 몇 시에 끝나나요?"""

_GENERATION_OUTPUT = """\
출력 형식
입력 한 줄마다 styles에 적힌 유형별로 한 줄씩 씁니다. 줄마다 JSON 객체 하나이며 형태는 다음과 같습니다.
{"seed_id": "입력의 seed_id", "style": "유형 이름", "question": "바꿔 쓴 질문"}
다른 설명이나 코드 펜스 없이 JSON 줄만 출력합니다."""

_PRECHECK_ROLE = """\
당신은 두 질문이 같은 것을 묻는지 판정하는 작업을 합니다.
아래 입력의 각 줄에는 씨앗 질문(seed_question)과 바꿔 쓴 질문(candidate)이 있습니다."""

_PRECHECK_RULES = """\
판정(verdict)
- same: 두 질문이 같은 답으로 답할 수 있습니다.
- different: 묻는 대상이나 범위가 달라졌습니다. 대상 이름, 숫자, 식별자가 빠지거나 바뀐 경우도 포함합니다.
- unsure: 판단하기 어렵습니다.

어떤 파일도 열거나 검색하지 않고 주어진 두 질문만 보고 판정합니다."""

_PRECHECK_OUTPUT = """\
출력 형식
입력 한 줄마다 한 줄씩 씁니다. 줄마다 JSON 객체 하나이며 형태는 다음과 같습니다.
{"seed_id": "입력의 seed_id", "style": "입력의 style", "verdict": "same|different|unsure", "reason": "한 줄 사유"}
다른 설명이나 코드 펜스 없이 JSON 줄만 출력합니다."""


class AugmentError(Exception):
    """입력 검증 실패 등 사용자가 고칠 수 있는 오류. main이 stderr에 메시지를 쓰고 1을 반환합니다."""


# ---------------------------------------------------------------------------
# 공용 입출력 헬퍼
# ---------------------------------------------------------------------------


def _write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _jsonl_text(records: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    """utf-8-sig(BOM)로 CSV를 씁니다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path, required: tuple[str, ...]) -> list[dict]:
    """CSV를 읽어 행 dict 목록으로 반환합니다. 필수 열이 없으면 AugmentError. 빈 셀은 빈 문자열입니다.

    UTF-8(BOM 유무 무관)만 읽습니다. 표 프로그램이 다른 인코딩으로 저장한 파일은 AugmentError로 알립니다.
    """
    try:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            missing = [c for c in required if c not in (reader.fieldnames or [])]
            if missing:
                raise AugmentError(f"{path}: 필수 열 {missing}이 없습니다.")
            return [{k: (v or "") for k, v in row.items() if k is not None} for row in reader]
    except UnicodeDecodeError as exc:
        raise AugmentError(f"{path}: UTF-8로 읽을 수 없습니다. 'CSV UTF-8' 형식으로 다시 저장하세요.") from exc


def read_jsonl_records(paths: list[Path], required: tuple[str, ...]) -> list[tuple[str, dict]]:
    """줄마다 JSON 객체인 파일들을 읽어 (파일:줄 번호, 객체) 목록으로 반환합니다.

    빈 줄과 코드 펜스(```)로 시작하는 줄은 건너뜁니다. JSON이 아니거나 필수 키가 없거나
    필수 값이 문자열이 아니면 AugmentError(파일·줄 번호 포함)입니다.
    """
    records: list[tuple[str, dict]] = []
    for path in paths:
        for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("```"):
                continue
            where = f"{path}:{lineno}"
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AugmentError(f"{where}: JSON이 아닙니다 ({exc.msg}).") from exc
            if not isinstance(obj, dict):
                raise AugmentError(f"{where}: JSON 객체가 아닙니다.")
            missing = [k for k in required if k not in obj]
            if missing:
                raise AugmentError(f"{where}: 필수 키 {missing}가 없습니다.")
            bad = [k for k in required if not isinstance(obj[k], str)]
            if bad:
                raise AugmentError(f"{where}: {bad}의 값은 문자열이어야 합니다.")
            records.append((where, obj))
    return records


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _default_path(name: str, suffix: str) -> Path:
    return DEFAULT_OUT_DIR / f"{name}-{_timestamp()}{suffix}"


# ---------------------------------------------------------------------------
# 씨앗·정답 위치·섹션 경로
# ---------------------------------------------------------------------------


def seeds_of(cases: list[RagCase]) -> list[RagCase]:
    """origin이 seed인 케이스를 파일 순서대로 반환합니다."""
    return [c for c in cases if c.origin == "seed"]


def section_path(text: str, pos: int) -> str:
    """pos 앞의 가장 가까운 H2 제목과 그 H2 안의 가장 가까운 H3 제목을 'H2 > H3'로 반환합니다.

    코드 펜스(```) 안의 줄은 헤더로 보지 않습니다. H3가 없으면 H2만, 헤더가 없으면 빈 문자열입니다.
    """
    h2 = ""
    h3 = ""
    in_fence = False
    offset = 0
    for raw in text.splitlines(keepends=True):
        start, offset = offset, offset + len(raw)
        if start > pos:
            break
        if raw.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and raw.startswith("## "):
            h2, h3 = raw.lstrip("#").strip(), ""
        elif not in_fence and raw.startswith("### ") and h2:
            h3 = raw.lstrip("#").strip()
    if not h2:
        return ""
    return f"{h2} > {h3}" if h3 else h2


def locate_answers(case: RagCase, texts: dict[str, str]) -> list[tuple[str, int] | None]:
    """정답 문구마다 expected_doc_keys 순서대로 원문에서 find해 (doc_key, 위치)를 반환합니다. 못 찾으면 None."""
    located: list[tuple[str, int] | None] = []
    for sub in case.expected_substrings:
        found = None
        for key in case.expected_doc_keys:
            pos = texts.get(key, "").find(sub)
            if pos >= 0:
                found = (key, pos)
                break
        located.append(found)
    return located


def _flatten_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", NEWLINE_MARK)


def answer_context(text: str, pos: int, sub: str) -> str:
    """정답 앞 150자 + 【정답 문구】 + 뒤 150자. 줄바꿈은 ' ⏎ '로 바꿉니다."""
    before = text[max(0, pos - CONTEXT_CHARS) : pos]
    after = text[pos + len(sub) : pos + len(sub) + CONTEXT_CHARS]
    return _flatten_newlines(f"{before}{ANSWER_OPEN}{sub}{ANSWER_CLOSE}{after}")


def _is_markdown(entry: DocEntry | None) -> bool:
    return entry is not None and entry.source_kind == "document" and entry.file.endswith(".md")


def answer_section_paths(case: RagCase, entries: list[DocEntry], texts: dict[str, str]) -> list[str | None]:
    """정답 문구마다의 section_path. 정답을 못 찾으면 None, 마크다운 문서가 아니면 빈 문자열입니다."""
    by_key = {e.doc_key: e for e in entries}
    paths: list[str | None] = []
    for found in locate_answers(case, texts):
        if found is None:
            paths.append(None)
        elif _is_markdown(by_key.get(found[0])):
            paths.append(section_path(texts[found[0]], found[1]))
        else:
            paths.append("")
    return paths


def seed_target_terms(case: RagCase, entries: list[DocEntry], texts: dict[str, str]) -> list[str]:
    """씨앗 정답의 section_path에서 구한 대상 낱말(중복 없이, 순서 유지)."""
    terms: list[str] = []
    for path in answer_section_paths(case, entries, texts):
        for term in target_terms(case.question, path or ""):
            if term not in terms:
                terms.append(term)
    return terms


# ---------------------------------------------------------------------------
# 씨앗 검수
# ---------------------------------------------------------------------------


def build_seed_review_rows(seeds: list[RagCase], entries: list[DocEntry], texts: dict[str, str]) -> list[dict]:
    """씨앗마다 검수 표 한 행을 만듭니다."""
    rows = []
    for seed in seeds:
        located = locate_answers(seed, texts)
        contexts = [
            answer_context(texts[found[0]], found[1], sub) if found else ""
            for sub, found in zip(seed.expected_substrings, located)
        ]
        paths = answer_section_paths(seed, entries, texts)
        flags = []
        if HEADER_ONLY_FLAG in seed.note:
            flags.append(HEADER_ONLY_FLAG)
        if any(found is None for found in located):
            flags.append(ANSWER_NOT_FOUND_FLAG)
        rows.append(
            {
                "seed_id": seed.id,
                "category": seed.category,
                "split": seed.split or "",
                "doc_key": ";".join(seed.expected_doc_keys),
                "question": seed.question,
                "expected_substring": JOIN_SEP.join(seed.expected_substrings),
                "section_path": JOIN_SEP.join(p or "" for p in paths),
                "answer_context": JOIN_SEP.join(contexts),
                "flags": ";".join(flags),
                "verdict": "",
                "comment": "",
            }
        )
    return rows


@dataclass
class SeedReviewResult:
    errors: list[str]
    n_ok: int = 0
    n_ng: int = 0
    ng_rows: list[dict] | None = None
    edited_rows: list[dict] | None = None


def check_seed_review_rows(rows: list[dict], seeds: list[RagCase]) -> SeedReviewResult:
    """씨앗 검수 표를 검사합니다. errors가 비어 있으면 ok/ng 집계와 ng·수정 행을 채워 반환합니다."""
    errors: list[str] = []
    seed_by_id = {s.id: s for s in seeds}
    ids = [r["seed_id"].strip() for r in rows]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errors.append(f"seed_id가 중복된 행이 있습니다: {', '.join(dup)}")
    missing = [s.id for s in seeds if s.id not in set(ids)]
    extra = sorted(set(ids) - set(seed_by_id))
    if missing or extra:
        errors.append(
            "CSV의 seed_id가 현재 씨앗과 다릅니다."
            + (f" 빠진 씨앗: {', '.join(missing)}." if missing else "")
            + (f" 모르는 seed_id: {', '.join(extra)}." if extra else "")
        )
    empty = [r["seed_id"] for r in rows if not r["verdict"].strip()]
    if empty:
        errors.append(f"verdict가 비어 있는 seed_id {len(empty)}건: {', '.join(empty)}")
    unknown = [f"{r['seed_id']}({r['verdict']!r})" for r in rows if r["verdict"].strip() and r["verdict"].strip().lower() not in REVIEW_VERDICTS]
    if unknown:
        errors.append(f"verdict는 ok 또는 ng여야 합니다: {', '.join(unknown)}")
    if errors:
        return SeedReviewResult(errors=errors)
    ng_rows = [r for r in rows if r["verdict"].strip().lower() == "ng"]
    edited = [r for r in rows if r["question"].strip() != seed_by_id[r["seed_id"].strip()].question]
    return SeedReviewResult(
        errors=[], n_ok=len(rows) - len(ng_rows), n_ng=len(ng_rows), ng_rows=ng_rows, edited_rows=edited
    )


# ---------------------------------------------------------------------------
# 프롬프트
# ---------------------------------------------------------------------------


def build_generation_prompt(batch: list[dict]) -> str:
    """질문 바꿔 쓰기 프롬프트. batch의 각 레코드(seed_id, question, styles)를 JSON 한 줄씩 끝에 붙입니다."""
    parts = [_GENERATION_ROLE, _GENERATION_RULES, _GENERATION_STYLES, _GENERATION_OUTPUT]
    return "\n\n".join(parts) + "\n\n입력\n" + _jsonl_text(batch)


def build_precheck_prompt(records: list[dict]) -> str:
    """두 질문이 같은 것을 묻는지 판정하는 프롬프트. 입력 레코드를 JSON 한 줄씩 끝에 붙입니다."""
    parts = [_PRECHECK_ROLE, _PRECHECK_RULES, _PRECHECK_OUTPUT]
    return "\n\n".join(parts) + "\n\n입력\n" + _jsonl_text(records)


# ---------------------------------------------------------------------------
# 후보 파일
# ---------------------------------------------------------------------------


def _style_order(seeds: list[RagCase]) -> dict[tuple[str, str], int]:
    order = {}
    n = 0
    for i, seed in enumerate(seeds):
        for style in styles_for(i):
            order[(seed.id, style)] = n
            n += 1
    return order


def load_candidates(path: Path, seeds: list[RagCase]) -> list[dict]:
    """후보 파일을 읽고 씨앗·유형 배정과 중복을 검증합니다."""
    index = {s.id: i for i, s in enumerate(seeds)}
    records: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for where, obj in read_jsonl_records([Path(path)], ("seed_id", "style", "question")):
        if obj["seed_id"] not in index:
            raise AugmentError(f"{where}: 모르는 seed_id {obj['seed_id']!r}입니다.")
        if obj["style"] not in styles_for(index[obj["seed_id"]]):
            raise AugmentError(f"{where}: {obj['seed_id']}에 배정되지 않은 유형 {obj['style']!r}입니다.")
        key = (obj["seed_id"], obj["style"])
        if key in seen:
            raise AugmentError(f"{where}: ({key[0]}, {key[1]})가 중복입니다.")
        seen.add(key)
        records.append(
            {
                "seed_id": obj["seed_id"],
                "style": obj["style"],
                "question": obj["question"],
                "generator": obj.get("generator", ""),
                "attempt": obj.get("attempt", 1),
                "filter_reasons": list(obj.get("filter_reasons", [])),
                "precheck": obj.get("precheck"),
                "precheck_reason": obj.get("precheck_reason"),
            }
        )
    return records


def sort_candidates(records: list[dict], seeds: list[RagCase]) -> list[dict]:
    order = _style_order(seeds)
    return sorted(records, key=lambda r: order[(r["seed_id"], r["style"])])


def passed(records: list[dict]) -> list[dict]:
    """필터를 통과한 후보만."""
    return [r for r in records if not r["filter_reasons"]]


def merge_candidates(
    seeds: list[RagCase],
    new_items: list[tuple[str, dict]],
    generator: str,
    existing: list[dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """생성 결과(new_items)를 필터에 통과시켜 기존 후보와 합칩니다.

    반환은 (합친 전체 후보(씨앗 순서 → 유형 배정 순서), 이번에 새로 만든 후보)입니다.
    기존에 통과해 있는 (씨앗, 유형)을 다시 넣으면 오류이고, 탈락해 있던 것은 새 것으로 바꾸며 attempt를 1 늘립니다.
    """
    existing = existing or []
    index = {s.id: i for i, s in enumerate(seeds)}
    existing_by_key = {(r["seed_id"], r["style"]): r for r in existing}
    errors: list[str] = []
    incoming: dict[tuple[str, str], tuple[str, dict]] = {}
    for where, obj in new_items:
        seed_id, style = obj["seed_id"], obj["style"]
        if seed_id not in index:
            errors.append(f"{where}: 모르는 seed_id {seed_id!r}입니다.")
            continue
        if style not in styles_for(index[seed_id]):
            errors.append(f"{where}: {seed_id}에 배정되지 않은 유형 {style!r}입니다.")
            continue
        key = (seed_id, style)
        if key in incoming:
            errors.append(f"{where}: ({seed_id}, {style})가 중복입니다(첫 등장 {incoming[key][0]}).")
            continue
        old = existing_by_key.get(key)
        if old is not None and not old["filter_reasons"]:
            errors.append(f"{where}: ({seed_id}, {style})는 기존 후보 파일에서 이미 통과해 있습니다.")
            continue
        incoming[key] = (where, obj)
    if errors:
        raise AugmentError("\n".join(errors))

    seed_questions = {s.id: s.question for s in seeds}
    passed_questions = [r["question"] for r in passed(existing)]
    merged = dict(existing_by_key)
    created: list[dict] = []
    for i, seed in enumerate(seeds):
        for style in styles_for(i):
            item = incoming.get((seed.id, style))
            if item is None:
                continue
            question = item[1]["question"]
            others = [q for sid, q in seed_questions.items() if sid != seed.id] + passed_questions
            reasons = check_candidate(seed.question, question, seed.expected_substrings, others)
            if not reasons:
                passed_questions.append(question)
            old = existing_by_key.get((seed.id, style))
            record = {
                "seed_id": seed.id,
                "style": style,
                "question": question,
                "generator": generator,
                "attempt": (old["attempt"] + 1) if old else 1,
                "filter_reasons": reasons,
                "precheck": None,
                "precheck_reason": None,
            }
            merged[(seed.id, style)] = record
            created.append(record)
    return sort_candidates(list(merged.values()), seeds), created


def import_summary(seeds: list[RagCase], created: list[dict], merged: list[dict]) -> list[str]:
    """--import-candidates의 stdout 요약 줄들."""
    n_pass = len(passed(created))
    reason_counts = Counter(reason for r in created for reason in r["filter_reasons"])
    passed_by_seed = Counter(r["seed_id"] for r in passed(merged))
    passed_keys = {(r["seed_id"], r["style"]) for r in passed(merged)}
    missing = sum(1 for i, s in enumerate(seeds) for st in styles_for(i) if (s.id, st) not in passed_keys)
    short = [s.id for s in seeds if passed_by_seed[s.id] < 2]
    lines = [
        f"생성 {len(created)}건, 통과 {n_pass}건, 탈락 {len(created) - n_pass}건",
        "사유별 탈락: " + ", ".join(f"{r} {reason_counts[r]}건" for r in REASONS),
        f"통과 후보가 없는 (씨앗, 유형): {missing}건 / 전체 {2 * len(seeds)}건",
        f"통과 후보가 2개 미만인 씨앗 {len(short)}건" + (": " + " ".join(short) if short else ""),
    ]
    return lines


def missing_input_records(seeds: list[RagCase], candidates: list[dict]) -> list[dict]:
    """--only-missing: 통과 후보가 없는 유형만 styles에 담은 생성 입력 레코드."""
    passed_keys = {(r["seed_id"], r["style"]) for r in passed(candidates)}
    records = []
    for i, seed in enumerate(seeds):
        styles = [st for st in styles_for(i) if (seed.id, st) not in passed_keys]
        if styles:
            records.append({"seed_id": seed.id, "question": seed.question, "styles": styles})
    return records


def input_records(seeds: list[RagCase]) -> list[dict]:
    """생성 입력 레코드. 키는 seed_id, question, styles뿐입니다."""
    return [
        {"seed_id": seed.id, "question": seed.question, "styles": list(styles_for(i))}
        for i, seed in enumerate(seeds)
    ]


def batched(records: list[dict], size: int) -> list[list[dict]]:
    return [records[i : i + size] for i in range(0, len(records), size)]


# ---------------------------------------------------------------------------
# 1차 판정
# ---------------------------------------------------------------------------


def precheck_input_records(seeds: list[RagCase], candidates: list[dict]) -> list[dict]:
    """필터를 통과한 후보만 {seed_id, style, seed_question, candidate} 레코드로 만듭니다."""
    question_of = {s.id: s.question for s in seeds}
    return [
        {
            "seed_id": r["seed_id"],
            "style": r["style"],
            "seed_question": question_of[r["seed_id"]],
            "candidate": r["question"],
        }
        for r in passed(candidates)
    ]


def apply_precheck(candidates: list[dict], verdict_items: list[tuple[str, dict]]) -> tuple[list[dict], list[str]]:
    """판정을 후보에 기록한 새 목록과 stdout 요약 줄들을 반환합니다. 오류는 AugmentError."""
    by_key = {(r["seed_id"], r["style"]): r for r in candidates}
    errors: list[str] = []
    seen: dict[tuple[str, str], str] = {}
    for where, obj in verdict_items:
        key = (obj["seed_id"], obj["style"])
        if obj["verdict"] not in PRECHECK_VERDICTS:
            errors.append(f"{where}: verdict는 {'/'.join(PRECHECK_VERDICTS)} 중 하나여야 합니다 (got {obj['verdict']!r}).")
        if key not in by_key:
            errors.append(f"{where}: 후보 파일에 없는 ({key[0]}, {key[1]})입니다.")
        elif by_key[key]["filter_reasons"]:
            errors.append(f"{where}: ({key[0]}, {key[1]})는 필터에서 탈락한 후보입니다.")
        if key in seen:
            errors.append(f"{where}: ({key[0]}, {key[1]})가 중복입니다(첫 등장 {seen[key]}).")
        seen.setdefault(key, where)
    if errors:
        raise AugmentError("\n".join(errors))
    verdicts = {(o["seed_id"], o["style"]): o for _, o in verdict_items}
    updated = []
    for rec in candidates:
        rec = dict(rec)
        judged = verdicts.get((rec["seed_id"], rec["style"]))
        if judged is not None:
            rec["precheck"] = judged["verdict"]
            rec["precheck_reason"] = judged["reason"]
        updated.append(rec)
    dist = Counter(r["precheck"] for r in passed(updated) if r["precheck"])
    n_none = sum(1 for r in passed(updated) if not r["precheck"])
    lines = [
        "판정 분포: " + ", ".join(f"{v} {dist[v]}건" for v in PRECHECK_VERDICTS),
        f"판정이 없는 통과 후보: {n_none}건",
    ]
    return updated, lines


# ---------------------------------------------------------------------------
# 증강 검수 표
# ---------------------------------------------------------------------------


def precheck_cell(record: dict) -> str:
    verdict = record.get("precheck") or ""
    if verdict in ("different", "unsure") and record.get("precheck_reason"):
        return f"{verdict}: {record['precheck_reason']}"
    return verdict


def build_review_rows(
    seeds: list[RagCase], candidates: list[dict], entries: list[DocEntry], texts: dict[str, str]
) -> list[dict]:
    """필터를 통과한 후보마다 검수 표 한 행을 만듭니다."""
    seed_by_id = {s.id: s for s in seeds}
    terms_cache: dict[str, list[str]] = {}
    rows = []
    for rec in passed(candidates):
        seed = seed_by_id[rec["seed_id"]]
        if seed.id not in terms_cache:
            terms_cache[seed.id] = seed_target_terms(seed, entries, texts)
        flags = [HEADER_ONLY_FLAG] if HEADER_ONLY_FLAG in seed.note else []
        flags += [f"target-term-missing:{t}" for t in missing_target_terms(rec["question"], terms_cache[seed.id])]
        rows.append(
            {
                "seed_id": seed.id,
                "style": rec["style"],
                "category": seed.category,
                "split": seed.split or "",
                "seed_question": seed.question,
                "candidate": rec["question"],
                "expected_substring": JOIN_SEP.join(seed.expected_substrings),
                "flags": ";".join(flags),
                "precheck": precheck_cell(rec),
                "verdict": "",
                "comment": "",
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 검수 결과 반영
# ---------------------------------------------------------------------------


def plan_apply(
    seeds: list[RagCase], cases: list[RagCase], candidates: list[dict], rows: list[dict]
) -> tuple[list[dict], dict]:
    """검수 표를 케이스 dict 목록(씨앗 순서 → p1, p2)과 통계로 바꿉니다. 오류는 AugmentError(파일은 건드리지 않음).

    필터를 통과한 후보는 전부 검수 표에 행이 있어야 합니다. 행이 빠져 있으면 검수하지 않은 후보로 보고 오류로 처리합니다.
    """
    errors: list[str] = []
    if any(c.origin == "paraphrase" for c in cases):
        errors.append("케이스 파일에 이미 origin이 paraphrase인 케이스가 있습니다.")
    index = {s.id: i for i, s in enumerate(seeds)}
    seed_by_id = {s.id: s for s in seeds}
    passed_by_key = {(r["seed_id"], r["style"]): r for r in passed(candidates)}

    by_key: dict[tuple[str, str], dict] = {}
    for n, row in enumerate(rows, start=2):  # CSV 2행부터 데이터
        key = (row["seed_id"].strip(), row["style"].strip())
        label = f"CSV {n}행 ({key[0]}, {key[1]})"
        verdict = row["verdict"].strip().lower()
        if not verdict:
            errors.append(f"{label}: verdict가 비어 있습니다.")
        elif verdict not in REVIEW_VERDICTS:
            errors.append(f"{label}: verdict는 ok 또는 ng여야 합니다 (got {row['verdict']!r}).")
        if key not in passed_by_key:
            errors.append(f"{label}: 후보 파일의 통과 후보에 없는 행입니다.")
            continue
        if key in by_key:
            errors.append(f"{label}: 같은 (씨앗, 유형) 행이 중복입니다.")
            continue
        if row["seed_question"].strip() != seed_by_id[key[0]].question:
            errors.append(f"{label}: seed_question이 지금의 씨앗 질문과 다릅니다(낡은 CSV).")
            continue
        by_key[key] = {**row, "_verdict": verdict}
    listed = {(row["seed_id"].strip(), row["style"].strip()) for row in rows}
    unreviewed = [key for key in passed_by_key if key not in listed]
    if unreviewed:
        errors.append(
            f"검수 행이 없는 통과 후보 {len(unreviewed)}건: " + ", ".join(f"({k[0]}, {k[1]})" for k in unreviewed)
        )

    # ok 행의 최종 문장과 고쳐 쓴 행의 필터 재검사
    final_of: dict[tuple[str, str], str] = {}
    edited_keys: set[tuple[str, str]] = set()
    for key, row in by_key.items():
        if row["_verdict"] != "ok":
            continue
        original = passed_by_key[key]["question"]
        final = row["candidate"].strip()
        final_of[key] = final
        if final != original.strip():
            edited_keys.add(key)
    seed_questions = {s.id: s.question for s in seeds}
    for key in sorted(edited_keys, key=lambda k: (index[k[0]], k[1])):
        seed = seed_by_id[key[0]]
        others = [q for sid, q in seed_questions.items() if sid != seed.id]
        others += [text for other, text in final_of.items() if other != key]
        reasons = check_candidate(seed.question, final_of[key], seed.expected_substrings, others)
        if reasons:
            errors.append(f"({key[0]}, {key[1]}): 고쳐 쓴 문장이 자동 필터를 통과하지 못했습니다: {', '.join(reasons)}")
    if errors:
        raise AugmentError("\n".join(errors))

    new_cases: list[dict] = []
    n_ng = sum(1 for row in by_key.values() if row["_verdict"] == "ng")
    for i, seed in enumerate(seeds):
        for pos, style in enumerate(styles_for(i), start=1):
            key = (seed.id, style)
            if key not in final_of:
                continue
            note = f"paraphrase: {style}" + ("; edited" if key in edited_keys else "")
            new_cases.append(
                {
                    "id": f"{seed.id}-p{pos}",
                    "category": seed.category,
                    "question": final_of[key],
                    "expected_doc_keys": list(seed.expected_doc_keys),
                    "forbidden_doc_keys": list(seed.forbidden_doc_keys),
                    "access": {
                        "accessible_task_ids": seed.access.accessible_task_ids,
                        "can_view_restricted": seed.access.can_view_restricted,
                    },
                    "note": note,
                    "expected_substrings": list(seed.expected_substrings),
                    "split": seed.split,
                    "origin": "paraphrase",
                    "seed_id": seed.id,
                }
            )
    stats = {
        "n_ng": n_ng,
        "n_edited": len(edited_keys),
        "styles": Counter(c["note"].split(": ", 1)[1].split(";")[0] for c in new_cases),
    }
    return new_cases, stats


def write_applied_cases(cases_path: Path, out_path: Path, new_cases: list[dict]) -> list[RagCase]:
    """원래 케이스 파일의 바이트를 그대로 두고 새 줄을 덧붙여 out_path에 쓰고, load_cases로 다시 읽어 검증합니다.

    임시 파일에 쓰고 검증을 통과한 뒤에 옮기므로, 검증에 실패하면 out_path는 바뀌지 않습니다.
    """
    raw = Path(cases_path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        raw += b"\n"
    body = raw + _jsonl_text(new_cases).encode("utf-8")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_bytes(body)
    try:
        before = len(load_cases(cases_path))
        reloaded = load_cases(tmp)
        if len(reloaded) != before + len(new_cases):
            raise AugmentError("반영 결과를 다시 읽었을 때 케이스 수가 맞지 않습니다.")
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, out_path)
    return reloaded


def apply_summary(seeds: list[RagCase], new_cases: list[dict], stats: dict) -> list[str]:
    per_seed = Counter(c["seed_id"] for c in new_cases)
    dist = Counter(per_seed[s.id] for s in seeds)

    def fmt(counter: Counter) -> str:
        return ", ".join(f"{k} {v}건" for k, v in sorted(counter.items())) or "없음"

    return [
        f"추가 {len(new_cases)}건",
        "유형별: " + fmt(stats["styles"]),
        "카테고리별: " + fmt(Counter(c["category"] for c in new_cases)),
        "split별: " + fmt(Counter(c["split"] for c in new_cases)),
        f"고쳐 쓴 {stats['n_edited']}건, ng {stats['n_ng']}건",
        f"씨앗당 분포: 0건 {dist[0]}씨앗, 1건 {dist[1]}씨앗, 2건 {dist[2]}씨앗",
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_COMMANDS = (
    "export_seed_review",
    "check_seed_review",
    "export_input",
    "import_candidates",
    "export_precheck_input",
    "set_precheck",
    "export_review",
    "apply_review",
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RAG 평가 질문 증강 도구(LLM·네트워크 호출 없음). 자세한 절차는 모듈 docstring 참고.",
        allow_abbrev=False,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export-seed-review", action="store_true", help="씨앗 검수 CSV를 내보냅니다.")
    group.add_argument("--check-seed-review", type=Path, metavar="CSV", help="씨앗 검수 CSV를 검사합니다.")
    group.add_argument("--export-input", action="store_true", help="생성 입력(jsonl)과 프롬프트를 묶음별로 내보냅니다.")
    group.add_argument("--import-candidates", nargs="+", type=Path, metavar="FILE", help="생성 결과를 가져와 필터합니다.")
    group.add_argument("--export-precheck-input", type=Path, metavar="CANDIDATES", help="1차 판정 입력을 내보냅니다.")
    group.add_argument("--set-precheck", type=Path, metavar="VERDICTS", help="1차 판정을 후보 파일에 기록합니다.")
    group.add_argument("--export-review", type=Path, metavar="CANDIDATES", help="증강 검수 CSV를 내보냅니다.")
    group.add_argument("--apply-review", type=Path, metavar="CSV", help="검수 결과를 케이스 파일에 반영합니다.")
    parser.add_argument("--manifest", type=Path, default=STRUCT_MANIFEST, help="문서 manifest 경로.")
    parser.add_argument("--cases", type=Path, default=STRUCT_CASES, help="케이스 jsonl 경로.")
    parser.add_argument("--out", type=Path, default=None, help="출력 경로(기본: data/eval/ 아래 타임스탬프 이름).")
    parser.add_argument("--candidates", type=Path, default=None, help="후보 jsonl 경로(--set-precheck, --apply-review).")
    parser.add_argument("--generator", default=None, help="생성 주체 이름(--import-candidates 필수).")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="--export-input 묶음 크기(기본 24).")
    parser.add_argument("--only-missing", type=Path, default=None, metavar="CANDIDATES", help="--export-input: 통과 후보가 모자란 유형만.")
    parser.add_argument("--merge", type=Path, default=None, metavar="CANDIDATES", help="--import-candidates: 기존 후보 파일과 합칩니다.")
    return parser


def _command_of(args: argparse.Namespace) -> str:
    return next(name for name in _COMMANDS if getattr(args, name))


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace, command: str) -> None:
    if command == "import_candidates" and not args.generator:
        parser.error("--import-candidates에는 --generator가 필요합니다.")
    if command in ("set_precheck", "apply_review") and args.candidates is None:
        parser.error(f"--{command.replace('_', '-')}에는 --candidates가 필요합니다.")
    if args.only_missing is not None and command != "export_input":
        parser.error("--only-missing은 --export-input과 함께만 쓸 수 있습니다.")
    if args.merge is not None and command != "import_candidates":
        parser.error("--merge는 --import-candidates와 함께만 쓸 수 있습니다.")
    if args.generator and command != "import_candidates":
        parser.error("--generator는 --import-candidates와 함께만 쓸 수 있습니다.")
    if args.batch_size < 1:
        parser.error("--batch-size는 1 이상이어야 합니다.")


def _load_dataset(args: argparse.Namespace, with_texts: bool):
    entries = load_manifest(args.manifest)
    cases = load_cases(args.cases)
    seeds = seeds_of(cases)
    if not seeds:
        raise AugmentError(f"{args.cases}: origin이 seed인 케이스가 없습니다.")
    texts = source_texts(entries) if with_texts else {}
    return entries, cases, seeds, texts


def _run_export_seed_review(args) -> int:
    entries, _, seeds, texts = _load_dataset(args, True)
    rows = build_seed_review_rows(seeds, entries, texts)
    out = args.out or _default_path("rag-seed-review", ".csv")
    write_csv(out, SEED_REVIEW_COLUMNS, rows)
    guide = out.with_suffix(".guide.txt")
    _write_text(guide, SEED_REVIEW_GUIDE)
    print(f"{out} ({len(rows)}행)")
    print(f"{guide}")
    return 0


def _run_check_seed_review(args) -> int:
    _, _, seeds, _ = _load_dataset(args, False)
    rows = read_csv(args.check_seed_review, ("seed_id", "question", "verdict"))
    result = check_seed_review_rows(rows, seeds)
    if result.errors:
        for message in result.errors:
            print(f"오류: {message}", file=sys.stderr)
        return 1
    print(f"ok {result.n_ok}건, ng {result.n_ng}건")
    for row in result.ng_rows or []:
        print(f"ng {row['seed_id']}: {row.get('comment', '')}")
    for row in result.edited_rows or []:
        print(f"question-edited {row['seed_id']}: {row['question'].strip()}")
    return 0


def _run_export_input(args) -> int:
    _, _, seeds, _ = _load_dataset(args, False)
    if args.only_missing is not None:
        records = missing_input_records(seeds, load_candidates(args.only_missing, seeds))
        if not records:
            print("다시 생성할 항목이 없습니다. 파일을 만들지 않았습니다.")
            return 0
    else:
        records = input_records(seeds)
    if args.out:
        prefix = args.out.parent / args.out.stem
    else:
        prefix = DEFAULT_OUT_DIR / f"rag-augment-input-{_timestamp()}"
    for n, batch in enumerate(batched(records, args.batch_size), start=1):
        data_path = Path(f"{prefix}-b{n}.jsonl")
        prompt_path = Path(f"{prefix}-b{n}.prompt.txt")
        _write_text(data_path, _jsonl_text(batch))
        _write_text(prompt_path, build_generation_prompt(batch))
        print(f"{data_path} ({len(batch)}건)")
        print(f"{prompt_path}")
    return 0


def _run_import_candidates(args) -> int:
    _, _, seeds, _ = _load_dataset(args, False)
    items = read_jsonl_records(args.import_candidates, ("seed_id", "style", "question"))
    existing = load_candidates(args.merge, seeds) if args.merge is not None else []
    merged, created = merge_candidates(seeds, items, args.generator, existing)
    out = args.out or _default_path("rag-augment-candidates", ".jsonl")
    _write_text(out, _jsonl_text(merged))
    print(f"{out} (후보 {len(merged)}건)")
    for line in import_summary(seeds, created, merged):
        print(line)
    return 0


def _run_export_precheck_input(args) -> int:
    _, _, seeds, _ = _load_dataset(args, False)
    records = precheck_input_records(seeds, load_candidates(args.export_precheck_input, seeds))
    out = args.out or _default_path("rag-augment-precheck", ".jsonl")
    prompt = out.with_suffix(".prompt.txt")
    _write_text(out, _jsonl_text(records))
    _write_text(prompt, build_precheck_prompt(records))
    print(f"{out} ({len(records)}건)")
    print(f"{prompt}")
    return 0


def _run_set_precheck(args) -> int:
    _, _, seeds, _ = _load_dataset(args, False)
    candidates = load_candidates(args.candidates, seeds)
    items = read_jsonl_records([args.set_precheck], ("seed_id", "style", "verdict", "reason"))
    updated, lines = apply_precheck(candidates, items)
    out = args.out or args.candidates
    _write_text(out, _jsonl_text(updated))
    print(f"{out}")
    for line in lines:
        print(line)
    return 0


def _run_export_review(args) -> int:
    entries, _, seeds, texts = _load_dataset(args, True)
    rows = build_review_rows(seeds, load_candidates(args.export_review, seeds), entries, texts)
    out = args.out or _default_path("rag-augment-review", ".csv")
    write_csv(out, AUGMENT_REVIEW_COLUMNS, rows)
    guide = out.with_suffix(".guide.txt")
    _write_text(guide, AUGMENT_REVIEW_GUIDE)
    print(f"{out} ({len(rows)}행)")
    print(f"{guide}")
    return 0


def _run_apply_review(args) -> int:
    _, cases, seeds, _ = _load_dataset(args, False)
    candidates = load_candidates(args.candidates, seeds)
    rows = read_csv(args.apply_review, ("seed_id", "style", "seed_question", "candidate", "verdict"))
    new_cases, stats = plan_apply(seeds, cases, candidates, rows)
    out = args.out or args.cases
    write_applied_cases(args.cases, out, new_cases)
    print(f"{out}")
    for line in apply_summary(seeds, new_cases, stats):
        print(line)
    return 0


_RUNNERS = {
    "export_seed_review": _run_export_seed_review,
    "check_seed_review": _run_check_seed_review,
    "export_input": _run_export_input,
    "import_candidates": _run_import_candidates,
    "export_precheck_input": _run_export_precheck_input,
    "set_precheck": _run_set_precheck,
    "export_review": _run_export_review,
    "apply_review": _run_apply_review,
}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = _command_of(args)
    _validate_args(parser, args, command)
    try:
        return _RUNNERS[command](args)
    except (AugmentError, ValueError, OSError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
