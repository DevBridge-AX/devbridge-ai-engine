"""
평가 스크립트용 오프라인 언어 모델 출력 재생 도우미 (네트워크 호출 없음).

질의 변환과 답변 생성을 API 대신 미리 만들어 둔 모델 출력 파일에서 읽어 오기 위한 순수 함수와 컨텍스트 매니저입니다.
실제 파이프라인 코드(query_transform.transform, chat_pipeline.run, grounding.assess)는 바꾸지 않고
공급자 호출 함수만 파일 조회로 대체합니다.

패치 지점(모두 호출 시점에 속성을 다시 읽는 위치)
- 질의 변환: app.core.rag.query_transform.call_with_model (transform이 모듈 전역으로 호출)
- 메인 답변 스트림: app.core.llm.provider.call_main_stream (chat_pipeline.llm이 provider 모듈이며 호출 시점에 속성을 읽음)
- 그라운딩 판정: app.core.llm.provider.call_grounding (grounding.llm이 같은 provider 모듈)
  판정 호출이 예외를 던지면 grounding.assess가 유사도 fallback(fallback_reason="llm_error")으로 처리합니다.
  유사도 임계치 검사는 판정 호출 앞에서 실제로 수행됩니다.

파일 형식(JSONL, 한 줄에 객체 하나, 빈 줄은 무시)
- 질의 변환: {"mode": "multi_query"|"hyde", "question": "...", "raw": "모델 출력 원문", "model": "라벨", "id": "(선택)"}
- 답변: {"key": "프롬프트 키", "answer": "...", "model": "라벨"}
"""

import contextlib
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

PENDING_TEXT = "[[PENDING]]"
EXPORT_MODEL = "offline-export"
JUDGE_DISABLED_MESSAGE = "offline: grounding judge disabled"
_TRANSFORM_MODES = ("multi_query", "hyde")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[tuple[int, dict]]:
    """빈 줄을 건너뛰고 (줄 번호, 객체)를 돌려줍니다. JSON이 아니거나 객체가 아니면 줄 번호와 함께 ValueError."""
    rows: list[tuple[int, dict]] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: JSON으로 읽을 수 없습니다 ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{number}: JSON 객체가 아닙니다")
        rows.append((number, obj))
    return rows


def _require_str(path: Path, number: int, obj: dict, field_name: str) -> str:
    value = obj.get(field_name)
    if not isinstance(value, str):
        raise ValueError(f"{path}:{number}: '{field_name}' 문자열 필드가 필요합니다")
    return value


# ---------------------------------------------------------------------------
# 질의 변환 재생
# ---------------------------------------------------------------------------


def load_transform_file(path: Path, mode: str) -> dict[str, tuple[str, str]]:
    """질의 변환 출력 파일에서 mode에 해당하는 줄만 읽어 {질문: (raw, model)}로 돌려줍니다.

    같은 mode에서 질문이 중복되면 ValueError. 형식이 잘못된 줄은 줄 번호를 담은 ValueError.
    """
    table: dict[str, tuple[str, str]] = {}
    for number, obj in _read_jsonl(path):
        line_mode = _require_str(path, number, obj, "mode")
        if line_mode not in _TRANSFORM_MODES:
            raise ValueError(f"{path}:{number}: mode는 {' 또는 '.join(_TRANSFORM_MODES)}이어야 합니다 ({line_mode!r})")
        question = _require_str(path, number, obj, "question")
        raw = _require_str(path, number, obj, "raw")
        model = _require_str(path, number, obj, "model")
        if line_mode != mode:
            continue
        if question in table:
            raise ValueError(f"{path}:{number}: mode={mode}에서 질문이 중복됩니다 ({question!r})")
        table[question] = (raw, model)
    return table


@dataclass
class ReplayStats:
    """재생 조회 통계. models는 실제로 조회에 성공한 항목의 모델 라벨입니다."""

    sha256: str
    hits: int = 0
    misses: int = 0
    models: set[str] = field(default_factory=set)

    @property
    def sorted_models(self) -> list[str]:
        return sorted(self.models)


@contextlib.contextmanager
def patch_query_transform_from_file(path: Path) -> Iterator[ReplayStats]:
    """query_transform.call_with_model을 파일 조회로 바꿉니다. 종료 시 원래 함수로 되돌립니다.

    설정의 query_transform_mode는 호출 시점에 읽으며, 파일에 없는 질문은 LookupError를 던져
    transform()의 fail-open 경로(stage="fallback:LookupError")가 처리하게 합니다.
    """
    from app.config import get_settings
    from app.core.llm.provider import LLMUsage
    from app.core.rag import query_transform

    tables = {mode: load_transform_file(path, mode) for mode in _TRANSFORM_MODES}
    stats = ReplayStats(sha256=file_sha256(path))
    original = query_transform.call_with_model

    async def replay(model, messages, system_prompt, **kwargs):
        mode = get_settings().query_transform_mode
        question = messages[-1]["content"]
        entry = tables.get(mode, {}).get(question)
        if entry is None:
            stats.misses += 1
            raise LookupError(f"no offline query transform for mode={mode} question={question!r}")
        raw, label = entry
        stats.hits += 1
        stats.models.add(label)
        return raw, LLMUsage(model=label, prompt_tokens=0, completion_tokens=0)

    query_transform.call_with_model = replay
    try:
        yield stats
    finally:
        query_transform.call_with_model = original


# ---------------------------------------------------------------------------
# 답변 내보내기 / 재생
# ---------------------------------------------------------------------------


def prompt_key(system_prompt: str, messages: list[dict]) -> str:
    """시스템 프롬프트와 메시지를 정규 JSON으로 직렬화한 sha256 hex."""
    canonical = json.dumps({"system": system_prompt, "messages": messages}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_answers_file(path: Path) -> dict[str, tuple[str, str]]:
    """답변 파일을 {key: (answer, model)}로 읽습니다. 키가 중복되면 ValueError."""
    table: dict[str, tuple[str, str]] = {}
    for number, obj in _read_jsonl(path):
        key = _require_str(path, number, obj, "key")
        answer = _require_str(path, number, obj, "answer")
        model = _require_str(path, number, obj, "model")
        if key in table:
            raise ValueError(f"{path}:{number}: 키가 중복됩니다 ({key})")
        table[key] = (answer, model)
    return table


@dataclass
class PromptExport:
    """내보내기 중 메인 LLM 호출 인자를 기록한 목록."""

    records: list[dict] = field(default_factory=list)


@contextlib.contextmanager
def _patch_provider(**replacements) -> Iterator[None]:
    from app.core.llm import provider

    originals = {name: getattr(provider, name) for name in replacements}
    try:
        for name, func in replacements.items():
            setattr(provider, name, func)
        yield
    finally:
        for name, func in originals.items():
            setattr(provider, name, func)


async def _disabled_grounding(prompt, *, system_prompt=None):
    raise RuntimeError(JUDGE_DISABLED_MESSAGE)


@contextlib.contextmanager
def export_prompts_patch() -> Iterator[PromptExport]:
    """call_main_stream이 호출될 때 프롬프트를 기록하고 자리표시 텍스트만 내보냅니다. 그라운딩 판정은 끕니다."""
    from app.core.llm.provider import LLMUsage

    export = PromptExport()

    async def record_stream(messages, system_prompt, max_tokens=4096):
        export.records.append(
            {
                "key": prompt_key(system_prompt, messages),
                "system_prompt": system_prompt,
                "messages": messages,
                "max_tokens": max_tokens,
            }
        )
        yield PENDING_TEXT, None
        yield None, LLMUsage(model=EXPORT_MODEL, prompt_tokens=0, completion_tokens=0)

    with _patch_provider(call_main_stream=record_stream, call_grounding=_disabled_grounding):
        yield export


@contextlib.contextmanager
def replay_answers_patch(path: Path) -> Iterator[ReplayStats]:
    """call_main_stream을 답변 파일 조회로 바꿉니다. 없는 키는 LookupError. 그라운딩 판정은 끕니다."""
    from app.core.llm.provider import LLMUsage

    table = load_answers_file(path)
    stats = ReplayStats(sha256=file_sha256(path))

    async def replay_stream(messages, system_prompt, max_tokens=4096):
        key = prompt_key(system_prompt, messages)
        entry = table.get(key)
        if entry is None:
            stats.misses += 1
            raise LookupError(f"no offline answer for prompt key {key}")
        answer, label = entry
        stats.hits += 1
        stats.models.add(label)
        yield answer, None
        yield None, LLMUsage(model=label, prompt_tokens=0, completion_tokens=0)

    with _patch_provider(call_main_stream=replay_stream, call_grounding=_disabled_grounding):
        yield stats
