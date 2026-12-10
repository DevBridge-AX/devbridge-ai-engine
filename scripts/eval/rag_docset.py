"""
RAG 품질 검증 문서 셋(X2) 로더/시딩 모듈.

- 문서 셋: scripts/eval/datasets/rag_docset/ (manifest.json + 40개 가상 마크다운 문서)
- 질의 케이스: scripts/eval/datasets/rag_cases.jsonl
- load_manifest / load_cases / doc_allowed / access_filter_for / normalize_ws / source_texts / validate_substrings 는 순수 함수(API 호출 없음)이며
  tests/test_rag_docset.py가 오프라인으로 검증합니다.
- seed_docset_async 는 실제 임베딩 API를 호출하므로 RUN_LIVE_LLM=1 게이트 뒤에서만 호출하세요.
"""

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.rag.retriever import AccessFilter

_DATASET_DIR = Path(__file__).resolve().parent / "datasets"
DOCSET_DIR = _DATASET_DIR / "rag_docset"
DEFAULT_MANIFEST = DOCSET_DIR / "manifest.json"
DEFAULT_CASES = _DATASET_DIR / "rag_cases.jsonl"

VALID_CATEGORIES = (
    "single_doc",
    "cross_doc",
    "distractor",
    "acl_task",
    "acl_restricted",
    "out_of_corpus",
    "long_doc_section",
    "table_lookup",
    "code_block",
    "git_commit",
    "plain_text",
)
VALID_ORIGINS = ("seed", "paraphrase")
VALID_SPLITS = ("tune", "holdout")
# 정답 문구 최대 길이(공백 정규화 전 기준)
MAX_SUBSTRING_CHARS = 300
VALID_SENSITIVITY = ("normal", "restricted")


@dataclass(frozen=True)
class DocEntry:
    doc_key: str
    file: str
    title: str
    document_type: str
    task_id: str | None
    sensitivity_level: str
    topic: str
    note: str

    @property
    def path(self) -> Path:
        return DOCSET_DIR / self.file


@dataclass(frozen=True)
class CaseAccess:
    accessible_task_ids: list[str] | None
    can_view_restricted: bool


@dataclass(frozen=True)
class RagCase:
    id: str
    category: str
    question: str
    expected_doc_keys: list[str]
    forbidden_doc_keys: list[str]
    access: CaseAccess
    note: str
    # 정답 청크에만 있는 문구(선택). 검색된 청크 content에 하나라도 포함되면 청크 적중으로 봅니다.
    expected_substrings: list[str] = field(default_factory=list)
    # 튜닝/홀드아웃 구분, 씨앗/증강 구분, 증강 케이스가 가리키는 씨앗 id (모두 선택)
    split: str | None = None
    origin: str | None = None
    seed_id: str | None = None


def normalize_ws(text: str) -> str:
    """연속된 공백(개행·탭 포함)을 공백 하나로 줄이고 앞뒤를 자릅니다."""
    return re.sub(r"\s+", " ", text).strip()


def load_manifest(path: Path = DEFAULT_MANIFEST) -> list[DocEntry]:
    """manifest.json을 읽어 DocEntry 목록으로 반환합니다. 필드 누락/값 오류는 ValueError."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = []
    for i, item in enumerate(raw):
        try:
            entry = DocEntry(
                doc_key=item["doc_key"],
                file=item["file"],
                title=item["title"],
                document_type=item["document_type"],
                task_id=item["task_id"],
                sensitivity_level=item["sensitivity_level"],
                topic=item["topic"],
                note=item.get("note", ""),
            )
        except KeyError as exc:
            raise ValueError(f"{path}[{i}]: 필수 필드 {exc}가 없습니다.") from exc
        if entry.sensitivity_level not in VALID_SENSITIVITY:
            raise ValueError(f"{path}[{i}]: 알 수 없는 sensitivity_level {entry.sensitivity_level!r}")
        entries.append(entry)
    return entries


def load_cases(path: Path = DEFAULT_CASES) -> list[RagCase]:
    """rag_cases.jsonl을 읽어 RagCase 목록으로 반환합니다. 알 수 없는 category/필드 누락은 ValueError."""
    cases = []
    line_of: dict[str, int] = {}
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        try:
            access = item["access"]
            case = RagCase(
                id=item["id"],
                category=item["category"],
                question=item["question"],
                expected_doc_keys=list(item["expected_doc_keys"]),
                forbidden_doc_keys=list(item["forbidden_doc_keys"]),
                access=CaseAccess(
                    accessible_task_ids=access["accessible_task_ids"],
                    can_view_restricted=bool(access["can_view_restricted"]),
                ),
                note=item.get("note", ""),
                expected_substrings=list(item.get("expected_substrings", [])),
                split=item.get("split"),
                origin=item.get("origin"),
                seed_id=item.get("seed_id"),
            )
        except KeyError as exc:
            raise ValueError(f"{path}:{lineno}: 필수 필드 {exc}가 없습니다.") from exc
        if case.category not in VALID_CATEGORIES:
            raise ValueError(
                f"{path}:{lineno}: category는 {VALID_CATEGORIES} 중 하나여야 합니다 (got {case.category!r})."
            )
        if not case.question:
            raise ValueError(f"{path}:{lineno}: question이 비어 있습니다.")
        if case.origin is not None and case.origin not in VALID_ORIGINS:
            raise ValueError(f"{path}:{lineno}: origin은 {VALID_ORIGINS} 중 하나여야 합니다 (got {case.origin!r}).")
        if case.split is not None and case.split not in VALID_SPLITS:
            raise ValueError(f"{path}:{lineno}: split은 {VALID_SPLITS} 중 하나여야 합니다 (got {case.split!r}).")
        if case.origin == "seed" and case.seed_id is not None:
            raise ValueError(f"{path}:{lineno}: origin이 seed인 케이스는 seed_id를 가질 수 없습니다.")
        if case.id in line_of:
            raise ValueError(f"{path}:{lineno}: 중복된 id {case.id!r} (첫 등장 {line_of[case.id]}행).")
        line_of[case.id] = lineno
        cases.append(case)
    _validate_seed_links(cases, path, line_of)
    return cases


def _validate_seed_links(cases: list[RagCase], path: Path, line_of: dict[str, int]) -> None:
    """paraphrase 케이스의 seed_id가 같은 파일의 seed 케이스를 가리키고 split이 같은지 검증합니다(줄 순서 무관)."""
    by_id = {c.id: c for c in cases}
    for case in cases:
        if case.origin != "paraphrase":
            continue
        where = f"{path}:{line_of[case.id]}"
        if not case.seed_id:
            raise ValueError(f"{where}: origin이 paraphrase인 케이스는 seed_id가 필요합니다.")
        seed = by_id.get(case.seed_id)
        if seed is None or seed.origin != "seed":
            raise ValueError(f"{where}: seed_id {case.seed_id!r}가 같은 파일의 seed 케이스가 아닙니다.")
        if case.split != seed.split:
            raise ValueError(
                f"{where}: split {case.split!r}이 씨앗 {seed.id}의 split {seed.split!r}과 다릅니다."
            )


def source_texts(entries: list[DocEntry]) -> dict[str, str]:
    """DocEntry마다 파일 원문을 읽어 doc_key -> 텍스트로 반환합니다."""
    return {e.doc_key: e.path.read_text(encoding="utf-8") for e in entries}


def validate_substrings(cases: list[RagCase], source_texts: dict[str, str]) -> list[str]:
    """정답 문구 규칙 위반을 문자열 목록으로 반환합니다(빈 목록이면 통과).

    - 길이 1자 이상 MAX_SUBSTRING_CHARS 이하
    - 공백 정규화 후 expected_doc_keys 중 한 문서 원문에 포함
    - 공백 정규화 후 expected_doc_keys가 아닌 다른 문서 원문에는 포함되지 않음
    """
    normalized = {key: normalize_ws(text) for key, text in source_texts.items()}
    violations: list[str] = []
    for case in cases:
        for sub in case.expected_substrings:
            label = f"{case.id}: {sub[:40]!r}"
            if not 1 <= len(sub) <= MAX_SUBSTRING_CHARS:
                violations.append(f"{label} 길이 {len(sub)}자 (1~{MAX_SUBSTRING_CHARS}자여야 함)")
                continue
            needle = normalize_ws(sub)
            for key in case.expected_doc_keys:
                if key not in normalized:
                    violations.append(f"{label} 정답 문서 {key}의 원문이 없음")
            if not any(needle in normalized.get(key, "") for key in case.expected_doc_keys):
                violations.append(f"{label} 정답 문서 {case.expected_doc_keys} 어디에도 없음")
            others = [
                key for key, text in normalized.items() if key not in case.expected_doc_keys and needle in text
            ]
            if others:
                violations.append(f"{label} 정답이 아닌 문서에도 있음: {others}")
    return violations


def doc_allowed(entry: DocEntry, access: CaseAccess) -> bool:
    """retriever의 AccessFilter 의미와 동일한 허용 판정.

    - restricted 문서는 can_view_restricted일 때만 허용
    - task_id가 없으면 워크스페이스 공개로 허용
    - accessible_task_ids가 None이면 task 제한 없음, 리스트면 포함된 task만 허용
    """
    if entry.sensitivity_level == "restricted" and not access.can_view_restricted:
        return False
    if entry.task_id is None:
        return True
    if access.accessible_task_ids is None:
        return True
    return entry.task_id in access.accessible_task_ids


def access_filter_for(case: RagCase) -> AccessFilter:
    return AccessFilter(
        accessible_task_ids=case.access.accessible_task_ids,
        can_view_restricted=case.access.can_view_restricted,
    )


async def seed_docset_async(
    tmp_dir: Path, manifest_path: Path = DEFAULT_MANIFEST
) -> tuple[Session, str, dict[str, str]]:
    """tmp_dir 아래 sqlite DB를 만들고 manifest(기본: DEFAULT_MANIFEST)의 문서를 task/민감도 메타와 함께 인덱싱합니다.

    scripts/eval/seed.py::seed_workspace_async 와 같은 방식이며, 문서마다 task_id /
    sensitivity_level을 document_ingestion._run에 전달합니다.

    주의: 이 함수는 임베딩 API를 실제로 호출합니다(비용 발생). 반드시 RUN_LIVE_LLM=1 게이트
    뒤에서만 호출하고, 테스트에서는 호출하지 마세요.

    Returns:
        (db, workspace_id, doc_key -> knowledge_document_id). db는 호출자가 close()합니다.
    """
    from app.db.models import Base, KnowledgeDocument
    from app.pipelines.document_ingestion import _run

    workspace_id = f"live-{uuid.uuid4().hex[:8]}"
    engine = create_engine(f"sqlite:///{tmp_dir}/live.db")
    Base.metadata.create_all(engine)
    db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()

    doc_ids: dict[str, str] = {}
    for entry in load_manifest(manifest_path):
        doc_id = str(uuid.uuid4())
        db.add(
            KnowledgeDocument(
                id=doc_id,
                workspace_id=workspace_id,
                source_id="seed-docset",
                task_id=entry.task_id,
                title=entry.title,
                document_type=entry.document_type,
                analysis_status="PENDING",
            )
        )
        db.commit()
        await _run(
            db,
            workspace_id,
            doc_id,
            str(entry.path),
            "md",
            task_id=entry.task_id,
            sensitivity_level=entry.sensitivity_level,
        )
        doc_ids[entry.doc_key] = doc_id

    return db, workspace_id, doc_ids
