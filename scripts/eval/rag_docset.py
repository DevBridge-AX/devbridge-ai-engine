"""
RAG 품질 검증 문서 셋(X2) 로더/시딩 모듈.

- 문서 셋: scripts/eval/datasets/rag_docset/ (manifest.json + 40개 가상 마크다운 문서)
- 구조·Git 문서 셋(A2): scripts/eval/datasets/rag_docset_struct/ (manifest.json + commits.json), 케이스는 rag_cases_struct.jsonl
  manifest 항목에 source_kind("document"/"git_commit"), ingest_doc_type, commit_hash를 선택적으로 둘 수 있습니다.
  문서 경로는 manifest가 있는 디렉터리 기준이고, git_commit 항목은 manifest 옆 commits.json(CommitData 목록)에서 찾습니다.
- 조직 문서 셋: scripts/eval/datasets/rag_docset_org/ (manifest.json + 8개 팀 가상 문서 120건 + commits.json의 Git 커밋 24건),
  케이스는 rag_cases_org.jsonl(전체 권한), 접근 제어 케이스는 rag_cases_org_acl.jsonl, 정답 문장은 rag_answers_org.jsonl
  (load_answers / validate_answers 로 읽고 검증)
- 질의 케이스: scripts/eval/datasets/rag_cases.jsonl
- load_manifest / load_cases / load_commits / doc_allowed / access_filter_for / normalize_ws / source_texts / validate_substrings /
  preserve_report / dataset_sha256 는 순수 함수(API 호출 없음)이며 tests가 오프라인으로 검증합니다.
- chunk_corpus 는 코퍼스를 시딩과 같은 순서·방식으로 청킹만 합니다(API 호출 없음). structure_report(청크 구조 지표)와
  scripts/eval/rag_bm25_eval.py(BM25 단독 평가)가 이 결과를 씁니다.
- seed_docset_async 는 실제 임베딩 API를 호출하므로 RUN_LIVE_LLM=1 게이트 뒤에서만 호출하세요.
"""

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import effective_chunk_context_mode, get_settings
from app.core.rag.chunker import TEXT_CHUNK_SIZE, chunk_for_ingestion
from app.core.rag.retriever import AccessFilter
from app.core.rag.rule_context import rule_context_for_chunk
from app.schemas.ingestion import CommitData
from scripts.eval import chunk_structure_metrics as csm

_DATASET_DIR = Path(__file__).resolve().parent / "datasets"
DOCSET_DIR = _DATASET_DIR / "rag_docset"
DEFAULT_MANIFEST = DOCSET_DIR / "manifest.json"
DEFAULT_CASES = _DATASET_DIR / "rag_cases.jsonl"
DOCSET_STRUCT_DIR = _DATASET_DIR / "rag_docset_struct"
STRUCT_MANIFEST = DOCSET_STRUCT_DIR / "manifest.json"
STRUCT_CASES = _DATASET_DIR / "rag_cases_struct.jsonl"
DOCSET_ORG_DIR = _DATASET_DIR / "rag_docset_org"
ORG_MANIFEST = DOCSET_ORG_DIR / "manifest.json"
ORG_CASES = _DATASET_DIR / "rag_cases_org.jsonl"
ORG_ACL_CASES = _DATASET_DIR / "rag_cases_org_acl.jsonl"
ORG_ANSWERS = _DATASET_DIR / "rag_answers_org.jsonl"
COMMITS_FILENAME = "commits.json"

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
VALID_SOURCE_KINDS = ("document", "git_commit")
# manifest note의 첫 ':' 앞 접두사로 표시하는 문서 그룹(리포트의 "문서 그룹별" 표용).
DOC_GROUPS = ("long", "mid", "txt", "git", "xlong")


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
    # 아래 필드는 모두 선택이며 기존 manifest는 수정 없이 로드됩니다.
    source_kind: str = "document"
    # 문서 인덱싱 시 파이프라인에 넘길 doc_type(없으면 "md").
    ingest_doc_type: str | None = None
    # git_commit 항목이 commits.json에서 가리키는 커밋.
    commit_hash: str | None = None
    # file 경로의 기준 디렉터리(load_manifest가 manifest가 있는 디렉터리로 채움).
    base_dir: Path = DOCSET_DIR

    @property
    def path(self) -> Path:
        return Path(self.base_dir) / self.file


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


def doc_group_of(entry: DocEntry) -> str | None:
    """entry.note의 첫 ':' 앞 접두사가 DOC_GROUPS에 속하면 그 값을, 아니면 None을 반환합니다."""
    prefix, sep, _ = entry.note.partition(":")
    prefix = prefix.strip()
    return prefix if sep and prefix in DOC_GROUPS else None


def load_manifest(path: Path = DEFAULT_MANIFEST) -> list[DocEntry]:
    """manifest.json을 읽어 DocEntry 목록으로 반환합니다. 필드 누락/값 오류/doc_key 중복은 ValueError.

    문서 파일 경로는 manifest가 있는 디렉터리 기준으로 해석합니다(base_dir).
    git_commit 항목은 file이 없어도 되지만 commit_hash가 필요합니다.
    """
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        source_kind = item.get("source_kind", "document")
        if source_kind not in VALID_SOURCE_KINDS:
            raise ValueError(f"{path}[{i}]: 알 수 없는 source_kind {source_kind!r}")
        try:
            entry = DocEntry(
                doc_key=item["doc_key"],
                file=item["file"] if source_kind == "document" else item.get("file", ""),
                title=item["title"],
                document_type=item["document_type"],
                task_id=item["task_id"],
                sensitivity_level=item["sensitivity_level"],
                topic=item["topic"],
                note=item.get("note", ""),
                source_kind=source_kind,
                ingest_doc_type=item.get("ingest_doc_type"),
                commit_hash=item.get("commit_hash"),
                base_dir=path.parent,
            )
        except KeyError as exc:
            raise ValueError(f"{path}[{i}]: 필수 필드 {exc}가 없습니다.") from exc
        if entry.sensitivity_level not in VALID_SENSITIVITY:
            raise ValueError(f"{path}[{i}]: 알 수 없는 sensitivity_level {entry.sensitivity_level!r}")
        if entry.source_kind == "git_commit" and not entry.commit_hash:
            raise ValueError(f"{path}[{i}]: git_commit 항목은 commit_hash가 필요합니다.")
        if entry.source_kind == "git_commit" and entry.task_id is not None:
            raise ValueError(
                f"{path}[{i}]: git_commit 항목에는 task_id를 줄 수 없습니다. "
                "커밋은 워크스페이스 공용 지식으로 인덱싱되어(task_id=NULL) task를 지정해도 적용되지 않습니다."
            )
        if entry.doc_key in seen:
            raise ValueError(f"{path}[{i}]: 중복된 doc_key {entry.doc_key!r}")
        seen.add(entry.doc_key)
        entries.append(entry)
    return entries


def _load_commits_from_dir(base_dir: Path) -> dict[str, CommitData]:
    commits_path = Path(base_dir) / COMMITS_FILENAME
    if not commits_path.exists():
        return {}
    raw = json.loads(commits_path.read_text(encoding="utf-8"))
    return {c.commit_hash: c for c in (CommitData(**item) for item in raw)}


def load_commits(manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, CommitData]:
    """manifest 옆 commits.json(CommitData dict 배열)을 commit_hash -> CommitData로 반환합니다. 파일이 없으면 빈 dict."""
    return _load_commits_from_dir(Path(manifest_path).parent)


def resolve_commits(entries: list[DocEntry]) -> dict[str, CommitData]:
    """git_commit 항목의 doc_key -> CommitData. commits.json에 없는 해시는 ValueError.

    같은 manifest의 항목은 base_dir이 같으므로 디렉터리마다 commits.json을 한 번만 읽습니다.
    """
    by_dir: dict[Path, dict[str, CommitData]] = {}
    resolved: dict[str, CommitData] = {}
    for entry in entries:
        if entry.source_kind != "git_commit":
            continue
        base = Path(entry.base_dir)
        if base not in by_dir:
            by_dir[base] = _load_commits_from_dir(base)
        commit = by_dir[base].get(entry.commit_hash)
        if commit is None:
            raise ValueError(f"{entry.doc_key}: commit_hash {entry.commit_hash!r}가 {base / COMMITS_FILENAME}에 없습니다.")
        resolved[entry.doc_key] = commit
    return resolved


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
    """실제로 청킹되는 원문을 doc_key -> 텍스트로 반환합니다.

    문서는 파일 원문, git_commit은 git_ingestion._build_commit_text(commit) 결과입니다.
    """
    from app.pipelines.git_ingestion import _build_commit_text

    commits = resolve_commits(entries)
    return {
        e.doc_key: (
            _build_commit_text(commits[e.doc_key])
            if e.source_kind == "git_commit"
            else e.path.read_text(encoding="utf-8")
        )
        for e in entries
    }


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


@dataclass(frozen=True)
class GoldAnswer:
    """씨앗 케이스 하나의 정답 사실 목록과 참조 답변입니다."""

    id: str
    answer_facts: list[str]
    reference_answer: str


def load_answers(path: Path = ORG_ANSWERS) -> dict[str, GoldAnswer]:
    """rag_answers_org.jsonl을 읽어 id -> GoldAnswer로 반환합니다.

    필드 누락, answer_facts/reference_answer가 비어 있음, id 중복은 `경로:줄번호`와 함께 ValueError.
    """
    answers: dict[str, GoldAnswer] = {}
    line_of: dict[str, int] = {}
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        try:
            answer = GoldAnswer(
                id=item["id"],
                answer_facts=list(item["answer_facts"]),
                reference_answer=item["reference_answer"],
            )
        except KeyError as exc:
            raise ValueError(f"{path}:{lineno}: 필수 필드 {exc}가 없습니다.") from exc
        if not answer.answer_facts:
            raise ValueError(f"{path}:{lineno}: answer_facts가 비어 있습니다.")
        if not answer.reference_answer:
            raise ValueError(f"{path}:{lineno}: reference_answer가 비어 있습니다.")
        if answer.id in line_of:
            raise ValueError(f"{path}:{lineno}: 중복된 id {answer.id!r} (첫 등장 {line_of[answer.id]}행).")
        line_of[answer.id] = lineno
        answers[answer.id] = answer
    return answers


def validate_answers(cases: list[RagCase], answers: dict[str, GoldAnswer]) -> list[str]:
    """정답 문장 규칙 위반을 문자열 목록으로 반환합니다(빈 목록이면 통과).

    - origin이 seed이고 expected_doc_keys가 있는 케이스는 모두 정답이 있고, 정답 id는 모두 그런 케이스
    - answer_facts의 각 항목은 케이스 expected_substrings를 공백으로 이은 문자열에 포함
    - 숫자가 든 answer_facts 항목은 질문에 그대로 나오지 않음(질문이 답을 알려 주지 않게 함)
    """
    targets = {c.id: c for c in cases if c.origin == "seed" and c.expected_doc_keys}
    violations: list[str] = []
    for case_id in targets:
        if case_id not in answers:
            violations.append(f"{case_id}: 정답 문장이 없음")
    for answer_id, answer in answers.items():
        case = targets.get(answer_id)
        if case is None:
            violations.append(f"{answer_id}: 정답 문장의 id가 정답 문서가 있는 씨앗 케이스가 아님")
            continue
        joined = " ".join(case.expected_substrings)
        for fact in answer.answer_facts:
            label = f"{answer_id}: {fact[:40]!r}"
            if fact not in joined:
                violations.append(f"{label} expected_substrings에 없음")
            if re.search(r"\d", fact) and fact in case.question:
                violations.append(f"{label} 숫자가 든 사실이 질문에 그대로 있음")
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


def _doc_type_for(entry: DocEntry, force_doc_type: str | None) -> str:
    """문서 인덱싱 doc_type. --force-doc-type > manifest의 ingest_doc_type > "md"."""
    return force_doc_type or entry.ingest_doc_type or "md"


@dataclass(frozen=True)
class CorpusChunk:
    """코퍼스를 운영과 같은 방식으로 청킹한 결과 한 건입니다(API 호출 없이 계산)."""

    doc_key: str
    source_kind: str  # "document" / "git_commit"
    doc_group: str | None  # doc_group_of(entry)
    chunk_index: int  # chunk_metadata["chunk_index"]
    content: str
    char_start: int | None
    char_end: int | None
    # 임베딩에 들어가는 텍스트. Git 청크는 운영과 같은 build_git_embed_inputs(app/pipelines/git_ingestion.py)로 만들고,
    # 문서 청크는 운영과 같이 CHUNK_CONTEXT_MODE=rule이면 "규칙 문맥\n\ncontent", 아니면 content 그대로입니다(llm 문맥은 오프라인 재현 불가).
    embed_input: str
    # 청크 문맥(chunk_metadata["context"]). CHUNKER_VERSION=v2의 Git 청크(첫 청크 제외)와 CHUNK_CONTEXT_MODE=rule의 문서 청크에 값이 있습니다.
    context: str | None = None
    # 청크 메타데이터의 format / chunker_version (v1 청크에는 없어 None).
    fmt: str | None = None
    chunker_version: str | None = None
    # 문서 청크의 섹션 경로(v2만, v1은 None)와 문서 제목(시딩이 KnowledgeDocument.title로 저장하는 entry.title).
    section_path: tuple[str, ...] | None = None
    doc_title: str = ""


def bm25_index_text(chunk: CorpusChunk) -> str:
    """BM25 색인에 쓸 텍스트를 정합니다.

    app/core/rag/bm25_index.py와 같이 CHUNK_CONTEXT_BM25가 켜져 있고 청크 문맥이 있으면
    "문맥\\n원문", 아니면 content만 사용합니다.
    """
    if chunk.context and get_settings().chunk_context_bm25:
        return f"{chunk.context}\n{chunk.content}"
    return chunk.content


def chunk_corpus(
    entries: list[DocEntry],
    force_doc_type: str | None = None,
    texts: dict[str, str] | None = None,
) -> list[CorpusChunk]:
    """시딩과 같은 순서(문서 manifest 순 -> 커밋 manifest 순, 각 소스 안에서는 청크 순서)로 코퍼스를 청킹합니다.

    문서는 _doc_type_for()와 파일 경로로 chunk_for_ingestion(운영 인덱싱과 같은 진입점)을, 커밋은 운영과 같은 git_ingestion.chunk_commit을 호출합니다
    (CHUNKER_VERSION 설정을 따름). texts를 주면 원문을 다시 읽지 않습니다.
    """
    from app.pipelines import git_ingestion

    if texts is None:
        texts = source_texts(entries)
    commits = resolve_commits(entries)
    rule_mode = effective_chunk_context_mode(get_settings()) == "rule"
    corpus: list[CorpusChunk] = []
    for source_kind in ("document", "git_commit"):
        for entry in entries:
            if entry.source_kind != source_kind:
                continue
            if source_kind == "git_commit":
                chunks = git_ingestion.chunk_commit(commits[entry.doc_key], texts[entry.doc_key])
                embed_inputs = git_ingestion.build_git_embed_inputs(chunks)
                doc_contexts: list[str | None] = [None] * len(chunks)
            else:
                chunks = chunk_for_ingestion(
                    texts[entry.doc_key],
                    file_path=str(entry.path),
                    doc_type=_doc_type_for(entry, force_doc_type),
                )
                if rule_mode:
                    # 운영 _run과 같은 규칙 문맥(제목은 시딩이 저장하는 entry.title).
                    doc_contexts = [rule_context_for_chunk(entry.title, c) for c in chunks]
                    embed_inputs = [f"{ctx}\n\n{c.content}" if ctx else c.content for c, ctx in zip(chunks, doc_contexts)]
                else:
                    doc_contexts = [None] * len(chunks)
                    embed_inputs = [chunk.content for chunk in chunks]
            for chunk, embed_input, doc_context in zip(chunks, embed_inputs, doc_contexts):
                meta = chunk.chunk_metadata
                corpus.append(
                    CorpusChunk(
                        doc_key=entry.doc_key,
                        source_kind=source_kind,
                        doc_group=doc_group_of(entry),
                        chunk_index=meta["chunk_index"],
                        content=chunk.content,
                        char_start=meta.get("char_start"),
                        char_end=meta.get("char_end"),
                        embed_input=embed_input,
                        context=doc_context or meta.get("context") or None,
                        fmt=meta.get("format"),
                        chunker_version=meta.get("chunker_version"),
                        section_path=(
                            tuple(meta["section_path"])
                            if source_kind == "document" and meta.get("section_path") is not None
                            else None
                        ),
                        doc_title=entry.title if source_kind == "document" else "",
                    )
                )
    return corpus


def preserve_report(
    entries: list[DocEntry], cases: list[RagCase], force_doc_type: str | None = None
) -> dict:
    """API 없이 청킹만 해서 정답 문구 보존율을 계산합니다.

    문서·커밋 청킹은 chunk_corpus를 따릅니다. 정답 문구가 "보존"되었다는 것은
    정답 문서 중 하나의 청크 하나가 공백 정규화 후 그 문구를 통째로 포함한다는 뜻입니다.
    expected_substrings가 없는 케이스는 집계에서 제외합니다.
    """
    chunks_by_doc: dict[str, list[str]] = {entry.doc_key: [] for entry in entries}
    for chunk in chunk_corpus(entries, force_doc_type):
        chunks_by_doc[chunk.doc_key].append(normalize_ws(chunk.content))
    chunk_counts_by_kind: dict[str, int] = {}
    for entry in entries:
        chunk_counts_by_kind[entry.source_kind] = chunk_counts_by_kind.get(entry.source_kind, 0) + len(
            chunks_by_doc[entry.doc_key]
        )

    case_rows = []
    for case in cases:
        if not case.expected_substrings:
            continue
        flags = []
        for sub in case.expected_substrings:
            needle = normalize_ws(sub)
            flags.append(
                any(needle in chunk for key in case.expected_doc_keys for chunk in chunks_by_doc.get(key, []))
            )
        case_rows.append(
            {
                "id": case.id,
                "category": case.category,
                "split": case.split,
                "preserved": flags,
                "preserved_all": all(flags),
            }
        )

    def rate(rows: list[dict]) -> dict:
        n_sub = sum(len(r["preserved"]) for r in rows)
        n_ok = sum(sum(r["preserved"]) for r in rows)
        n_case_ok = sum(1 for r in rows if r["preserved_all"])
        return {
            "n_cases": len(rows),
            "n_substrings": n_sub,
            "n_preserved": n_ok,
            "substring_rate": n_ok / n_sub if n_sub else None,
            "n_cases_preserved": n_case_ok,
            "case_rate": n_case_ok / len(rows) if rows else None,
        }

    categories = {c: rate([r for r in case_rows if r["category"] == c]) for c in sorted({r["category"] for r in case_rows})}
    split_values = sorted({r["split"] for r in case_rows if r["split"] is not None})
    return {
        "doc_type_mode": f"forced:{force_doc_type}" if force_doc_type else "manifest",
        "chunker_version": get_settings().chunker_version,
        "cases": case_rows,
        "overall": rate(case_rows),
        "categories": categories,
        "splits": {sp: rate([r for r in case_rows if r["split"] == sp]) for sp in split_values},
        "chunk_counts": {
            "by_source_kind": chunk_counts_by_kind,
            "by_doc": {k: len(v) for k, v in chunks_by_doc.items()},
        },
    }


def _format_counts(corpus: list[CorpusChunk]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for chunk in corpus:
        if chunk.source_kind == "document":
            key = chunk.fmt or "v1"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def structure_report(entries: list[DocEntry], force_doc_type: str | None = None) -> dict:
    """API 없이 청크 구조 지표를 계산합니다(형식은 chunk_structure_metrics.render_structure_markdown 참고).

    블록 절단율은 source_kind가 "document"인 문서만, 블록 최대 길이는 TEXT_CHUNK_SIZE로 계산합니다.
    원문 일치율은 문서·Git 모두, Git 문맥 보유율은 임베딩 입력(CorpusChunk.embed_input) 기준으로 계산합니다.
    """
    texts = source_texts(entries)
    commits = resolve_commits(entries)
    corpus = chunk_corpus(entries, force_doc_type, texts=texts)
    by_doc: dict[str, list[CorpusChunk]] = {entry.doc_key: [] for entry in entries}
    for chunk in corpus:
        by_doc[chunk.doc_key].append(chunk)

    docs: list[dict] = []
    cut_blocks: list[dict] = []
    for source_kind in ("document", "git_commit"):
        for entry in entries:
            if entry.source_kind != source_kind:
                continue
            chunks = by_doc[entry.doc_key]
            text = texts[entry.doc_key]
            row: dict = {
                "doc_key": entry.doc_key,
                "source_kind": source_kind,
                "doc_group": doc_group_of(entry),
                "n_chunks": len(chunks),
                "chunk_length": csm.length_stats([len(c.content) for c in chunks]),
                # v2 청크의 오프셋은 입력 원문 기준이라 strip 없이 비교한다(v1은 strip된 텍스트 기준).
                "source_match": csm.source_match_stats(
                    text,
                    [(c.content, c.char_start, c.char_end) for c in chunks],
                    strip=not (
                        source_kind == "document" and chunks and all(c.chunker_version == "v2" for c in chunks)
                    ),
                ),
                "block_cut": None,
                "git_context": None,
            }
            if source_kind == "document":
                row["block_cut"] = csm.block_cut_stats(text.strip(), [c.content for c in chunks], TEXT_CHUNK_SIZE)
                for kind_stats in row["block_cut"].values():
                    cut_blocks += [
                        {"doc_key": entry.doc_key, "doc_group": row["doc_group"], **block}
                        for block in kind_stats["cut_blocks"]
                    ]
            else:
                commit = commits[entry.doc_key]
                message = (commit.message or "").strip()
                first_line = message.splitlines()[0] if message else ""
                spans = csm.commit_file_spans(text, [f.file_path for f in commit.changed_files])
                row["git_context"] = csm.git_context_stats(
                    text,
                    commit.commit_hash,
                    commit.short_hash,
                    first_line,
                    spans,
                    [(c.embed_input, c.content, c.char_start, c.char_end) for c in chunks],
                )
            docs.append(row)

    document_rows = [d for d in docs if d["source_kind"] == "document"]
    git_rows = [d for d in docs if d["source_kind"] == "git_commit"]
    by_group: dict[str, list[dict]] = {}
    for row in document_rows:
        by_group.setdefault(row["doc_group"] or "-", []).append(row["block_cut"])
    group_order = [g for g in (*DOC_GROUPS, "-") if g in by_group]

    chunk_stats = {}
    for kind, rows in (("document", document_rows), ("git_commit", git_rows)):
        if not rows:
            continue
        chunk_stats[kind] = {
            "n_docs": len(rows),
            "n_chunks": sum(r["n_chunks"] for r in rows),
            "chunk_length": csm.length_stats([len(c.content) for c in corpus if c.source_kind == kind]),
            "chunks_per_doc": csm.length_stats([r["n_chunks"] for r in rows]),
        }

    return {
        "doc_type_mode": f"forced:{force_doc_type}" if force_doc_type else "manifest",
        "chunker_version": get_settings().chunker_version,
        "block_max_chars": TEXT_CHUNK_SIZE,
        "block_cut": {
            "overall": csm.merge_block_cut_stats([r["block_cut"] for r in document_rows]),
            "by_group": {g: csm.merge_block_cut_stats(by_group[g]) for g in group_order},
        },
        "source_match": {
            kind: csm.merge_source_match_stats([r["source_match"] for r in rows])
            for kind, rows in (("document", document_rows), ("git_commit", git_rows))
            if rows
        },
        "git_context": csm.merge_git_context_stats([r["git_context"] for r in git_rows]) if git_rows else None,
        "document_context": csm.document_context_stats(
            [(c.embed_input, c.content, c.doc_title, c.section_path) for c in corpus if c.source_kind == "document"]
        )
        if document_rows
        else None,
        "chunks": {"by_source": chunk_stats},
        # 문서 청크의 포맷별 개수(format 메타데이터가 없는 v1 청크는 "v1").
        "format_counts": _format_counts(corpus),
        "docs": docs,
        "cut_blocks": cut_blocks,
    }


def dataset_sha256(manifest_path: Path, cases_path: Path) -> str:
    """manifest, 케이스, manifest가 가리키는 문서 파일, commits.json(있으면)을 고정 순서로 묶은 sha256."""
    manifest_path = Path(manifest_path)
    parts: list[tuple[str, Path]] = [("manifest", manifest_path), ("cases", Path(cases_path))]
    for entry in sorted(load_manifest(manifest_path), key=lambda e: e.doc_key):
        if entry.source_kind == "document":
            parts.append((f"doc:{entry.doc_key}", entry.path))
    commits_path = manifest_path.parent / COMMITS_FILENAME
    if commits_path.exists():
        parts.append(("commits", commits_path))
    digest = hashlib.sha256()
    for label, file_path in parts:
        digest.update(label.encode("utf-8") + b"\0" + file_path.read_bytes() + b"\0")
    return digest.hexdigest()


async def seed_docset_async(
    tmp_dir: Path, manifest_path: Path = DEFAULT_MANIFEST, force_doc_type: str | None = None
) -> tuple[Session, str, dict[str, str]]:
    """tmp_dir 아래 sqlite DB를 만들고 manifest(기본: DEFAULT_MANIFEST)의 문서·커밋을 task/민감도 메타와 함께 인덱싱합니다.

    scripts/eval/seed.py::seed_workspace_async 와 같은 방식이며, 문서마다 task_id /
    sensitivity_level을 document_ingestion._run에 전달합니다. doc_type은
    force_doc_type > entry.ingest_doc_type > "md" 순으로 정합니다.
    git_commit 항목은 공개 경로 git_ingestion.ingest_git_commits()를 한 번 호출해 인덱싱합니다.
    그 동안만 SessionLocal을 tmp sqlite 세션 팩토리로, _lookup_author_id를 None 반환 함수로,
    _is_llm_analysis_enabled를 항상 False로 바꾸고(커밋 분석 LLM 호출 0건, fallback 분석) finally에서 되돌립니다.
    Spring API/실 DB에는 접근하지 않습니다.

    주의: 이 함수는 임베딩 API를 실제로 호출합니다(비용 발생). 반드시 RUN_LIVE_LLM=1 게이트
    뒤에서만 호출하고, 테스트에서는 임베딩을 모킹하세요.

    Returns:
        (db, workspace_id, doc_key -> 소스 id). 문서는 knowledge_document_id, 커밋은 GIT_COMMITS.id(모두 UUID 문자열).
        db는 호출자가 close()합니다.
    """
    from app.db.models import Base, ChunkSourceType, DocumentChunk, GitCommit, KnowledgeDocument
    from app.pipelines import git_ingestion
    from app.pipelines.document_ingestion import _run

    workspace_id = f"live-{uuid.uuid4().hex[:8]}"
    engine = create_engine(f"sqlite:///{tmp_dir}/live.db")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = session_factory()

    entries = load_manifest(manifest_path)
    commits = resolve_commits(entries)

    doc_ids: dict[str, str] = {}
    for entry in entries:
        if entry.source_kind != "document":
            continue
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
            _doc_type_for(entry, force_doc_type),
            task_id=entry.task_id,
            sensitivity_level=entry.sensitivity_level,
        )
        doc_ids[entry.doc_key] = doc_id

    if commits:
        # 문서 인덱싱이 남긴 열린 트랜잭션을 닫아야 sqlite가 Git 인덱싱 세션의 쓰기를 막지 않습니다.
        db.commit()

        async def _no_author(email, settings):
            return None

        originals = {
            name: getattr(git_ingestion, name)
            for name in ("SessionLocal", "_lookup_author_id", "_is_llm_analysis_enabled")
        }
        git_ingestion.SessionLocal = session_factory
        git_ingestion._lookup_author_id = _no_author
        git_ingestion._is_llm_analysis_enabled = lambda settings: False
        try:
            await git_ingestion.ingest_git_commits(workspace_id, "seed-docset-git", list(commits.values()))
        finally:
            for name, value in originals.items():
                setattr(git_ingestion, name, value)

        db.expire_all()
        for doc_key, commit in commits.items():
            row = db.query(GitCommit).filter_by(workspace_id=workspace_id, commit_hash=commit.commit_hash).one_or_none()
            if row is None:
                raise RuntimeError(f"{doc_key}: 커밋 {commit.commit_hash}가 GIT_COMMITS에 인덱싱되지 않았습니다.")
            n_chunks = (
                db.query(DocumentChunk)
                .filter_by(workspace_id=workspace_id, source_type=ChunkSourceType.GIT_COMMIT, source_id=row.id)
                .count()
            )
            if n_chunks == 0:
                raise RuntimeError(f"{doc_key}: 커밋 {commit.commit_hash}의 청크가 0건입니다.")
            doc_ids[doc_key] = row.id

    return db, workspace_id, doc_ids
