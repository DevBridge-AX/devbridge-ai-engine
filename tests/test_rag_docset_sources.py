"""
구조·Git 문서 셋(A2) 확장 테스트: manifest 확장 필드, 커밋 원문, 시딩, 보존율 리포트, CLI 메타.

모든 픽스처는 tmp_path에 만든 작은 셋이며 scripts/eval/datasets 아래 파일에 의존하지 않습니다.
임베딩은 결정적 가짜로 대체하고 LLM/네트워크 호출은 없습니다.
"""

import asyncio
import hashlib
import json
import math

import pytest

from app.config import get_settings
from app.core.embeddings.embedder import EmbedResult
from app.core.rag.chunker import chunk_document
from app.db.vector_store import get_vector_store
from app.pipelines import git_ingestion
from scripts.eval import rag_docset, rag_eval
from scripts.eval.rag_docset import (
    DEFAULT_MANIFEST,
    DOCSET_DIR,
    load_cases,
    load_commits,
    load_manifest,
    preserve_report,
    seed_docset_async,
    source_texts,
)

_DIM = 128
_LONG_SENTENCE = "긴문장" + "가나다라마바사아자차카타파하" * 20  # 공백 없는 긴 한 줄


def _fake_vector(text: str) -> list[float]:
    vec = [0.0] * _DIM
    compact = "".join(text.split())
    grams = [compact[i : i + 2] for i in range(len(compact) - 1)] or [compact or " "]
    for gram in grams:
        vec[int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % _DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


async def _fake_embed_texts(texts, **kwargs):
    return EmbedResult(
        embeddings=[_fake_vector(t) for t in texts],
        embedding_model="fake-embedding",
        embedding_model_version="fake-1",
        total_tokens=0.0,
        provider_tokens=len(texts),
    )


def _patch_embed(monkeypatch) -> None:
    monkeypatch.setattr("app.pipelines.document_ingestion.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("app.pipelines.git_ingestion.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("app.core.rag.retriever.embed_texts", _fake_embed_texts)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch, tmp_path):
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vs-placeholder"))
    monkeypatch.setenv("METRICS_DIR", str(tmp_path / "metrics-placeholder"))
    monkeypatch.delenv("RUN_LIVE_LLM", raising=False)
    get_settings.cache_clear()
    get_vector_store.cache_clear()
    yield
    get_settings.cache_clear()
    get_vector_store.cache_clear()


def _commit(h: str, message: str, files: list[tuple[str, str]]) -> dict:
    return {
        "commit_hash": h,
        "short_hash": h[:7],
        "author_name": "tester",
        "author_email": "tester@example.com",
        "message": message,
        "committed_at": "2026-01-02T03:04:05+00:00",
        "branch_name": "main",
        "changed_files": [
            {
                "file_path": path,
                "change_type": "MODIFIED",
                "additions": 1,
                "deletions": 0,
                "patch": patch,
                "diff_summary": f"{path} 변경",
            }
            for path, patch in files
        ],
    }


def _entry(doc_key: str, **extra) -> dict:
    return {
        "doc_key": doc_key,
        "file": extra.pop("file", f"{doc_key}.md"),
        "title": doc_key,
        "document_type": "DESIGN",
        "task_id": None,
        "sensitivity_level": "normal",
        "topic": "t",
        **extra,
    }


@pytest.fixture
def tiny_set(tmp_path):
    """문서 2건(.md SPEC, .txt) + 커밋 2건(1건은 다중 파일)으로 이루어진 작은 셋."""
    root = tmp_path / "set"
    root.mkdir()
    (root / "spec.md").write_text(
        "# 결제 명세\n\n환불 한도는 하루 오십만 원이며 초과 시 수동 승인이 필요하다.\n", encoding="utf-8"
    )
    (root / "memo.txt").write_text("회의록. 배포 일정은 금요일 오후 네 시로 확정했다.\n", encoding="utf-8")
    commits = [
        _commit(
            "a" * 40,
            "fix: 재시도 횟수 상향",
            [("src/retry.py", "@@ -1 +1 @@\n-MAX_RETRY = 3\n+MAX_RETRY = 7  # 재시도 일곱 번")],
        ),
        _commit(
            "b" * 40,
            "feat: 캐시 만료 정책 추가",
            [
                ("src/cache.py", "@@ -1 +1 @@\n+TTL_SECONDS = 900"),
                ("src/config.py", "@@ -2 +2 @@\n+CACHE_BACKEND = 'memory'"),
            ],
        ),
    ]
    (root / "commits.json").write_text(json.dumps(commits, ensure_ascii=False), encoding="utf-8")
    manifest = [
        _entry("spec", file="spec.md", ingest_doc_type="SPEC"),
        _entry("memo", file="memo.txt", document_type="ETC"),
        _entry("c-retry", source_kind="git_commit", commit_hash="a" * 40),
        _entry("c-cache", source_kind="git_commit", commit_hash="b" * 40),
    ]
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    cases = [
        {
            "id": "d1", "category": "single_doc", "question": "환불 한도는?",
            "expected_doc_keys": ["spec"], "forbidden_doc_keys": [],
            "access": {"accessible_task_ids": None, "can_view_restricted": True},
            "expected_substrings": ["환불 한도는 하루 오십만 원"], "split": "tune", "origin": "seed",
        },
        {
            "id": "g1", "category": "git_commit", "question": "재시도 횟수는 몇으로 바뀌었나?",
            "expected_doc_keys": ["c-retry"], "forbidden_doc_keys": ["c-cache"],
            "access": {"accessible_task_ids": None, "can_view_restricted": True},
            "expected_substrings": ["MAX_RETRY = 7"], "split": "holdout", "origin": "seed",
        },
    ]
    (root / "cases.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8"
    )
    return root


# ---------------------------------------------------------------------------
# manifest / commits
# ---------------------------------------------------------------------------


def test_default_manifest_new_fields_default():
    entries = load_manifest(DEFAULT_MANIFEST)
    assert all(e.source_kind == "document" for e in entries)
    assert all(e.ingest_doc_type is None and e.commit_hash is None for e in entries)
    assert all(e.base_dir == DOCSET_DIR for e in entries)
    assert load_commits(DEFAULT_MANIFEST) == {}


def test_path_resolves_against_manifest_dir(tiny_set):
    entries = {e.doc_key: e for e in load_manifest(tiny_set / "manifest.json")}
    assert entries["spec"].path == tiny_set / "spec.md"
    assert entries["spec"].ingest_doc_type == "SPEC"
    assert entries["c-retry"].source_kind == "git_commit"
    assert entries["c-retry"].commit_hash == "a" * 40


def test_manifest_validation_errors(tmp_path):
    def write(items):
        p = tmp_path / "m.json"
        p.write_text(json.dumps(items), encoding="utf-8")
        return p

    with pytest.raises(ValueError, match="source_kind"):
        load_manifest(write([_entry("x", source_kind="wiki")]))
    with pytest.raises(ValueError, match="commit_hash"):
        load_manifest(write([_entry("x", source_kind="git_commit")]))
    with pytest.raises(ValueError, match="중복"):
        load_manifest(write([_entry("x"), _entry("x", file="other.md")]))


def test_load_commits_and_missing_hash(tiny_set, tmp_path):
    commits = load_commits(tiny_set / "manifest.json")
    assert set(commits) == {"a" * 40, "b" * 40}
    assert len(commits["b" * 40].changed_files) == 2

    # commits.json이 없으면 빈 dict, git 항목이 가리키는 해시가 없으면 원문 단계에서 ValueError
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "manifest.json").write_text(
        json.dumps([_entry("c", source_kind="git_commit", commit_hash="z" * 40)]), encoding="utf-8"
    )
    assert load_commits(empty / "manifest.json") == {}
    with pytest.raises(ValueError, match="z" * 10):
        source_texts(load_manifest(empty / "manifest.json"))


def test_source_texts_git_entry_equals_commit_text(tiny_set):
    entries = load_manifest(tiny_set / "manifest.json")
    texts = source_texts(entries)
    commits = load_commits(tiny_set / "manifest.json")
    assert texts["c-cache"] == git_ingestion._build_commit_text(commits["b" * 40])
    assert "TTL_SECONDS = 900" in texts["c-cache"] and "CACHE_BACKEND" in texts["c-cache"]
    assert texts["spec"] == (tiny_set / "spec.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 시딩
# ---------------------------------------------------------------------------


def _seed(tiny_set, tmp_path, **kwargs):
    return asyncio.run(seed_docset_async(tmp_path / "work", tiny_set / "manifest.json", **kwargs))


def test_seed_docset_documents_and_commits(monkeypatch, tiny_set, tmp_path):
    from app.db.models import ChunkSourceType, DocumentChunk

    (tmp_path / "work").mkdir()
    _patch_embed(monkeypatch)
    before = {n: getattr(git_ingestion, n) for n in ("SessionLocal", "_lookup_author_id", "_is_llm_analysis_enabled")}

    async def boom(*args, **kwargs):
        raise AssertionError("커밋 분석 LLM이 호출되면 안 됩니다.")

    monkeypatch.setattr(git_ingestion, "_llm_analyze_commit", boom)
    # 설정이 llm 모드여도 시딩 중에는 LLM 경로가 열리지 않아야 합니다.
    monkeypatch.setenv("AI_ANALYSIS_MODE", "llm")
    monkeypatch.setenv("GMS_API_KEY", "dummy")
    get_settings.cache_clear()

    db, workspace_id, doc_ids = _seed(tiny_set, tmp_path)
    try:
        assert set(doc_ids) == {"spec", "memo", "c-retry", "c-cache"}
        assert len(set(doc_ids.values())) == 4
        for n, original in before.items():
            assert getattr(git_ingestion, n) is original
        git_chunks = db.query(DocumentChunk).filter_by(
            workspace_id=workspace_id, source_type=ChunkSourceType.GIT_COMMIT
        )
        assert {c.source_id for c in git_chunks} == {doc_ids["c-retry"], doc_ids["c-cache"]}
        doc_chunks = db.query(DocumentChunk).filter_by(workspace_id=workspace_id, source_type=ChunkSourceType.DOCUMENT)
        assert {c.source_id for c in doc_chunks} == {doc_ids["spec"], doc_ids["memo"]}
    finally:
        db.close()


@pytest.mark.parametrize(
    "force, expected",
    [(None, {"spec": "SPEC", "memo": "md"}), ("md", {"spec": "md", "memo": "md"}), ("DESIGN", {"spec": "DESIGN", "memo": "DESIGN"})],
)
def test_seed_force_doc_type_reaches_pipeline(monkeypatch, tiny_set, tmp_path, force, expected):
    from app.pipelines import document_ingestion

    (tmp_path / "work").mkdir()
    _patch_embed(monkeypatch)
    seen: list[str] = []
    real = document_ingestion.chunk_for_ingestion

    def spy(text, *, file_path=None, doc_type="text", chunker_version=None):
        seen.append(doc_type)
        return real(text, file_path=file_path, doc_type=doc_type, chunker_version=chunker_version)

    monkeypatch.setattr(document_ingestion, "chunk_for_ingestion", spy)
    db, _, _ = _seed(tiny_set, tmp_path, force_doc_type=force)
    db.close()
    assert seen == [expected["spec"], expected["memo"]]


# ---------------------------------------------------------------------------
# preserve_report
# ---------------------------------------------------------------------------


def test_preserve_report_whole_and_straddling(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    words = " ".join(f"단어{i:04d}" for i in range(1200))
    (root / "long.txt").write_text(words, encoding="utf-8")
    (root / "short.txt").write_text("짧은 문서의 핵심 문구는 여기 있다.", encoding="utf-8")
    chunks = chunk_document(words, "text")
    assert len(chunks) >= 2
    end0 = chunks[0].chunk_metadata["char_end"]
    straddle = words[end0 - 260 : end0 + 60]  # 겹침(200자)보다 길게 걸쳐 어느 단일 청크에도 들어가지 않음
    assert not any(straddle in c.content for c in chunks)
    (root / "manifest.json").write_text(
        json.dumps([_entry("long", file="long.txt"), _entry("short", file="short.txt")]), encoding="utf-8"
    )
    base = {"question": "q", "forbidden_doc_keys": [], "access": {"accessible_task_ids": None, "can_view_restricted": True}}
    cases = [
        {**base, "id": "ok", "category": "plain_text", "expected_doc_keys": ["short"],
         "expected_substrings": ["핵심 문구는 여기"], "split": "tune"},
        {**base, "id": "bad", "category": "long_doc_section", "expected_doc_keys": ["long"],
         "expected_substrings": [straddle, "단어0000 단어0001"], "split": "holdout"},
        {**base, "id": "none", "category": "out_of_corpus", "expected_doc_keys": [], "expected_substrings": []},
    ]
    (root / "cases.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")

    report = preserve_report(load_manifest(root / "manifest.json"), load_cases(root / "cases.jsonl"))
    by_id = {c["id"]: c for c in report["cases"]}
    assert set(by_id) == {"ok", "bad"}  # 정답 문구 없는 케이스는 제외
    assert by_id["ok"]["preserved"] == [True] and by_id["ok"]["preserved_all"]
    assert by_id["bad"]["preserved"] == [False, True] and not by_id["bad"]["preserved_all"]
    assert report["overall"]["substring_rate"] == pytest.approx(2 / 3)
    assert report["overall"]["case_rate"] == pytest.approx(1 / 2)
    assert report["categories"]["plain_text"]["substring_rate"] == 1.0
    assert report["categories"]["long_doc_section"]["substring_rate"] == 0.5
    assert report["categories"]["long_doc_section"]["case_rate"] == 0.0
    assert report["splits"]["holdout"]["n_substrings"] == 2
    assert report["chunk_counts"]["by_source_kind"] == {"document": report["chunk_counts"]["by_doc"]["long"] + 1}
    assert report["doc_type_mode"] == "manifest"


def test_preserve_report_git_and_forced_doc_type(tiny_set):
    entries = load_manifest(tiny_set / "manifest.json")
    cases = load_cases(tiny_set / "cases.jsonl")
    report = preserve_report(entries, cases, force_doc_type="md")
    assert report["doc_type_mode"] == "forced:md"
    assert report["overall"]["substring_rate"] == 1.0
    kinds = report["chunk_counts"]["by_source_kind"]
    assert set(kinds) == {"document", "git_commit"} and kinds["git_commit"] >= 2


def test_cli_preserve_report_without_live_gate(tiny_set, capsys):
    argv = [
        "--preserve-report", "--manifest", str(tiny_set / "manifest.json"),
        "--cases", str(tiny_set / "cases.jsonl"), "--force-doc-type", "md",
    ]
    assert rag_eval.main(argv) == 0
    out = capsys.readouterr().out
    assert "forced:md" in out and "| overall |" in out
    assert "category:git_commit" in out and "split:holdout" in out
    assert "보존되지 않은 케이스 (0건): 없음" in out


# ---------------------------------------------------------------------------
# --live 경로 + 메타
# ---------------------------------------------------------------------------


def test_main_live_with_git_case_writes_meta_and_cache_header(monkeypatch, tiny_set, tmp_path, capsys):
    _patch_embed(monkeypatch)
    monkeypatch.setattr(rag_eval, "_live_enabled", lambda: True)
    out = tmp_path / "out" / "rag.jsonl"
    argv = [
        "--live", "--manifest", str(tiny_set / "manifest.json"), "--cases", str(tiny_set / "cases.jsonl"),
        "--out", str(out), "--force-doc-type", "md",
    ]
    assert rag_eval.main(argv) == 0
    capsys.readouterr()

    records = {r["id"]: r for r in rag_eval.load_cache(out)}
    assert set(records) == {"d1", "g1"}
    keys = {i["doc_key"] for r in records.values() for i in r["retrieved"]}
    assert keys <= {"spec", "memo", "c-retry", "c-cache"}
    git_rec = records["g1"]
    assert any(i["doc_key"] == "c-retry" and i["substring_hit"] and i["substring_hits"] == [0] for i in git_rec["retrieved"])
    assert "doc_type_mode" not in git_rec and "dataset_sha256" not in git_rec  # 레코드 형태 불변

    meta = json.loads((out.parent / "rag.meta.json").read_text(encoding="utf-8"))
    assert {"doc_type_mode", "manifest", "cases", "dataset_sha256", "git_sha", "top_k", "rerank", "created_at", "seeding"} <= meta.keys()
    assert meta["doc_type_mode"] == "forced:md"
    assert meta["rerank"] is False and meta["top_k"] == 5
    assert len(meta["dataset_sha256"]) == 64
    chunks = meta["seeding"]["chunks_by_source_type"]
    assert chunks["document"] >= 2 and chunks["git_commit"] >= 2
    # 가짜 임베딩이 문서 파이프라인(ingestion)·Git 파이프라인(git_ingestion) 모두 provider_tokens를 돌려줌
    assert isinstance(meta["seeding"]["embedding_provider_tokens"], int)

    assert rag_eval.main(["--from-cache", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "doc_type_mode=forced:md" in printed and "임베딩 토큰=" in printed

    # 메타 파일이 없으면 헤더 없이 기존 출력만
    (out.parent / "rag.meta.json").unlink()
    assert rag_eval.main(["--from-cache", str(out)]) == 0
    assert "doc_type_mode" not in capsys.readouterr().out


def test_dataset_sha256_changes_with_content(tiny_set):
    manifest, cases = tiny_set / "manifest.json", tiny_set / "cases.jsonl"
    first = rag_docset.dataset_sha256(manifest, cases)
    assert first == rag_docset.dataset_sha256(manifest, cases)
    (tiny_set / "memo.txt").write_text("바뀐 내용", encoding="utf-8")
    assert rag_docset.dataset_sha256(manifest, cases) != first
