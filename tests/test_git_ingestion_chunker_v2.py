"""Git 청킹 v2 파이프라인 연동(chunk_commit / build_git_embed_inputs / 인덱싱) 테스트."""

import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.core.rag.chunker import Chunk, chunk_document
from app.db.models import Base, ChunkSourceType, DocumentChunk, GitCommit
from app.pipelines import git_ingestion
from app.pipelines.git_ingestion import (
    _build_commit_text,
    build_git_embed_inputs,
    chunk_commit,
)
from app.schemas.ingestion import CommitData, GitChangedFileData
from scripts.eval import rag_docset

STRUCT_MANIFEST = Path("scripts/eval/datasets/rag_docset_struct/manifest.json")
V1_DIGEST = "6da72a9dabf4e3ef18b8c6c8c42536b93d8d73926df14d97faf55a945de2ff63"


def _file(path, patch="@@ -1 +1 @@\n+x", change="MODIFIED"):
    return GitChangedFileData(
        file_path=path, change_type=change, additions=1, deletions=0, patch=patch, diff_summary="요약",
    )


def _commit(files=None, message="feat: 청킹 개선\n\n본문 설명", diff=None, short="abc1234"):
    return CommitData(
        commit_hash="abc1234" + "0" * 33, short_hash=short, author_name="dev",
        author_email="dev@example.com", message=message,
        committed_at=datetime(2026, 1, 1, tzinfo=timezone.utc), branch_name="main",
        changed_files=files or [], diff=diff,
    )


def _two_files():
    return [_file("a.py", "@@ -1 +1 @@\n+" + "a" * 500), _file("b.py", "@@ -1 +1 @@\n+" + "b" * 500)]


def test_v1_matches_chunk_document_without_extra_metadata():
    commit = _commit(_two_files())
    text = _build_commit_text(commit)
    got = chunk_commit(commit, chunker_version="v1")
    expected = chunk_document(text, doc_type="git_diff")
    assert [(c.content, c.chunk_metadata) for c in got] == [(c.content, c.chunk_metadata) for c in expected]
    assert all("context" not in c.chunk_metadata for c in got)


def test_default_version_comes_from_settings(monkeypatch):
    monkeypatch.setattr(git_ingestion, "get_settings", lambda: SimpleNamespace(chunker_version="v2"))
    chunks = chunk_commit(_commit(_two_files()))
    assert chunks[0].chunk_metadata["chunker_version"] == "v2"


def test_v2_context_prefix_format():
    commit = _commit(_two_files())
    chunks = chunk_commit(commit, chunker_version="v2")
    assert "context" not in chunks[0].chunk_metadata
    for c in chunks[1:]:
        assert c.chunk_metadata["context"] == "commit abc1234: feat: 청킹 개선"
        assert c.chunk_metadata["context_kind"] == "rule"
        assert "dev@example.com" not in c.chunk_metadata["context"]
    inputs = build_git_embed_inputs(chunks)
    assert inputs[0] == chunks[0].content
    assert inputs[1] == f"commit abc1234: feat: 청킹 개선\n\n{chunks[1].content}"


def test_no_duplicate_file_line_when_content_starts_with_file():
    chunks = chunk_commit(_commit(_two_files()), chunker_version="v2")
    assert chunks[1].content.startswith("File: a.py")
    assert "File: a.py" not in chunks[1].chunk_metadata["context"]


def test_file_line_compared_by_whole_line():
    """앞 조각의 경로(a.py)가 다음 파일 경로(a.pyx)의 접두여도 File 줄이 빠지지 않는다."""
    chunk = Chunk(content="File: a.pyx\nChange Type: MODIFIED", chunk_metadata={"chunk_index": 1, "file_paths": ["a.py"]})
    assert git_ingestion._build_chunk_context(_commit(), chunk) == "commit abc1234: feat: 청킹 개선\nFile: a.py"
    same = Chunk(content="File: a.py\nChange Type: MODIFIED", chunk_metadata={"chunk_index": 1, "file_paths": ["a.py"]})
    assert git_ingestion._build_chunk_context(_commit(), same) == "commit abc1234: feat: 청킹 개선"


def test_continuation_parts_get_file_line():
    patch = "\n".join("@@ -%d +%d @@\n+%s" % (i, i, "q" * 200) for i in range(8))
    chunks = chunk_commit(_commit([_file("big.py", patch)]), chunker_version="v2")
    parts = [c for c in chunks if c.chunk_metadata["file_paths"] == ["big.py"]]
    assert len(parts) > 1
    assert "File: big.py" not in parts[0].chunk_metadata["context"]
    for c in parts[1:]:
        assert c.chunk_metadata["context"].endswith("\nFile: big.py")


def test_legacy_diff_payload_under_v2():
    diff = "diff --git a/x b/x\n" + "\n".join(f"+line{i}" * 20 for i in range(60))
    commit = _commit(diff=diff)
    v1 = chunk_commit(commit, chunker_version="v1")
    v2 = chunk_commit(commit, chunker_version="v2")
    assert [c.content for c in v1] == [c.content for c in v2]
    assert len(v2) > 1
    for c in v2:
        m = c.chunk_metadata
        assert m["chunker_version"] == "v2" and m["file_paths"] == [] and m["change_types"] == []
        assert m["hunk_index"] is None and m["part"] is None
    assert "context" not in v2[0].chunk_metadata
    assert all("context" in c.chunk_metadata for c in v2[1:])


def test_subject_truncation_and_empty_subject():
    long_subject = "가" * 300
    chunks = chunk_commit(_commit(_two_files(), message=long_subject + "\n본문"), chunker_version="v2")
    assert chunks[1].chunk_metadata["context"] == f"commit abc1234: {'가' * 200}"
    chunks = chunk_commit(_commit(_two_files(), message="   "), chunker_version="v2")
    assert chunks[1].chunk_metadata["context"] == "commit abc1234"
    chunks = chunk_commit(_commit(_two_files(), short=None), chunker_version="v2")
    assert chunks[1].chunk_metadata["context"].startswith("commit abc1234:")


def test_fallback_to_v1_when_chunker_returns_none(monkeypatch):
    monkeypatch.setattr(git_ingestion, "chunk_commit_v2", lambda *a, **kw: None)
    commit = _commit(_two_files())
    got = chunk_commit(commit, chunker_version="v2")
    expected = chunk_document(_build_commit_text(commit), doc_type="git_diff")
    assert [(c.content, c.chunk_metadata) for c in got] == [(c.content, c.chunk_metadata) for c in expected]


def test_build_git_embed_inputs_without_context():
    assert build_git_embed_inputs([Chunk("raw", {}), Chunk("x", {"context": ""})]) == ["raw", "x"]


# --- _index_commit_if_needed -------------------------------------------------


class _Store:
    def __init__(self):
        self.added = []

    def add(self, **kw):
        self.added.append(kw)


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine)() as session:
        yield session


def _index(db, commit, version, monkeypatch, embedded):
    async def fake_embed(texts):
        embedded.append(list(texts))
        return SimpleNamespace(
            embeddings=[[0.1] for _ in texts], embedding_model="fake",
            embedding_model_version="v0", total_tokens=1,
        )

    monkeypatch.setattr(git_ingestion, "embed_texts", fake_embed)
    monkeypatch.setattr(git_ingestion, "get_settings", lambda: SimpleNamespace(chunker_version=version))
    row = db.execute(select(GitCommit)).scalars().first()
    if row is None:
        row = GitCommit(
            id="gc-1", workspace_id="ws", source_id="src", commit_hash=commit.commit_hash,
            commit_message=commit.message, pushed_at=commit.committed_at,
        )
        db.add(row)
        db.flush()
    store = _Store()
    out = asyncio.run(
        git_ingestion._index_commit_if_needed(
            db, "ws", row, commit, _build_commit_text(commit), store
        )
    )
    return out, store


def test_index_commit_v2_embeds_prefixed_inputs_and_stores_raw(db, monkeypatch):
    commit = _commit(_two_files())
    embedded: list[list[str]] = []
    out, store = _index(db, commit, "v2", monkeypatch, embedded)
    rows = db.execute(select(DocumentChunk).order_by(DocumentChunk.id)).scalars().all()
    assert len(rows) == len(embedded[0]) == len(store.added) == out[3]
    by_content = {r.content: r for r in rows}
    assert out[5] == sum(len(t) for t in embedded[0])
    for text in embedded[0]:
        raw = text.split("\n\n", 1)[1] if text.startswith("commit ") else text
        assert raw in by_content  # 저장된 content는 접두사 없는 원문
        meta = by_content[raw].chunk_metadata
        assert meta["commit_hash"] == commit.commit_hash and meta["message"] == commit.message
        if text.startswith("commit "):
            assert text == f"{meta['context']}\n\n{raw}"
    assert all(r.source_type == ChunkSourceType.GIT_COMMIT for r in rows)
    assert any("context" in r.chunk_metadata for r in rows)


def test_index_commit_v1_unchanged_and_reindex_skips(db, monkeypatch):
    commit = _commit(_two_files())
    embedded: list[list[str]] = []
    out, _ = _index(db, commit, "v1", monkeypatch, embedded)
    expected = chunk_document(_build_commit_text(commit), doc_type="git_diff")
    assert embedded[0] == [c.content for c in expected]
    assert out[5] == sum(len(c.content) for c in expected)
    rows = db.execute(select(DocumentChunk)).scalars().all()
    assert all("context" not in r.chunk_metadata for r in rows)

    out2, store2 = _index(db, commit, "v2", monkeypatch, embedded)
    assert out2[1] == 0 and out2[3] == 0 and out2[4] == len(rows)
    assert len(embedded) == 1 and store2.added == []


# --- 동결 데이터셋 ----------------------------------------------------------


def _dataset_commits():
    return rag_docset.resolve_commits(rag_docset.load_manifest(STRUCT_MANIFEST))


def test_v1_output_on_struct_dataset_is_frozen():
    payload = [
        [key, [[c.content, c.chunk_metadata] for c in chunk_commit(commit, chunker_version="v1")]]
        for key, commit in _dataset_commits().items()
    ]
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    assert sum(len(chunks) for _, chunks in payload) == 71
    assert digest == V1_DIGEST


def test_v2_properties_on_struct_dataset():
    commits = _dataset_commits()
    assert len(commits) == 20
    for key, commit in commits.items():
        text = _build_commit_text(commit)
        chunks = chunk_commit(commit, text, chunker_version="v2")
        inputs = build_git_embed_inputs(chunks)
        first_line = commit.message.strip().splitlines()[0]
        prev_end = 0
        for c, embed in zip(chunks, inputs):
            m = c.chunk_metadata
            assert text[m["char_start"]:m["char_end"]] == c.content, key
            assert m["char_start"] >= prev_end, key
            prev_end = m["char_end"]
            assert len(c.content) <= 800, key
            assert commit.short_hash in embed and first_line in embed, key
            for path in m["file_paths"]:
                assert path in embed, key


# ---------------------------------------------------------------------------
# 커밋 메시지 본문을 문맥에 넣는 옵션 (GIT_CHUNK_CONTEXT_BODY)
# ---------------------------------------------------------------------------


def _big_file_files():
    # File 줄은 청크가 그 줄로 시작하지 않을 때만 붙으므로, 여러 조각으로 나뉘는 파일의 이어지는 조각을 쓴다.
    patch = "\n".join("@@ -%d +%d @@\n+%s" % (i, i, "q" * 200) for i in range(8))
    return [_file("big.py", patch)]


def _contexts(commit, **kwargs):
    chunks = chunk_commit(commit, chunker_version="v2", **kwargs)
    return [c.chunk_metadata.get("context") for c in chunks]


def test_context_body_default_off_matches_explicit_false(monkeypatch):
    commit = _commit(_big_file_files(), message="feat: 제목\n\n본문 한 줄")
    monkeypatch.setattr(git_ingestion, "get_settings", lambda: SimpleNamespace())
    default = _contexts(commit)
    assert default == _contexts(commit, context_body=False)
    assert default[2] == "commit abc1234: feat: 제목\nFile: big.py"
    assert all("본문" not in (c or "") for c in default)


def test_context_body_setting_is_read_from_settings(monkeypatch):
    monkeypatch.setattr(git_ingestion, "get_settings", lambda: SimpleNamespace(git_chunk_context_body=True))
    commit = _commit(_big_file_files(), message="feat: 제목\n\n본문 한 줄")
    assert _contexts(commit)[2] == "commit abc1234: feat: 제목\n본문 한 줄\nFile: big.py"
    assert _contexts(commit, context_body=False)[2] == "commit abc1234: feat: 제목\nFile: big.py"


def test_context_body_sits_between_subject_and_file_line_once():
    commit = _commit(_big_file_files(), message="feat: 제목\n\n본문 한 줄")
    contexts = _contexts(commit, context_body=True)[2:]
    assert contexts
    for context in contexts:
        assert context.split("\n") == ["commit abc1234: feat: 제목", "본문 한 줄", "File: big.py"]
    # File 줄이 붙지 않는 조각에서도 본문은 제목 바로 뒤에 한 번만 나온다
    first = _contexts(commit, context_body=True)[1]
    assert first.split("\n") == ["commit abc1234: feat: 제목", "본문 한 줄"]


def test_context_body_multiline_joined_with_spaces():
    message = "fix: 제목\n\n  첫째 줄  \n\n\t둘째 줄\n셋째 줄\n"
    contexts = _contexts(_commit(_big_file_files(), message=message), context_body=True)
    assert contexts[2] == "commit abc1234: fix: 제목\n첫째 줄 둘째 줄 셋째 줄\nFile: big.py"


def test_context_body_truncated_to_max_chars():
    assert git_ingestion._CONTEXT_BODY_MAX_CHARS == 400
    message = "fix: 제목\n\n" + "가" * 1000
    contexts = _contexts(_commit(_two_files(), message=message), context_body=True)
    assert contexts[1].split("\n")[1] == "가" * 400


@pytest.mark.parametrize("message", ["fix: 제목만", "fix: 제목만\n", "fix: 제목\n\n   \n\t\n"])
def test_context_body_empty_leaves_context_unchanged(message):
    commit = _commit(_two_files(), message=message)
    assert _contexts(commit, context_body=True) == _contexts(commit, context_body=False)


def test_context_body_chunk_zero_has_no_context():
    commit = _commit(_two_files(), message="feat: 제목\n\n본문")
    chunks = chunk_commit(commit, chunker_version="v2", context_body=True)
    assert chunks[0].chunk_metadata["chunk_index"] == 0
    assert "context" not in chunks[0].chunk_metadata


def test_context_body_does_not_change_content():
    commit = _commit(_two_files(), message="feat: 제목\n\n본문 설명입니다")
    off = chunk_commit(commit, chunker_version="v2", context_body=False)
    on = chunk_commit(commit, chunker_version="v2", context_body=True)
    assert [c.content for c in on] == [c.content for c in off]
    assert [c.chunk_metadata.get("context") for c in on] != [c.chunk_metadata.get("context") for c in off]


def test_context_body_never_contains_author_email():
    commit = _commit(_two_files(), message="feat: 제목\n\n본문 설명")
    for context in _contexts(commit, context_body=True):
        assert "dev@example.com" not in (context or "")


def test_context_body_applies_to_legacy_diff_payload():
    commit = _commit(message="feat: 제목\n\n본문", diff="diff --git a/x b/x\n" + "+x\n" * 600)
    contexts = _contexts(commit, context_body=True)
    assert len(contexts) > 1
    assert contexts[1].startswith("commit abc1234: feat: 제목\n본문")


def test_context_body_setting_default_and_env():
    from app.config import Settings

    assert Settings(_env_file=None).git_chunk_context_body is False
    assert Settings(_env_file=None, git_chunk_context_body=True).git_chunk_context_body is True
