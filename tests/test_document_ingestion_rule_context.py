"""
document_ingestion 규칙 기반 문맥(CHUNK_CONTEXT_MODE=rule) 연결 테스트.

rule 모드가 LLM 호출 없이 "제목 > 섹션 경로" 문맥을 임베딩 입력 앞에 붙이고, content는 원문 그대로 저장하며,
chunk_metadata와 메트릭에 모드가 기록되는지, 평가 스크립트의 chunk_corpus가 같은 결과를 내는지 검증합니다.
네트워크 호출 없음(embed_texts fake, LLM 문맥 생성기는 호출되면 실패).
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core import metrics
from app.core.rag import chunk_context, chunker
from app.core.rag.chunker import chunk_for_ingestion
from app.db.models import DocumentChunk, KnowledgeDocument
from app.pipelines import document_ingestion

_FILL = "내용을 채우는 문장입니다. " * 40
DOC_TEXT = (
    f"# 운영 가이드\n\n## 장애 대응\n\n서버가 응답하지 않으면 프로세스를 재기동한다. {_FILL}\n\n"
    f"## 백업\n\n매일 새벽에 데이터를 복사해 둔다. {_FILL}\n"
)


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    DocumentChunk.__table__.create(engine)
    KnowledgeDocument.__table__.create(engine)
    with Session(engine) as session:
        session.add(KnowledgeDocument(id="doc-1", workspace_id="ws-1", source_id="s", title="배포 가이드"))
        session.flush()
        yield session


@pytest.fixture(autouse=True)
def metrics_tmp_dir(monkeypatch, tmp_path):
    metrics_dir = tmp_path / "metrics"
    monkeypatch.setattr(
        metrics, "get_settings", lambda: SimpleNamespace(metrics_enabled=True, metrics_dir=str(metrics_dir))
    )
    return metrics_dir


def _records(metrics_dir) -> list[dict]:
    path = metrics_dir / "ingestion.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture
def env(monkeypatch, tmp_path):
    rec = SimpleNamespace(embed_inputs=[], llm_calls=0)

    async def fake_embed(texts):
        rec.embed_inputs.append(list(texts))
        return SimpleNamespace(
            embeddings=[[0.1, 0.2] for _ in texts],
            embedding_model="fake",
            embedding_model_version="v0",
            total_tokens=len(texts),
            provider_tokens=len(texts),
        )

    async def no_llm(*a, **kw):
        rec.llm_calls += 1
        raise AssertionError("rule 모드에서는 LLM을 호출하지 않아야 한다")

    monkeypatch.setattr(document_ingestion, "embed_texts", fake_embed)
    monkeypatch.setattr(document_ingestion, "get_vector_store", lambda: SimpleNamespace(add=lambda **kw: None))
    monkeypatch.setattr(document_ingestion, "get_bm25_manager", lambda: SimpleNamespace(invalidate=lambda w: None))
    monkeypatch.setattr(document_ingestion, "log_embedding_usage", lambda *a, **kw: None)
    monkeypatch.setattr(chunk_context, "call_with_model", no_llm)

    async def no_generate(*a, **kw):
        rec.llm_calls += 1
        raise AssertionError("rule 모드에서는 문맥 생성기를 호출하지 않아야 한다")

    monkeypatch.setattr(document_ingestion, "generate_chunk_contexts", no_generate)

    doc = tmp_path / "doc.md"
    doc.write_text(DOC_TEXT, encoding="utf-8")
    rec.path = str(doc)
    return rec


def _settings(monkeypatch, **update):
    patched = get_settings().model_copy(update=update)
    monkeypatch.setattr(document_ingestion, "get_settings", lambda: patched)
    monkeypatch.setattr(chunk_context, "get_settings", lambda: patched)
    monkeypatch.setattr(chunker, "get_settings", lambda: patched)
    return patched


def _run(db, env):
    asyncio.run(document_ingestion._run(db, "ws-1", "doc-1", env.path, "markdown"))
    db.flush()


def _rows(db):
    return db.execute(select(DocumentChunk).order_by(DocumentChunk.id)).scalars().all()


def test_rule_mode_v2_embeds_title_and_path(db, env, monkeypatch, metrics_tmp_dir):
    _settings(monkeypatch, chunk_context_mode="rule", chunker_version="v2")
    raw = chunk_for_ingestion(DOC_TEXT, file_path=env.path, doc_type="markdown")

    _run(db, env)

    assert env.llm_calls == 0
    rows = _rows(db)
    assert [r.content for r in rows] == [c.content for c in raw]  # content은 원문 그대로
    contexts = [r.chunk_metadata["context"] for r in rows]
    assert any(c and c.startswith("배포 가이드 > ") for c in contexts)
    for row in rows:
        meta = row.chunk_metadata
        if meta["context"]:
            assert meta["context_kind"] == "rule"
        assert meta["context_model"] is None
    assert env.embed_inputs == [[f"{r.chunk_metadata['context']}\n\n{r.content}" for r in rows]]
    record = _records(metrics_tmp_dir)[0]
    assert record["context_mode"] == "rule"
    assert record["context_llm_calls"] == 0
    assert record["context_ms"] is not None
    assert record["embedding_input_chars"] == sum(len(t) for t in env.embed_inputs[0])


def test_rule_mode_v1_attaches_title_only(db, env, monkeypatch):
    _settings(monkeypatch, chunk_context_mode="rule", chunker_version="v1")

    _run(db, env)

    rows = _rows(db)
    assert rows
    assert all(r.chunk_metadata["context"] == "배포 가이드" for r in rows)
    assert env.embed_inputs[0][0].startswith("배포 가이드\n\n")


def test_rule_mode_without_document_row_and_v1_has_no_context(db, env, monkeypatch):
    _settings(monkeypatch, chunk_context_mode="rule", chunker_version="v1")
    db.query(KnowledgeDocument).delete()

    _run(db, env)

    rows = _rows(db)
    assert all(r.chunk_metadata["context"] is None and r.chunk_metadata["context_model"] is None for r in rows)
    assert all("context_kind" not in r.chunk_metadata for r in rows)
    assert env.embed_inputs == [[r.content for r in rows]]


def test_off_mode_adds_no_context_keys(db, env, monkeypatch, metrics_tmp_dir):
    _settings(monkeypatch, chunk_context_mode="off", chunk_context_enabled=True, chunker_version="v2")

    _run(db, env)

    for row in _rows(db):
        assert not {"context", "context_kind", "context_model", "content_sha1"} & set(row.chunk_metadata)
    assert env.embed_inputs == [[r.content for r in _rows(db)]]
    assert _records(metrics_tmp_dir)[0]["context_mode"] == "off"


def test_chunk_corpus_rule_mode_matches_pipeline(db, env, monkeypatch, tmp_path):
    from scripts.eval import rag_docset as rd

    patched = _settings(monkeypatch, chunk_context_mode="rule", chunker_version="v2")
    monkeypatch.setattr(rd, "get_settings", lambda: patched)
    entry = rd.DocEntry(
        doc_key="d1", file="doc.md", title="배포 가이드", document_type="MANUAL", task_id=None,
        sensitivity_level="normal", topic="t", note="long: x", base_dir=tmp_path,
    )

    _run(db, env)
    rows = _rows(db)
    corpus = rd.chunk_corpus([entry])

    assert [c.content for c in corpus] == [r.content for r in rows]
    assert [c.context for c in corpus] == [r.chunk_metadata["context"] or None for r in rows]
    assert [c.embed_input for c in corpus] == env.embed_inputs[0]

    # 문서 문맥 보유율: 임베딩 입력에 제목과 섹션 경로 전부가 들어 있다.
    report = rd.structure_report([entry])
    stats = report["document_context"]
    assert stats["n_has_title"] == stats["n_chunks"] == len(rows)
    assert stats["n_path_applicable"] >= 1 and stats["n_has_path"] == stats["n_path_applicable"]
    from scripts.eval import chunk_structure_metrics as csm

    assert "문서 문맥 보유율" in csm.render_structure_markdown(report)


def test_chunk_corpus_default_has_no_document_context(tmp_path):
    from scripts.eval import rag_docset as rd

    (tmp_path / "doc.md").write_text(DOC_TEXT, encoding="utf-8")
    entry = rd.DocEntry(
        doc_key="d1", file="doc.md", title="배포 가이드", document_type="MANUAL", task_id=None,
        sensitivity_level="normal", topic="t", note="long: x", base_dir=tmp_path,
    )
    corpus = rd.chunk_corpus([entry])
    assert all(c.context is None and c.embed_input == c.content for c in corpus)
