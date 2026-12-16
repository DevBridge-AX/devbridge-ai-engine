"""chunk_for_ingestion(청킹 진입 함수) 테스트와 v1 출력 고정(digest) 테스트."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from app.core.rag import chunker
from app.core.rag.chunker import chunk_document, chunk_for_ingestion
from app.core.rag.md_chunker import chunk_markdown_v2, chunk_text_v2

MD = "# 제목\n\n본문 문장.\n\n## 소제목\n\n```python\nx = 1\n```\n"
PY = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
SQL = "CREATE TABLE a (id INT);\nCREATE TABLE b (id INT);\n"


def _dump(chunks):
    return [(c.content, c.chunk_metadata) for c in chunks]


def test_v1_equals_chunk_document_without_extra_metadata():
    for text, doc_type in ((MD, "md"), (PY, "python"), (SQL, "sql"), ("그냥 문장.", "text")):
        got = chunk_for_ingestion(text, doc_type=doc_type, chunker_version="v1")
        assert _dump(got) == _dump(chunk_document(text, doc_type))
        assert all("format" not in c.chunk_metadata and "chunker_version" not in c.chunk_metadata for c in got)


def test_default_version_comes_from_settings(monkeypatch):
    monkeypatch.setattr(chunker, "get_settings", lambda: SimpleNamespace(chunker_version="v2"))
    assert chunk_for_ingestion(MD, doc_type="md")[0].chunk_metadata["chunker_version"] == "v2"
    monkeypatch.setattr(chunker, "get_settings", lambda: SimpleNamespace(chunker_version="v1"))
    assert _dump(chunk_for_ingestion(MD, doc_type="md")) == _dump(chunk_document(MD, "md"))


def test_v2_markdown_dispatch():
    got = chunk_for_ingestion(MD, doc_type="md", chunker_version="v2")
    assert _dump(got) == _dump(chunk_markdown_v2(MD))
    assert got[0].chunk_metadata["format"] == "markdown"


def test_v2_text_dispatch_and_content_detection():
    got = chunk_for_ingestion("일반 문장입니다.", doc_type="text", chunker_version="v2")
    assert _dump(got) == _dump(chunk_text_v2("일반 문장입니다."))
    # doc_type이 포맷이 아니면 확장자/내용으로 판별한다.
    by_ext = chunk_for_ingestion(MD, file_path="a.md", doc_type="SPEC", chunker_version="v2")
    assert by_ext[0].chunk_metadata["format"] == "markdown"
    by_content = chunk_for_ingestion(MD, file_path="a.txt", doc_type="SPEC", chunker_version="v2")
    assert by_content[0].chunk_metadata["format"] == "markdown"
    plain = chunk_for_ingestion("그냥 문장.", file_path="a.txt", doc_type="SPEC", chunker_version="v2")
    assert plain[0].chunk_metadata["format"] == "text"


@pytest.mark.parametrize("text, doc_type, fmt", [(PY, "python", "python"), (SQL, "sql", "sql")])
def test_v2_code_and_sql_keep_v1_content(text, doc_type, fmt):
    v1 = chunk_document(text, fmt)
    v2 = chunk_for_ingestion(text, doc_type=doc_type, chunker_version="v2")
    assert [c.content for c in v2] == [c.content for c in v1]
    for a, b in zip(v1, v2):
        assert b.chunk_metadata == {**a.chunk_metadata, "chunker_version": "v2", "format": fmt}


def test_v2_python_by_extension():
    got = chunk_for_ingestion(PY, file_path="m.py", doc_type="SPEC", chunker_version="v2")
    assert got[0].chunk_metadata["format"] == "python"


def test_v2_empty_text():
    assert chunk_for_ingestion("  \n", doc_type="md", chunker_version="v2") == []


# ---------------------------------------------------------------------------
# v1 출력 고정: 변경 전 chunk_document 결과(문서 소스만)의 sha256과 청크 수
# ---------------------------------------------------------------------------

V1_PINS = {
    "default": (40, 60, "b82b2259578babee47555e645e17158376f52a73b30ecb3efc43eb1a398d9caf"),
    "struct": (19, 223, "bfc2bf74d87dc0c4db76c37d93a1728e9e780b8bd7a8b8b7e74136d9f9814c1c"),
}


@pytest.mark.parametrize("which", ["default", "struct"])
def test_v1_digest_on_datasets_is_frozen(which):
    from scripts.eval import rag_docset as rd

    manifest = rd.DEFAULT_MANIFEST if which == "default" else rd.STRUCT_MANIFEST
    entries = [e for e in rd.load_manifest(manifest) if e.source_kind == "document"]
    texts = rd.source_texts(entries)
    n_docs, n_chunks, digest = V1_PINS[which]
    assert len(entries) == n_docs

    for entry_point in ("document", "ingestion"):
        payload = []
        for e in entries:
            doc_type = rd._doc_type_for(e, None)
            if entry_point == "document":
                chunks = chunk_document(texts[e.doc_key], doc_type)
            else:
                chunks = chunk_for_ingestion(
                    texts[e.doc_key], file_path=str(e.path), doc_type=doc_type, chunker_version="v1"
                )
            payload.append([e.doc_key, [[c.content, c.chunk_metadata] for c in chunks]])
        got = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        assert sum(len(chunks) for _, chunks in payload) == n_chunks
        assert got == digest

    # chunk_corpus(기본 v1 설정)도 같은 청크 수를 낸다.
    assert len([c for c in rd.chunk_corpus(entries, texts=texts) if c.source_kind == "document"]) == n_chunks


def test_structure_report_has_format_counts_and_v2_source_match(monkeypatch):
    from scripts.eval import chunk_structure_metrics as csm
    from scripts.eval import rag_docset as rd

    entries = [e for e in rd.load_manifest(rd.STRUCT_MANIFEST) if e.source_kind == "document"]
    report = rd.structure_report(entries)
    assert report["format_counts"] == {"v1": 223}
    assert "문서 청크 포맷별 개수: v1=223" in csm.render_structure_markdown(report)

    monkeypatch.setattr(chunker, "get_settings", lambda: SimpleNamespace(chunker_version="v2", chunk_context_bm25=False))
    report = rd.structure_report(entries)
    assert set(report["format_counts"]) <= {"markdown", "text"}
    assert report["source_match"]["document"]["offset_rate"] == 1.0
    assert report["block_cut"]["overall"]["code"]["n_cut"] == 0
    assert report["block_cut"]["overall"]["table"]["n_cut"] == 0
