"""
규칙 기반 청크 문맥(rule_context)과 CHUNK_CONTEXT_MODE 해석 테스트.

문맥 문자열 조립(제목 + 섹션 경로, 중복 제거, 표 헤더, 길이 상한), 유효 모드 계산,
규칙 문맥이 BM25 색인에서 본문 청크를 찾게 하는지, 평가 스크립트의 문서 문맥 보유율을 검증합니다.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.config import Settings, effective_chunk_context_mode
from app.core.rag import bm25_index
from app.core.rag.bm25_index import BM25IndexManager
from app.core.rag.chunker import Chunk
from app.core.rag.md_chunker import chunk_markdown_v2
from app.core.rag.rule_context import MAX_RULE_CONTEXT_CHARS, build_rule_context, rule_context_for_chunk


def _chunk(content: str, **meta) -> Chunk:
    return Chunk(content=content, chunk_metadata={"chunk_index": 0, **meta})


def test_title_and_path_joined():
    meta = {"section_path": ["배포", "롤백 절차"]}
    assert build_rule_context("운영 가이드", meta) == "운영 가이드 > 배포 > 롤백 절차"


def test_leading_path_element_equal_to_title_is_dropped():
    meta = {"section_path": [" 운영 가이드 ", "배포"]}
    assert build_rule_context("운영 가이드", meta) == "운영 가이드 > 배포"


def test_v1_chunk_gets_title_only():
    assert build_rule_context("운영 가이드", {"chunk_index": 0}) == "운영 가이드"


def test_no_title_and_no_path_is_none():
    assert build_rule_context("", {"chunk_index": 0}) is None
    assert build_rule_context(None, {"section_path": []}) is None


def test_path_without_title():
    assert build_rule_context(None, {"section_path": ["A", "B"]}) == "A > B"


def test_table_continuation_appends_table_header():
    header = "| 항목 | 값 |\n|---|---|  "
    meta = {"section_path": ["설정"], "table_header": header}
    assert build_rule_context("가이드", meta) == "가이드 > 설정\n| 항목 | 값 |\n|---|---|"


def test_cap_truncates_path_from_left_and_keeps_title():
    path = [f"섹션{i}-" + "가" * 40 for i in range(10)]
    ctx = build_rule_context("제목", {"section_path": path})
    assert len(ctx) <= MAX_RULE_CONTEXT_CHARS
    assert ctx.startswith("제목 > ")
    assert ctx.endswith(path[-1])
    assert path[0] not in ctx


def test_cap_keeps_table_header_intact():
    header = "| a | b |\n|---|---|"
    path = ["x" * 120, "y" * 120, "z" * 120]
    ctx = build_rule_context("T", {"section_path": path, "table_header": header})
    assert ctx.endswith("\n" + header)
    assert len(ctx) <= MAX_RULE_CONTEXT_CHARS
    assert ctx.split("\n")[0].endswith("z" * 120)


def test_oversized_table_header_is_truncated():
    header = "| " + "h" * 400 + " |\n|---|"
    ctx = build_rule_context("T", {"section_path": ["S"], "table_header": header})
    assert ctx == header[:MAX_RULE_CONTEXT_CHARS]


def test_own_heading_element_dropped_when_content_starts_with_it():
    chunk = _chunk("## 롤백 절차\n\n본문", section_path=["배포", "롤백 절차"])
    assert rule_context_for_chunk("가이드", chunk) == "가이드 > 배포"
    assert chunk.chunk_metadata["section_path"] == ["배포", "롤백 절차"]  # 입력은 바뀌지 않는다


def test_other_heading_is_not_dropped():
    chunk = _chunk("## 다른 절\n\n본문", section_path=["배포", "롤백 절차"])
    assert rule_context_for_chunk("가이드", chunk) == "가이드 > 배포 > 롤백 절차"


def test_only_own_heading_and_no_title_is_none():
    chunk = _chunk("# 개요\n\n본문", section_path=["개요"])
    assert rule_context_for_chunk("", chunk) is None
    assert rule_context_for_chunk("가이드", chunk) == "가이드"


def test_v1_chunk_for_chunk_is_title_only():
    assert rule_context_for_chunk("가이드", _chunk("본문")) == "가이드"


def test_effective_mode_mapping():
    assert effective_chunk_context_mode(Settings()) == "off"
    assert effective_chunk_context_mode(Settings(chunk_context_enabled=True)) == "llm"
    assert effective_chunk_context_mode(Settings(chunk_context_mode="rule")) == "rule"
    # 명시된 모드가 chunk_context_enabled보다 우선한다.
    assert effective_chunk_context_mode(Settings(chunk_context_mode="off", chunk_context_enabled=True)) == "off"
    assert effective_chunk_context_mode(Settings(chunk_context_mode="rule", chunk_context_enabled=True)) == "rule"
    # 새 속성이 없는 가짜 설정 객체도 안전하다.
    assert effective_chunk_context_mode(SimpleNamespace(chunk_context_enabled=True)) == "llm"
    assert effective_chunk_context_mode(SimpleNamespace()) == "off"


def test_bm25_finds_body_chunk_by_section_title_only(monkeypatch):
    fill = "내용을 채우는 문장입니다. " * 40
    text = (
        f"# 운영 가이드\n\n## 장애 대응\n\n{fill}\n\n{fill}\n\n{fill}\n\n"
        f"서버가 응답하지 않으면 프로세스를 재기동한다. {fill}\n\n"
        f"## 백업\n\n매일 새벽에 데이터를 복사해 둔다. {fill}\n"
    )
    chunks = chunk_markdown_v2(text)
    rows = []
    for i, c in enumerate(chunks, start=1):
        ctx = rule_context_for_chunk("운영 가이드", c)
        rows.append((i, c.content, {"context": ctx} if ctx else {}))
    # BM25 IDF가 양수가 되도록 질의어가 없는 다른 문서의 청크를 섞는다.
    rows += [(100 + i, f"무관한 문서 {i}번 청크 내용", {}) for i in range(6)]
    target = next(i for i, content, _ in rows if "재기동" in content)
    assert "장애" not in rows[target - 1][1]  # 질의어는 본문에 없고 문맥에만 있다

    def run(flag: bool):
        monkeypatch.setattr(
            bm25_index, "get_settings", lambda: SimpleNamespace(chunk_context_bm25=flag, bm25_cache_ttl_seconds=600)
        )
        db = MagicMock()
        db.execute.return_value.all.return_value = rows if flag else [(r[0], r[1]) for r in rows]
        return BM25IndexManager().search("장애", "ws", db, top_k=3)

    # 문맥 없이는 섹션 헤더를 담은 첫 청크만 걸리고, 문맥을 색인하면 같은 섹션의 본문 청크도 걸린다.
    assert target not in [r.chunk_id for r in run(False)]
    assert target in [r.chunk_id for r in run(True)]
