"""마크다운·텍스트 청킹 v2(md_chunker) 테스트."""

import re

import pytest

from app.core.rag.md_chunker import chunk_markdown_v2, chunk_text_v2

MAX = 1500


def check_invariants(text: str, chunks, max_size: int = MAX) -> None:
    """모든 청크가 원문의 연속 조각이고, 크기 제한과 커버리지를 지키는지 확인한다."""
    covered = [False] * len(text)
    prev_start = -1
    for i, c in enumerate(chunks):
        m = c.chunk_metadata
        assert m["chunk_index"] == i
        assert m["chunker_version"] == "v2"
        assert text[m["char_start"] : m["char_end"]] == c.content
        assert c.content.strip()
        assert c.content == c.content.rstrip()
        assert len(c.content) <= max_size
        assert m["char_start"] >= prev_start  # 문서 순서
        prev_start = m["char_start"]
        for k in range(m["char_start"], m["char_end"]):
            covered[k] = True
    missing = [k for k, ch in enumerate(text) if not ch.isspace() and not covered[k]]
    assert not missing, f"청크에 없는 글자 위치: {missing[:10]}"


def md(text: str, max_size: int = MAX):
    chunks = chunk_markdown_v2(text, max_size)
    check_invariants(text, chunks, max_size)
    return chunks


def test_empty_and_whitespace():
    assert chunk_markdown_v2("") == []
    assert chunk_markdown_v2(" \n\n ") == []
    assert chunk_text_v2("  \n") == []


def test_code_block_with_hash_comments_not_split_nor_parsed_as_headers():
    text = "# 제목\n\n설명\n\n```python\n# 주석 하나\nx = 1\n\n# 주석 둘\ny = 2\n```\n\n끝 문장."
    chunks = md(text)
    assert len(chunks) == 1
    meta = chunks[0].chunk_metadata
    assert meta["section_titles"] == ["제목"]
    assert meta["section_path"] == ["제목"]
    assert meta["block_types"] == ["code", "header", "paragraph"]


def test_table_fits_one_chunk():
    table = "| a | b |\n|---|---|\n" + "\n".join(f"| {i} | v{i} |" for i in range(20))
    text = "# T\n\n## 표\n\n" + table + "\n"
    chunks = md(text)
    assert any(table in c.content for c in chunks)
    assert len(chunks) == 1
    assert "table_header" not in chunks[0].chunk_metadata
    assert "table" in chunks[0].chunk_metadata["block_types"]


def test_nested_header_paths():
    filler = "내용 문장입니다. " * 40  # 섹션이 20% 이상이라 병합되지 않게
    text = (
        f"# 문서\n\n{filler}\n\n## 장 1\n\n{filler}\n\n### 절 1.1\n\n{filler}\n\n"
        f"## 장 2\n\n{filler}\n"
    )
    chunks = md(text, 700)
    paths = [c.chunk_metadata["section_path"] for c in chunks]
    assert ["문서"] in paths
    assert ["문서", "장 1"] in paths
    assert ["문서", "장 1", "절 1.1"] in paths
    assert ["문서", "장 2"] in paths


def test_header_only_section_merges_with_first_child():
    text = "# 문서\n## 하위 장\n\n본문 내용이 여기 있다.\n\n## 다음 장\n\n" + "다음 장 내용. " * 100
    chunks = md(text, 700)
    first = chunks[0]
    assert first.content.startswith("# 문서\n## 하위 장")
    assert first.chunk_metadata["section_titles"] == ["문서", "하위 장"]
    assert first.chunk_metadata["section_path"] == ["문서"]


def test_small_parent_section_with_intro_merges_with_first_child():
    intro = "모든 유형은 같은 순서로 기술한다."
    text = (
        "# 문서\n\n## 3. 유형별 규칙\n\n" + intro + "\n\n### 3.1 첫 유형\n\n" + "첫 유형 내용. " * 40
        + "\n\n### 3.2 둘째 유형\n\n" + "둘째 유형 내용. " * 40
    )
    chunks = md(text, 700)
    with_intro = [c for c in chunks if intro in c.content]
    assert len(with_intro) == 1
    # 소개 한 줄만 든 청크가 따로 생기지 않고 첫 하위 섹션과 한 청크가 된다
    assert "첫 유형 내용." in with_intro[0].content
    assert "3.1 첫 유형" in with_intro[0].chunk_metadata["section_titles"]


def test_large_parent_section_does_not_absorb_child():
    text = "# 문서\n\n## 큰 장\n\n" + "큰 장 소개 문장. " * 30 + "\n\n### 하위\n\n" + "하위 내용. " * 30
    chunks = md(text, 700)
    parent = [c for c in chunks if "큰 장 소개 문장." in c.content][0]
    assert "하위 내용." not in parent.content


def test_small_sibling_sections_merge_with_common_parent_path():
    text = "# 문서\n\n## 가\n\n짧은 내용 가.\n\n## 나\n\n짧은 내용 나.\n\n## 다\n\n" + "긴 내용. " * 180
    chunks = md(text, 1000)
    merged = [c for c in chunks if "짧은 내용 가." in c.content][0]
    assert "짧은 내용 나." in merged.content
    assert merged.chunk_metadata["section_titles"] == ["문서", "가", "나"]
    assert merged.chunk_metadata["section_path"] == ["문서"]


def test_tilde_fence():
    text = "# 제목\n\n~~~\n# not header\n~~~\n\n뒤 문단"
    chunks = md(text)
    assert len(chunks) == 1
    assert chunks[0].chunk_metadata["section_titles"] == ["제목"]
    assert "code" in chunks[0].chunk_metadata["block_types"]


def test_fence_closes_only_with_same_char_and_enough_length():
    text = "````\n```\n# 안쪽\n~~~\n````\n\n# 진짜 헤더\n\n본문"
    chunks = md(text)
    titles = [t for c in chunks for t in c.chunk_metadata["section_titles"]]
    assert titles == ["진짜 헤더"]


def test_unclosed_fence_runs_to_end():
    text = "# 제목\n\n```python\n# 주석\nx = 1\n\n# 또 주석\ny = 2\n"
    chunks = md(text)
    assert len(chunks) == 1
    assert chunks[0].chunk_metadata["section_titles"] == ["제목"]
    assert chunks[0].content.endswith("y = 2")


def test_oversized_code_block_cut_at_blank_lines_without_overlap():
    parts = ["\n".join(f"v{g}_{i} = {i}" for i in range(30)) for g in range(8)]
    code = "```python\n" + "\n\n".join(parts) + "\n```"
    text = "# 코드\n\n" + code
    chunks = md(text, 600)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        assert a.chunk_metadata["char_end"] <= b.chunk_metadata["char_start"]  # 겹침 없음
    # 첫 조각 밖의 조각은 빈 줄 뒤 경계에서 시작한다(그룹 첫 줄).
    for c in chunks[1:]:
        assert re.match(r"v\d_0 = 0", c.content)
    assert all("code" in c.chunk_metadata["block_types"] for c in chunks)


def test_oversized_code_block_without_blank_lines_cut_at_line_boundary():
    lines = [f"statement_number_{i:04d}();" for i in range(200)]
    text = "```js\n" + "\n".join(lines) + "\n```"
    chunks = md(text, 500)
    assert len(chunks) > 1
    for c in chunks:
        for ln in c.content.splitlines():
            assert ln in lines or ln in ("```js", "```")
    for a, b in zip(chunks, chunks[1:]):
        assert a.chunk_metadata["char_end"] <= b.chunk_metadata["char_start"]


def test_oversized_table_cut_at_rows_with_table_header():
    rows = [f"| row{i:03d} | value-{i:03d} |" for i in range(120)]
    header = "| name | value |\n|---|---|"
    text = "## 표\n\n" + header + "\n" + "\n".join(rows)
    chunks = md(text, 600)
    assert len(chunks) > 2
    assert "table_header" not in chunks[0].chunk_metadata
    for c in chunks[1:]:
        assert c.chunk_metadata["table_header"] == header
        assert header not in c.content
        for ln in c.content.splitlines():
            assert ln in rows
    for c in chunks:
        assert c.chunk_metadata["block_types"][-1] == "table" or "table" in c.chunk_metadata["block_types"]


def test_oversized_paragraph_cut_at_sentences_with_one_sentence_overlap():
    sentences = [f"이것은 {i:03d}번째 문장이며 충분히 길게 쓰여 있다." for i in range(60)]
    text = " ".join(sentences)
    chunks = md(text, 400)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:]):
        last_sentence = re.split(r"(?<=[.!?。])\s+", a.content)[-1]
        assert b.content.startswith(last_sentence)  # 한 문장 겹침
        assert b.chunk_metadata["char_start"] < a.chunk_metadata["char_end"]
    for c in chunks:
        assert c.content.startswith("이것은") and c.content.endswith("있다.")


def test_hard_cap_on_single_very_long_line():
    text = "가" * 3700
    chunks = md(text, 1000)
    assert [len(c.content) for c in chunks] == [1000, 1000, 1000, 700]
    assert "".join(c.content for c in chunks) == text


def test_leading_whitespace_not_stripped_from_offsets():
    text = "\n\n   \n# 제목\n\n본문 문장.\n\n"
    chunks = md(text)
    assert chunks[0].chunk_metadata["char_start"] == text.index("# 제목")


def test_header_only_inside_fence_text_and_crlf():
    text = "# 제목\r\n\r\n본문\r\n\r\n## 둘째\r\n\r\n내용\r\n"
    md(text)


# ---------------------------------------------------------------------------
# 텍스트 v2
# ---------------------------------------------------------------------------

def test_text_v2_small_paragraphs_merge_into_contiguous_slice():
    text = "첫 문단.\n\n둘째 문단.\n\n셋째 문단."
    chunks = chunk_text_v2(text)
    check_invariants(text, chunks)
    assert len(chunks) == 1
    assert chunks[0].content == text
    meta = chunks[0].chunk_metadata
    assert meta["format"] == "text" and meta["section_path"] == [] and meta["section_titles"] == []


def test_text_v2_large_paragraphs_stay_separate_and_long_ones_split_by_sentence():
    p1 = " ".join(f"문장 {i}번은 이렇게 길게 이어진다." for i in range(100))
    p2 = "x" * 600
    p3 = "y" * 600
    text = f"{p1}\n\n{p2}\n\n{p3}"
    chunks = chunk_text_v2(text)
    check_invariants(text, chunks)
    assert len(chunks) > 3
    assert any(c.content == p2 for c in chunks)


def test_text_v2_single_huge_sentence_uses_windows():
    text = "a" * 4000
    chunks = chunk_text_v2(text)
    check_invariants(text, chunks)
    assert len(chunks) >= 3


# ---------------------------------------------------------------------------
# 평가 문서 셋 성질 검사
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["struct", "default"])
def test_dataset_documents_satisfy_invariants(which):
    from scripts.eval import rag_docset as rd

    manifest = rd.STRUCT_MANIFEST if which == "struct" else rd.DEFAULT_MANIFEST
    entries = [e for e in rd.load_manifest(manifest) if e.source_kind == "document"]
    assert len(entries) == (19 if which == "struct" else 40)
    for entry in entries:
        text = entry.path.read_text(encoding="utf-8")
        check_invariants(text, chunk_markdown_v2(text))
        check_invariants(text, chunk_text_v2(text))
