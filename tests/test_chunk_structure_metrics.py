"""scripts/eval/chunk_structure_metrics.py 단위 테스트 (합성 문서, 오프라인)."""

import re
from pathlib import Path

import pytest

from scripts.eval import chunk_structure_metrics as csm

_FENCE = "```"


def _code(body: str = "x = 1") -> str:
    return f"{_FENCE}python\n{body}\n{_FENCE}"


_TABLE = "| a | b |\n|---|---|\n| 1 | 2 |"


# ---------------------------------------------------------------------------
# find_blocks
# ---------------------------------------------------------------------------


def test_find_blocks_code_and_table():
    text = f"머리말\n\n{_code()}\n\n중간\n\n{_TABLE}\n\n끝"
    blocks = csm.find_blocks(text)
    assert [b.kind for b in blocks] == ["code", "table"]
    assert blocks[0].text == _code()
    assert blocks[1].text == _TABLE
    for b in blocks:
        assert text[b.start : b.end] == b.text


def test_find_blocks_two_line_table_is_not_table():
    assert csm.find_blocks("| a | b |\n|---|---|\n\n본문") == []


def test_find_blocks_pipe_lines_inside_fence_are_not_table():
    text = f"{_FENCE}\n| a |\n| b |\n| c |\n{_FENCE}\n"
    blocks = csm.find_blocks(text)
    assert [b.kind for b in blocks] == ["code"]


def test_find_blocks_unclosed_fence_runs_to_end():
    text = f"앞\n{_FENCE}sql\nselect 1;\n그리고 계속"
    blocks = csm.find_blocks(text)
    assert len(blocks) == 1 and blocks[0].kind == "code"
    assert blocks[0].end == len(text)
    assert blocks[0].text.endswith("그리고 계속")


def test_find_blocks_indented_fence():
    text = f"- 항목\n   {_FENCE}\n   code\n   {_FENCE}\n"
    assert [b.kind for b in csm.find_blocks(text)] == ["code"]


# ---------------------------------------------------------------------------
# block_cut_stats
# ---------------------------------------------------------------------------


def test_block_cut_stats_whole_cut_oversize_and_whitespace():
    whole = _code("a = 1")
    cut = _code("b = 2\nc = 3")
    text = f"{whole}\n\n{cut}\n\n{_TABLE}"
    cut_a, cut_b = cut.split("\n", 2)[0:2], cut.split("\n", 2)[2]
    chunks = [
        f"설명\n{whole}\n",
        "\n".join(cut_a),  # 여는 펜스 + 첫 줄만
        cut_b,  # 나머지
        _TABLE.replace(" | ", "  |  "),  # 공백만 다르게 들어감
    ]
    stats = csm.block_cut_stats(text, chunks, max_block_chars=1500)
    code = stats["code"]
    assert (code["n_blocks"], code["n_oversize"], code["n_eligible"], code["n_cut"]) == (2, 0, 2, 1)
    assert code["cut_rate"] == 0.5
    assert code["cut_blocks"][0]["kind"] == "code"
    assert code["cut_blocks"][0]["start"] == text.index(cut)
    assert code["cut_blocks"][0]["length"] == len(cut)
    assert code["cut_blocks"][0]["head"] == cut[:60]
    table = stats["table"]
    assert (table["n_blocks"], table["n_cut"], table["cut_rate"]) == (1, 0, 0.0)


def test_block_cut_stats_oversize_excluded_from_denominator():
    big = _code("y = 0\n" * 50)
    small = _code("z = 1")
    text = f"{big}\n\n{small}"
    stats = csm.block_cut_stats(text, [small], max_block_chars=len(big) - 1)["code"]
    assert (stats["n_blocks"], stats["n_oversize"], stats["n_eligible"], stats["n_cut"]) == (2, 1, 1, 0)
    assert stats["cut_rate"] == 0.0


def test_block_cut_stats_no_blocks_rate_none():
    stats = csm.block_cut_stats("그냥 문장입니다.", ["그냥 문장입니다."], 1500)
    assert stats["code"]["n_blocks"] == 0 and stats["code"]["cut_rate"] is None
    assert stats["table"]["cut_rate"] is None


def test_block_cut_stats_all_oversize_rate_none():
    big = _code("y = 0\n" * 50)
    stats = csm.block_cut_stats(big, [big[:10]], max_block_chars=10)["code"]
    assert stats["n_eligible"] == 0 and stats["cut_rate"] is None and stats["n_oversize"] == 1


def test_merge_block_cut_stats_sums_and_recomputes_rate():
    a = csm.block_cut_stats(_code(), [], 1500)  # 1건 절단
    b = csm.block_cut_stats(_code(), [_code()], 1500)  # 0건 절단
    merged = csm.merge_block_cut_stats([a, b])
    assert merged["code"]["n_eligible"] == 2 and merged["code"]["n_cut"] == 1
    assert merged["code"]["cut_rate"] == 0.5
    assert merged["table"]["cut_rate"] is None


# ---------------------------------------------------------------------------
# source_match_stats
# ---------------------------------------------------------------------------


def test_source_match_stats_ok_joined_and_wrong_offset():
    source = "\n  첫째 문단.\n\n둘째 문단.\n\n셋째 문단.  \n"
    stripped = source.strip()
    ok = ("첫째 문단.", 0, len("첫째 문단."))
    joined = ("둘째 문단.\n셋째 문단.", stripped.index("둘째"), stripped.index("둘째") + 12)  # "\n"로 합쳐진 청크
    bad_offset = ("셋째 문단.", 0, 5)
    stats = csm.source_match_stats(source, [ok, joined, bad_offset])
    assert stats["n_chunks"] == 3
    assert stats["n_substring"] == 2  # joined는 원문의 부분 문자열이 아님
    assert stats["n_offset_ok"] == 1
    assert stats["substring_rate"] == pytest.approx(2 / 3)
    assert stats["offset_rate"] == pytest.approx(1 / 3)
    assert stats["failed_chunks"] == [1, 2]


def test_source_match_stats_empty():
    stats = csm.source_match_stats("", [])
    assert stats["n_chunks"] == 0 and stats["substring_rate"] is None and stats["failed_chunks"] == []


# ---------------------------------------------------------------------------
# commit_file_spans / git_context_stats
# ---------------------------------------------------------------------------

_HASH = "b18ae9013d11f9358ec642e20e2a7698ad460a00"
_COMMIT = (
    "Git Commit\n"
    f"commit_hash: {_HASH}\n"
    "short_hash: b18ae90\n"
    "\n"
    "Commit Message:\n"
    "feat: 재고 동기화 추가\n"
    "\n"
    "Changed Files and Diff:\n"
    "File: src/a.py\nChange Type: MODIFY\nAdditions: 1\nDeletions: 0\nPatch:\n+a\n"
    "\n"
    "File: src/b.py\nChange Type: ADD\nAdditions: 2\nDeletions: 0\nPatch:\n+b"
)


def _spans():
    return csm.commit_file_spans(_COMMIT, ["src/a.py", "src/b.py", "src/none.py"])


def test_commit_file_spans():
    spans = _spans()
    assert [s[0] for s in spans] == ["src/a.py", "src/b.py"]
    (_, a_start, a_end), (_, b_start, b_end) = spans
    assert _COMMIT[a_start:].startswith("File: src/a.py\nChange Type:")
    assert a_end == b_start
    assert b_end == len(_COMMIT)


def test_commit_file_spans_ignores_marker_in_message_and_handles_no_files():
    text = "Commit Message:\nFile: x.py\nChange Type: fake\n\nChanged Files and Diff:\nFile: x.py\nChange Type: MODIFY"
    spans = csm.commit_file_spans(text, ["x.py"])
    assert spans == [("x.py", text.index("Changed Files") + len("Changed Files and Diff:\n"), len(text))]
    assert csm.commit_file_spans(text, []) == []


def _chunk(embed, start, end, text=_COMMIT):
    return (embed, text[start:end], start, end)


def test_git_context_stats_head_and_file_chunks():
    spans = _spans()
    a_start = spans[0][1]
    head = _chunk("Git Commit\ncommit_hash: " + _HASH + "\nfeat: 재고 동기화 추가", 0, a_start)
    body_ok = _chunk("File: src/b.py 패치", spans[1][1], len(_COMMIT))
    body_bad = _chunk(f"{_HASH[:7]} feat: 재고 동기화 추가 +a", a_start, spans[1][1])
    stats = csm.git_context_stats(_COMMIT, _HASH, "b18ae90", "feat: 재고 동기화 추가", spans, [head, body_ok, body_bad])
    assert stats["n_chunks"] == 3
    assert stats["n_has_hash"] == 2  # head(전체 해시), body_bad(short hash만)
    assert stats["n_has_message"] == 2  # head, body_bad
    assert stats["n_file_applicable"] == 2  # head는 파일 구간과 겹치지 않아 해당 없음
    assert stats["n_has_file"] == 1  # body_ok만 경로 포함
    assert stats["n_full"] == 1  # head만 충족(파일 조건 해당 없음), body_ok는 해시 없음, body_bad는 경로 없음
    assert stats["n_unlocated"] == 0
    assert stats["file_rate"] == 0.5


def test_git_context_stats_n_full_counts_applicable_conditions_only():
    spans = _spans()
    head = _chunk("commit_hash: " + _HASH + " feat: 재고 동기화 추가", 0, spans[0][1])
    full = _chunk(f"{_HASH}\nfeat: 재고 동기화 추가\nFile: src/a.py", spans[0][1], spans[1][1])
    no_hash = _chunk("feat: 재고 동기화 추가 File: src/b.py", spans[1][1], len(_COMMIT))
    stats = csm.git_context_stats(_COMMIT, _HASH, None, "feat: 재고 동기화 추가", spans, [head, full, no_hash])
    assert stats["n_full"] == 2  # head(파일 조건 해당 없음), full
    assert stats["n_has_hash"] == 2
    assert stats["full_rate"] == pytest.approx(2 / 3)


def test_git_context_stats_short_hash_fallback_and_empty_message():
    spans = _spans()
    chunk = _chunk(f"{_HASH[:7]} File: src/a.py", spans[0][1], spans[1][1])
    # short_hash가 없으면 전체 해시의 앞 7자를 봅니다. 메시지 첫 줄이 비어 있으면 통과합니다.
    stats = csm.git_context_stats(_COMMIT, _HASH, None, "   ", spans, [chunk])
    assert (stats["n_has_hash"], stats["n_has_message"], stats["n_has_file"], stats["n_full"]) == (1, 1, 1, 1)
    # 해시가 없으면 실패
    chunk2 = _chunk("File: src/a.py", spans[0][1], spans[1][1])
    assert csm.git_context_stats(_COMMIT, _HASH, "b18ae90", "", spans, [chunk2])["n_has_hash"] == 0


def test_git_context_stats_locates_by_content_and_counts_unlocated():
    spans = _spans()
    content = _COMMIT[spans[1][1] : len(_COMMIT)]
    wrong_offset = ("File: src/b.py", content, 0, 3)  # 오프셋은 틀리지만 content는 원문에 있음
    nowhere = ("해시 없음", "원문에 없는 내용", 0, 5)
    stats = csm.git_context_stats(_COMMIT, _HASH, "b18ae90", "", spans, [wrong_offset, nowhere])
    assert stats["n_unlocated"] == 1
    assert stats["n_file_applicable"] == 1 and stats["n_has_file"] == 1  # 못 찾은 청크는 파일 조건 해당 없음


def test_merge_git_context_stats():
    spans = _spans()
    chunk = _chunk(f"{_HASH}\nfeat: 재고 동기화 추가\nFile: src/a.py", spans[0][1], spans[1][1])
    one = csm.git_context_stats(_COMMIT, _HASH, None, "feat: 재고 동기화 추가", spans, [chunk])
    merged = csm.merge_git_context_stats([one, one])
    assert merged["n_chunks"] == 2 and merged["n_full"] == 2 and merged["full_rate"] == 1.0


# ---------------------------------------------------------------------------
# length_stats / render
# ---------------------------------------------------------------------------


def test_length_stats():
    assert csm.length_stats([]) == {"n": 0, "min": None, "median": None, "max": None}
    assert csm.length_stats([5, 1, 3, 9]) == {"n": 4, "min": 1, "median": 4.0, "max": 9}


def _report() -> dict:
    code = csm.block_cut_stats(_code(), [], 1500)
    return {
        "doc_type_mode": "manifest",
        "block_max_chars": 1500,
        "block_cut": {
            "overall": csm.merge_block_cut_stats([code]),
            "by_group": {"long": csm.merge_block_cut_stats([code])},
        },
        "source_match": {"document": {**csm.source_match_stats("가나다", [("가나다", 0, 3)]), "n_failed": 0}},
        "git_context": None,
        "chunks": {
            "by_source": {
                "document": {
                    "n_docs": 1,
                    "n_chunks": 1,
                    "chunk_length": csm.length_stats([3]),
                    "chunks_per_doc": csm.length_stats([1]),
                }
            }
        },
        "docs": [
            {
                "doc_key": "doc-1",
                "source_kind": "document",
                "doc_group": "long",
                "n_chunks": 1,
                "chunk_length": csm.length_stats([3]),
                "source_match": csm.source_match_stats("가나다", [("가나다", 0, 3)]),
                "block_cut": code,
                "git_context": None,
            }
        ],
        "cut_blocks": [{"doc_key": "doc-1", "doc_group": "long", **code["code"]["cut_blocks"][0]}],
    }


def test_render_structure_markdown_tables_and_verbose():
    report = _report()
    plain = csm.render_structure_markdown(report)
    for title in ("블록 절단율", "원문 일치율", "Git 문맥 보유율", "청크 통계"):
        assert title in plain
    assert "| 전체 | 1 | 0 | 1/1 (100.0%) |" in plain
    assert "그룹:long" in plain
    assert "Git 청크가 없습니다." in plain
    assert "doc-1" not in plain and "잘린 블록" not in plain

    verbose = csm.render_structure_markdown(report, verbose=True)
    assert "문서별" in verbose and "doc-1" in verbose and "잘린 블록 (1건)" in verbose


# ---------------------------------------------------------------------------
# 순수 모듈
# ---------------------------------------------------------------------------


def test_module_has_no_app_or_scripts_imports():
    source = Path(csm.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import app\b|from app\b|from scripts\b|import scripts\b)", source, re.M)
