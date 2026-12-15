"""Git 청킹 v2(app/core/rag/git_chunker.py) 단위 테스트."""

from datetime import datetime, timezone

from app.core.rag.git_chunker import GitFileBlock, chunk_commit_v2
from app.pipelines.git_ingestion import (
    _build_commit_text,
    _build_diff_text,
    _format_changed_file,
)
from app.schemas.ingestion import CommitData, GitChangedFileData

MAX = 800
MARKER = "Changed Files and Diff:"


def _file(path, patch="", summary="", change="MODIFIED"):
    return GitChangedFileData(
        file_path=path, change_type=change, additions=1, deletions=0,
        patch=patch, diff_summary=summary,
    )


def _commit(files, message="feat: 테스트 커밋"):
    return CommitData(
        commit_hash="a" * 40, short_hash="aaaaaaa", author_name="dev",
        author_email="dev@example.com", message=message,
        committed_at=datetime(2026, 1, 1, tzinfo=timezone.utc), branch_name="main",
        changed_files=files,
    )


def _run(commit, max_size=MAX):
    text = _build_commit_text(commit)
    body_start = len(text) - len(_build_diff_text(commit))
    blocks = [GitFileBlock(f.file_path, f.change_type, _format_changed_file(f)) for f in commit.changed_files]
    return text, chunk_commit_v2(text, body_start, blocks, max_size), blocks


def _hunk(n, lines=3, width=30):
    body = "\n".join("+" + f"h{n}l{i}".ljust(width, "x") for i in range(lines))
    return f"@@ -{n},1 +{n},{lines} @@\n{body}"


def _check_invariants(text, chunks, max_size=MAX):
    prev_end = 0
    covered = [False] * len(text)
    for i, c in enumerate(chunks):
        m = c.chunk_metadata
        assert m["chunk_index"] == i
        assert text[m["char_start"]:m["char_end"]] == c.content
        assert m["char_start"] >= prev_end  # 겹침 없음, 위치 순
        prev_end = m["char_end"]
        assert len(c.content) <= max_size
        assert not c.content.startswith("\n") and not c.content.endswith("\n")
        for k in range(m["char_start"], m["char_end"]):
            covered[k] = True
    marker_at = text.find(MARKER)
    for k, ch in enumerate(text):
        if marker_at <= k < marker_at + len(MARKER):
            assert not covered[k]
        elif not ch.isspace():
            assert covered[k], (k, ch)


def test_multi_file_one_chunk_per_file():
    commit = _commit([_file("a.py", "@@ -1 +1 @@\n+" + "a" * 300), _file("b.py", "@@ -1 +1 @@\n+" + "b" * 300)])
    text, chunks, _ = _run(commit)
    assert [c.chunk_metadata["file_paths"] for c in chunks] == [[], ["a.py"], ["b.py"]]
    assert chunks[0].content.startswith("Git Commit")
    assert MARKER not in chunks[0].content
    assert chunks[1].content.startswith("File: a.py")
    assert chunks[1].chunk_metadata["change_types"] == ["MODIFIED"]
    assert chunks[1].chunk_metadata["hunk_index"] == 0
    assert chunks[0].chunk_metadata["hunk_index"] is None
    assert all(c.chunk_metadata["chunker_version"] == "v2" for c in chunks)
    _check_invariants(text, chunks)


def test_small_files_merge_forward():
    commit = _commit([_file("a.py", "+a"), _file("b.py", "+b"), _file("c.py", "+" + "c" * 600)])
    text, chunks, _ = _run(commit)
    # a+b는 합쳐지고(a < 20%, 합쳐도 800 이내), b도 작아 c까지 시도하지만 800을 넘어 멈춘다.
    assert chunks[1].chunk_metadata["file_paths"] == ["a.py", "b.py"]
    assert chunks[1].chunk_metadata["hunk_index"] is None
    assert chunks[2].chunk_metadata["file_paths"] == ["c.py"]
    _check_invariants(text, chunks)


def test_small_file_not_merged_when_exceeding_size_or_next_oversized():
    commit = _commit([_file("a.py", "+a"), _file("b.py", "+" + "b" * 700)])
    text, chunks, _ = _run(commit)
    assert [c.chunk_metadata["file_paths"] for c in chunks[1:]] == [["a.py"], ["b.py"]]
    _check_invariants(text, chunks)

    big = "\n".join(_hunk(i, lines=8) for i in range(8))
    commit = _commit([_file("a.py", "+a"), _file("big.py", big)])
    text, chunks, _ = _run(commit)
    assert chunks[1].chunk_metadata["file_paths"] == ["a.py"]
    assert chunks[2].chunk_metadata["file_paths"] == ["big.py"]
    _check_invariants(text, chunks)


def test_trailing_small_block_stays_alone():
    commit = _commit([_file("a.py", "+" + "a" * 600), _file("b.py", "+b")])
    text, chunks, _ = _run(commit)
    assert [c.chunk_metadata["file_paths"] for c in chunks[1:]] == [["a.py"], ["b.py"]]
    _check_invariants(text, chunks)


def test_long_patch_split_on_hunk_boundaries():
    patch = "\n".join(_hunk(i, lines=4) for i in range(10))
    commit = _commit([_file("big.py", patch)])
    text, chunks, _ = _run(commit)
    file_chunks = chunks[1:]
    assert len(file_chunks) > 1
    assert [c.chunk_metadata["part"] for c in file_chunks] == list(range(len(file_chunks)))
    assert chunks[0].chunk_metadata["part"] is None
    for c in file_chunks[1:]:
        assert c.content.startswith("@@")
    assert file_chunks[0].content.startswith("File: big.py")
    assert file_chunks[1].chunk_metadata["hunk_index"] > 0
    _check_invariants(text, chunks)


def test_hunk_larger_than_max_split_on_lines_and_next_hunk_appended():
    huge = "@@ -1,1 +1,60 @@\n" + "\n".join("+" + f"line{i}".ljust(40, "y") for i in range(60))
    commit = _commit([_file("big.py", huge + "\n" + _hunk(9, lines=1))])
    text, chunks, _ = _run(commit)
    file_chunks = chunks[1:]
    assert len(file_chunks) >= 3
    for c in file_chunks:
        assert len(c.content) <= MAX
    # 마지막 부분 조각은 열려 있어 뒤 hunk가 함께 들어간다.
    assert "@@ -9,1" in file_chunks[-1].content
    assert not file_chunks[-1].content.startswith("@@ -9")
    # hunk 중간에서 시작한 조각은 이어지는 hunk(0)를, 새 hunk가 시작하는 조각은 그 hunk를 가리킨다.
    # 파일 머리말은 첫 hunk의 앞부분과 한 청크가 된다(머리말만 든 청크를 만들지 않음).
    assert file_chunks[0].content.startswith("File: big.py") and "@@ -1,1" in file_chunks[0].content
    assert file_chunks[0].chunk_metadata["hunk_index"] == 0
    # hunk 중간에서 시작한 조각은 첫 줄이 속한 hunk(0)를 가리킨다.
    for c in file_chunks[1:]:
        assert c.content.startswith("+line")
        assert c.chunk_metadata["hunk_index"] == 0
    _check_invariants(text, chunks)


def test_single_over_long_line_hard_cut():
    commit = _commit([_file("min.js", "@@ -1 +1 @@\n+" + "z" * 2500)])
    text, chunks, _ = _run(commit)
    assert all(len(c.content) <= MAX for c in chunks)
    assert len(chunks) >= 4
    _check_invariants(text, chunks)


def test_long_commit_message_header_split():
    message = "\n".join(f"- 변경 사항 {i}: " + "설명" * 20 for i in range(40))
    commit = _commit([_file("a.py", "+a")], message=message)
    text, chunks, _ = _run(commit)
    headers = [c for c in chunks if not c.chunk_metadata["file_paths"]]
    assert len(headers) > 1
    assert [c.chunk_metadata["part"] for c in headers] == list(range(len(headers)))
    assert all(c.content.endswith(("설명", "설명설명")) or c.content[-1] != "\n" for c in headers)
    _check_invariants(text, chunks)


def test_last_block_trailing_whitespace_stripped():
    commit = _commit([_file("a.py", "+a\n\n  \n"), _file("b.py", "+" + "b" * 600 + "\n\n\n")])
    text, chunks, _ = _run(commit)
    assert text.endswith("b")
    assert chunks[-1].content.endswith("b")
    _check_invariants(text, chunks)


def test_unlocatable_block_returns_none():
    commit = _commit([_file("a.py", "+a"), _file("b.py", "+b")])
    text = _build_commit_text(commit)
    body_start = len(text) - len(_build_diff_text(commit))
    blocks = [GitFileBlock("a.py", "MODIFIED", "File: other"), GitFileBlock("b.py", "MODIFIED", "x")]
    assert chunk_commit_v2(text, body_start, blocks) is None
    # 본문 시작 오프셋이 어긋나도 None
    good = [GitFileBlock(f.file_path, f.change_type, _format_changed_file(f)) for f in commit.changed_files]
    assert chunk_commit_v2(text, body_start + 1, good) is None


def test_empty_file_blocks_returns_none():
    assert chunk_commit_v2("Git Commit\n\nbody", 5, []) is None
