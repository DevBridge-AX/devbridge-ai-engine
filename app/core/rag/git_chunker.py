"""
Git 커밋 청킹 v2 (순수 모듈).

커밋 텍스트(app/pipelines/git_ingestion.py::_build_commit_text 결과)를 파일 경계로 나눕니다.
  - 헤더(커밋 메타 + 메시지) 청크, 파일 블록 청크로 구성하며 오버랩 윈도우는 쓰지 않습니다.
  - 작은 파일 블록은 다음 블록과 합치고, 큰 파일 블록은 hunk(`@@`) 경계로 나눕니다.
  - 모든 청크는 commit_text[char_start:char_end] == content 를 만족하고 서로 겹치지 않습니다.

설정이나 파이프라인 모듈에 의존하지 않으며, 임베딩 입력에 붙일 문맥은 호출자가 만듭니다.
"""

import re
from dataclasses import dataclass

from app.core.rag.chunker import CODE_CHUNK_SIZE, Chunk

CHUNKER_VERSION = "v2"
# 이 비율 미만인 블록은 다음 블록과 합치기를 시도한다.
SMALL_BLOCK_RATIO = 0.2
_FILES_MARKER = "Changed Files and Diff:"
_HUNK_RE = re.compile(r"^@@", re.MULTILINE)


@dataclass(frozen=True)
class GitFileBlock:
    file_path: str
    change_type: str | None
    text: str  # git_ingestion._format_changed_file() 출력과 동일


def chunk_commit_v2(
    commit_text: str,
    body_start: int,
    file_blocks: list[GitFileBlock],
    max_size: int = CODE_CHUNK_SIZE,
) -> list[Chunk] | None:
    """커밋 텍스트를 헤더/파일 단위 청크로 나눕니다. 블록 위치를 확인할 수 없으면 None(호출자가 v1로 대체)."""
    if not file_blocks:
        return None

    spans = _locate_blocks(commit_text, body_start, file_blocks)
    if spans is None:
        return None

    # (start, end, part 번호 또는 None) 형태의 청크 후보를 위치 순으로 만든다.
    pieces: list[tuple[int, int, int | None]] = []

    header_end = commit_text.rfind(_FILES_MARKER, 0, body_start)
    if header_end < 0:
        header_end = body_start
    pieces += _with_parts(_split_region(commit_text, 0, header_end, max_size))

    hunk_starts: list[list[int]] = []
    for (bs, be) in spans:
        hunk_starts.append([bs + m.start() for m in _HUNK_RE.finditer(commit_text[bs:be])])

    i, n = 0, len(spans)
    while i < n:
        bs, be = spans[i]
        if _length(commit_text, bs, be) > max_size:
            pieces += _with_parts(_split_oversized(commit_text, bs, be, max_size))
            i += 1
            continue
        cur_s, cur_e = bs, be
        j = i
        while (
            _length(commit_text, cur_s, cur_e) < max_size * SMALL_BLOCK_RATIO
            and j + 1 < n
            and _length(commit_text, *spans[j + 1]) <= max_size
            and _length(commit_text, cur_s, spans[j + 1][1]) <= max_size
        ):
            j += 1
            cur_e = spans[j][1]
        pieces.append((cur_s, cur_e, None))
        i = j + 1

    chunks: list[Chunk] = []
    for start, end, part in pieces:
        start, end = _trim(commit_text, start, end)
        if end <= start:
            continue
        overlap = [
            k for k, (bs, be) in enumerate(spans) if bs < end and start < be
        ]
        hunk_index = None
        if len(overlap) == 1:
            # 청크 첫 줄이 속한 hunk(이어지는 조각 포함), 없으면 청크 안에서 시작하는 첫 hunk.
            starts = hunk_starts[overlap[0]]
            at_or_before = [idx for idx, h in enumerate(starts) if h <= start]
            inside = [idx for idx, h in enumerate(starts) if start < h < end]
            if at_or_before:
                hunk_index = at_or_before[-1]
            elif inside:
                hunk_index = inside[0]
        chunks.append(
            Chunk(
                content=commit_text[start:end],
                chunk_metadata={
                    "chunk_index": len(chunks),
                    "char_start": start,
                    "char_end": end,
                    "chunker_version": CHUNKER_VERSION,
                    "file_paths": [file_blocks[k].file_path for k in overlap],
                    "change_types": [file_blocks[k].change_type for k in overlap],
                    "hunk_index": hunk_index,
                    "part": part,
                },
            )
        )
    return chunks


def _locate_blocks(
    text: str, body_start: int, blocks: list[GitFileBlock]
) -> list[tuple[int, int]] | None:
    """각 블록의 (시작, 끝) 오프셋. 마지막 블록은 .strip()으로 꼬리 공백이 없을 수 있다."""
    spans: list[tuple[int, int]] = []
    pos = body_start
    last = len(blocks) - 1
    for idx, block in enumerate(blocks):
        expected = block.text.rstrip() if idx == last else block.text
        if pos < 0 or not text.startswith(expected, pos):
            return None
        spans.append((pos, pos + len(expected)))
        pos += len(expected) + 2  # 블록 사이 구분자 "\n\n"
    if spans[-1][1] != len(text):
        return None
    return spans


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """양끝의 빈 줄/공백을 줄입니다(앞쪽은 빈 줄 단위로만 제거해 들여쓰기를 보존)."""
    while start < end:
        nl = text.find("\n", start, end)
        if nl < 0 or text[start:nl].strip():
            break
        start = nl + 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _length(text: str, start: int, end: int) -> int:
    s, e = _trim(text, start, end)
    return max(0, e - s)


def _with_parts(spans: list[tuple[int, int]]) -> list[tuple[int, int, int | None]]:
    if len(spans) == 1:
        return [(spans[0][0], spans[0][1], None)]
    return [(s, e, k) for k, (s, e) in enumerate(spans)]


def _split_region(text: str, start: int, end: int, max_size: int) -> list[tuple[int, int]]:
    """크기 이내면 그대로, 넘으면 줄 단위로 채워 나눕니다."""
    if _length(text, start, end) <= max_size:
        return [(start, end)]
    return _pack(text, _line_units(text, start, end, max_size), max_size)


def _line_units(text: str, start: int, end: int, max_size: int) -> list[tuple[int, int]]:
    """줄 단위(개행 포함) 조각. max_size보다 긴 한 줄은 max_size자씩 하드컷합니다."""
    units: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        nl = text.find("\n", pos, end)
        line_end = end if nl < 0 else nl + 1
        body_end = line_end - 1 if nl >= 0 else line_end
        if body_end - pos > max_size:
            cut = pos
            while body_end - cut > max_size:
                units.append((cut, cut + max_size))
                cut += max_size
            units.append((cut, line_end))
        else:
            units.append((pos, line_end))
        pos = line_end
    return units


def _pack(text: str, units: list[tuple[int, int]], max_size: int) -> list[tuple[int, int]]:
    """연속한 조각을 max_size 이내로 탐욕적으로 묶습니다."""
    spans: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    for s, e in units:
        if cur is not None and _length(text, cur[0], e) <= max_size:
            cur = (cur[0], e)
            continue
        if cur is not None:
            spans.append(cur)
        cur = (s, e)
    if cur is not None:
        spans.append(cur)
    return spans


def _split_oversized(text: str, start: int, end: int, max_size: int) -> list[tuple[int, int]]:
    """큰 파일 블록을 hunk 경계로 나눕니다. 조각 0은 첫 hunk 이전(헤더/요약/Patch:), 이후는 hunk 하나씩."""
    cuts = [start] + [
        start + m.start() for m in _HUNK_RE.finditer(text[start:end]) if m.start() > 0
    ]
    pieces = list(zip(cuts, cuts[1:] + [end]))

    spans: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    for ps, pe in pieces:
        if cur is not None and _length(text, cur[0], pe) <= max_size:
            cur = (cur[0], pe)
            continue
        if _length(text, ps, pe) <= max_size:
            if cur is not None:
                spans.append(cur)
            cur = (ps, pe)
            continue
        # 혼자서도 크기를 넘는 조각은 줄 단위로 채운다. 열려 있던 조각(파일 머리말 등)이 있으면 거기서부터 이어
        # 채워 머리말만 든 작은 청크가 생기지 않게 하고, 마지막 조각은 열어 두어 뒤따르는 hunk가 들어갈 수 있게 한다.
        units = _line_units(text, ps, pe, max_size)
        if cur is not None:
            units = [cur] + units
        sub = _pack(text, units, max_size)
        spans.extend(sub[:-1])
        cur = sub[-1]
    if cur is not None:
        spans.append(cur)
    return spans
