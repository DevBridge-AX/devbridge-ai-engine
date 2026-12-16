"""
마크다운·텍스트 청킹 v2 (순수 모듈).

모든 청크는 입력 text의 연속 조각입니다: text[char_start:char_end] == content. 입력을 strip하지 않으므로
오프셋은 넘겨받은 문자열 기준이고, 길이는 항상 max_size 이하입니다(한 줄이 더 길면 max_size에서 자름).
공백뿐인 청크는 없으며, 공백이 아닌 모든 글자는 어느 청크엔가 들어 있습니다.

마크다운(chunk_markdown_v2):
  1. 줄 단위로 블록을 나눕니다: 펜스 코드 블록, 표, ATX 헤더(펜스 밖), 빈 줄로 나뉜 문단.
  2. 헤더 레벨 스택으로 섹션과 section_path를 만듭니다.
  3. 섹션이 통째로 들어가면 한 청크, 아니면 블록 중간을 자르지 않고 max_size까지 묶습니다.
  4. 작은 섹션(max_size의 20% 미만)은 같은 부모 아래 다음 형제와, 헤더만 있는 섹션은 첫 하위 섹션과
     합칩니다(합친 구간이 max_size 이하일 때만). 합침은 첫 블록 시작부터 마지막 블록 끝까지 구간을 늘리는 것입니다.
  5. max_size를 넘는 블록: 코드는 블록 안 빈 줄 -> 줄 경계(겹침 없음), 표는 행 경계(이어지는 조각의
     chunk_metadata["table_header"]에 헤더 행+구분선), 문단은 문장 경계에서 한 문장씩 겹쳐 자릅니다.

텍스트(chunk_text_v2): v1 텍스트 분할(문단 -> 문장 -> 20% 미만 병합)과 같은 정책이지만 조각이 원문의 연속 구간입니다.
"""

import re
from dataclasses import dataclass

from app.core.rag.chunker import TEXT_CHUNK_SIZE, TEXT_OVERLAP, Chunk
from app.core.rag.format_detect import (
    is_fence_close,
    is_table_separator,
    parse_atx_header,
    parse_fence_open,
)

CHUNKER_VERSION = "v2"
# 이 비율 미만인 섹션/세그먼트는 이웃과 합치기를 시도한다.
SMALL_RATIO = 0.2
_SENTENCE_RE = re.compile(r"(?<=[.!?。])\s+")
_PARA_SPLIT_RE = re.compile(r"\n\s*\n")


@dataclass
class _Block:
    kind: str  # header / paragraph / code / table
    start: int
    end: int
    level: int = 0
    title: str = ""


@dataclass
class _Section:
    blocks: list[_Block]
    level: int
    parent: int | None
    path: list[str]

    @property
    def start(self) -> int:
        return self.blocks[0].start

    @property
    def end(self) -> int:
        return self.blocks[-1].end

    @property
    def header_only(self) -> bool:
        return len(self.blocks) == 1 and self.blocks[0].kind == "header"


@dataclass
class _Piece:
    start: int
    end: int
    path: list[str]
    table_header: str | None = None


# ---------------------------------------------------------------------------
# 공통 도우미
# ---------------------------------------------------------------------------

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


def _tlen(text: str, start: int, end: int) -> int:
    s, e = _trim(text, start, end)
    return max(0, e - s)


def _line_spans(text: str) -> list[tuple[int, int]]:
    """줄별 (시작, 개행 제외 끝) 오프셋."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for line in text.split("\n"):
        spans.append((pos, pos + len(line)))
        pos += len(line) + 1
    return spans


def _line_units(text: str, start: int, end: int, max_size: int) -> list[tuple[int, int]]:
    """줄 단위(개행 포함) 조각. max_size보다 긴 한 줄은 max_size자씩 자릅니다."""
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
        if cur is not None and _tlen(text, cur[0], e) <= max_size:
            cur = (cur[0], e)
            continue
        if cur is not None:
            spans.append(cur)
        cur = (s, e)
    if cur is not None:
        spans.append(cur)
    return spans


def _hard_cap(text: str, spans: list[tuple[int, int]], max_size: int) -> list[tuple[int, int]]:
    """안전장치: 다듬은 뒤에도 max_size를 넘는 구간은 max_size씩 자릅니다."""
    out: list[tuple[int, int]] = []
    for s, e in spans:
        s, e = _trim(text, s, e)
        while e - s > max_size:
            out.append((s, s + max_size))
            s += max_size
        if e > s:
            out.append((s, e))
    return out


# ---------------------------------------------------------------------------
# 마크다운: 블록 분해
# ---------------------------------------------------------------------------

def _scan_blocks(text: str, lines: list[tuple[int, int]]) -> list[_Block]:
    blocks: list[_Block] = []
    n = len(lines)

    def line(i: int) -> str:
        return text[lines[i][0] : lines[i][1]]

    def starts_block(i: int) -> bool:
        ln = line(i)
        return (
            parse_fence_open(ln) is not None
            or parse_atx_header(ln) is not None
            or ln.lstrip().startswith("|")
        )

    def add(kind: str, first: int, last: int, level: int = 0, title: str = "") -> None:
        start = lines[first][0]
        end = start + len(text[start : lines[last][1]].rstrip())
        blocks.append(_Block(kind, start, end, level, title))

    i = 0
    while i < n:
        ln = line(i)
        if not ln.strip():
            i += 1
            continue
        fence = parse_fence_open(ln)
        if fence is not None:
            j = i + 1
            while j < n and not is_fence_close(line(j), *fence):
                j += 1
            last = j if j < n else n - 1
            add("code", i, last)
            i = last + 1
            continue
        header = parse_atx_header(ln)
        if header is not None:
            add("header", i, i, header[0], header[1])
            i += 1
            continue
        if ln.lstrip().startswith("|"):
            j = i
            while j < n and line(j).lstrip().startswith("|"):
                j += 1
            add("table", i, j - 1)
            i = j
            continue
        j = i + 1
        while j < n and line(j).strip() and not starts_block(j):
            j += 1
        add("paragraph", i, j - 1)
        i = j
    return blocks


def _build_sections(blocks: list[_Block]) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, int]] = []  # (level, section index)
    titles: dict[int, str] = {}
    for b in blocks:
        if b.kind == "header":
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            parent = stack[-1][1] if stack else None
            path = [titles[idx] for _, idx in stack] + [b.title]
            sections.append(_Section([b], b.level, parent, path))
            idx = len(sections) - 1
            titles[idx] = b.title
            stack.append((b.level, idx))
        elif sections:
            sections[-1].blocks.append(b)
        else:
            sections.append(_Section([b], 0, None, []))
    return sections


# ---------------------------------------------------------------------------
# 마크다운: 큰 블록 분할
# ---------------------------------------------------------------------------

def _split_code(text: str, start: int, end: int, max_size: int) -> list[tuple[int, int]]:
    """코드 구간: 빈 줄 뒤 경계 -> 줄 경계 순으로 자릅니다(겹침 없음)."""
    line_units = _line_units(text, start, end, max_size)
    groups: list[list[tuple[int, int]]] = []
    prev_blank = False
    for s, e in line_units:
        blank = not text[s:e].strip()
        if groups and not (prev_blank and not blank):
            groups[-1].append((s, e))
        else:
            groups.append([(s, e)])
        prev_blank = blank
    atoms: list[tuple[int, int]] = []
    for group in groups:
        gs, ge = group[0][0], group[-1][1]
        if _tlen(text, gs, ge) <= max_size:
            atoms.append((gs, ge))
        else:
            atoms.extend(group)
    return _pack(text, atoms, max_size)


def _split_table(text: str, start: int, end: int, max_size: int) -> list[tuple[int, int]]:
    return _pack(text, _line_units(text, start, end, max_size), max_size)


def _table_header_text(text: str, block: _Block) -> str:
    rows = [r.strip() for r in text[block.start : block.end].split("\n")]
    head = rows[0] if rows else ""
    if len(rows) > 1 and is_table_separator(rows[1]):
        return head + "\n" + rows[1]
    return head


def _split_paragraph(text: str, start: int, end: int, max_size: int) -> list[tuple[int, int]]:
    """문단 구간: 문장 경계에서 자르고 한 문장을 겹칩니다. 문장이 너무 길면 줄 -> max_size 순으로 자릅니다."""
    seg = text[start:end]
    units: list[tuple[int, int, bool]] = []  # (시작, 끝, 겹침 허용)
    pos = 0
    bounds: list[tuple[int, int]] = []
    for m in _SENTENCE_RE.finditer(seg):
        bounds.append((pos, m.start()))
        pos = m.end()
    bounds.append((pos, len(seg)))
    for a, b in bounds:
        a, b = start + a, start + b
        a, b = _trim(text, a, b)
        if b <= a:
            continue
        if b - a <= max_size:
            units.append((a, b, True))
        else:
            for x, y in _pack(text, _line_units(text, a, b, max_size), max_size):
                x, y = _trim(text, x, y)
                if y > x:
                    units.append((x, y, False))

    spans: list[tuple[int, int]] = []
    k = len(units)
    i = 0
    while i < k:
        j = i
        while j + 1 < k and units[j + 1][1] - units[i][0] <= max_size:
            j += 1
        spans.append((units[i][0], units[j][1]))
        if j == k - 1:
            break
        if j > i and units[j][2] and units[j + 1][1] - units[j][0] <= max_size:
            i = j  # 마지막 문장을 다음 조각 앞에 겹친다
        else:
            i = j + 1
    return spans


def _split_block(text: str, block: _Block, region_start: int, max_size: int, path: list[str]) -> list[_Piece]:
    if block.kind == "code":
        spans = _split_code(text, region_start, block.end, max_size)
    elif block.kind == "table":
        spans = _split_table(text, region_start, block.end, max_size)
    else:
        spans = _split_paragraph(text, region_start, block.end, max_size)
    header = _table_header_text(text, block) if block.kind == "table" else None
    pieces: list[_Piece] = []
    for s, e in spans:
        s, e = _trim(text, s, e)
        if e <= s:
            continue
        pieces.append(_Piece(s, e, path, header if header and s > block.start else None))
    return pieces


def _pack_section(text: str, section: _Section, max_size: int) -> list[_Piece]:
    """통째로 들어가지 않는 섹션을 블록 경계로 묶고, 큰 블록은 종류별 규칙으로 자릅니다."""
    pieces: list[_Piece] = []
    cur: _Piece | None = None
    cur_header_only = False
    path = section.path
    for b in section.blocks:
        if b.end - b.start > max_size:
            region_start = b.start
            if cur is not None and cur_header_only:
                region_start = cur.start  # 헤더만 든 조각은 큰 블록 첫 조각에 붙인다
            elif cur is not None:
                pieces.append(cur)
            sub = _split_block(text, b, region_start, max_size, path)
            if not sub:
                cur, cur_header_only = None, False
                continue
            pieces.extend(sub[:-1])
            cur, cur_header_only = sub[-1], False
            continue
        if cur is not None and b.end - cur.start <= max_size:
            cur.end = b.end
            cur_header_only = False
        else:
            if cur is not None:
                pieces.append(cur)
            cur = _Piece(b.start, b.end, path)
            cur_header_only = b.kind == "header"
    if cur is not None:
        pieces.append(cur)
    return pieces


def _common_prefix(paths: list[list[str]]) -> list[str]:
    prefix = list(paths[0])
    for p in paths[1:]:
        k = 0
        while k < len(prefix) and k < len(p) and prefix[k] == p[k]:
            k += 1
        prefix = prefix[:k]
    return prefix


def _plan_markdown(text: str, sections: list[_Section], max_size: int) -> list[_Piece]:
    threshold = max_size * SMALL_RATIO
    pieces: list[_Piece] = []
    n = len(sections)
    i = 0
    while i < n:
        first = last = i
        cs, ce = sections[i].start, sections[i].end
        if ce - cs > max_size:
            pieces.extend(_pack_section(text, sections[i], max_size))
            i += 1
            continue
        while last + 1 < n:
            cur = sections[last]
            if not ((ce - cs) < threshold or cur.header_only):
                break
            nxt = sections[last + 1]
            sibling = nxt.parent == cur.parent
            # 작은 섹션(본문이 없거나 짧은 소개뿐인 상위 섹션)은 바로 이어지는 첫 하위 섹션과도 합친다.
            child = nxt.parent == last
            if not (sibling or child) or nxt.end - cs > max_size:
                break
            last += 1
            ce = nxt.end
        path = _common_prefix([s.path for s in sections[first : last + 1]])
        pieces.append(_Piece(cs, ce, path))
        i = last + 1
    return pieces


# ---------------------------------------------------------------------------
# 공개 API
# ---------------------------------------------------------------------------

def chunk_markdown_v2(text: str, max_size: int = TEXT_CHUNK_SIZE) -> list[Chunk]:
    """마크다운을 헤더 섹션·블록 경계로 청킹합니다(모듈 설명 참고)."""
    if not text.strip():
        return []
    lines = _line_spans(text)
    blocks = _scan_blocks(text, lines)
    sections = _build_sections(blocks)
    pieces = _plan_markdown(text, sections, max_size)

    chunks: list[Chunk] = []
    for piece in pieces:
        for s, e in _hard_cap(text, [(piece.start, piece.end)], max_size):
            inside = [b for b in blocks if b.start < e and b.end > s]
            kinds = sorted({b.kind for b in inside})
            meta = {
                "chunk_index": len(chunks),
                "char_start": s,
                "char_end": e,
                "chunker_version": CHUNKER_VERSION,
                "format": "markdown",
                "section_path": list(piece.path),
                "section_titles": [b.title for b in blocks if b.kind == "header" and b.start >= s and b.end <= e],
                "block_types": kinds,
            }
            if piece.table_header is not None:
                meta["table_header"] = piece.table_header
            chunks.append(Chunk(content=text[s:e], chunk_metadata=meta))
    return chunks


def _text_segments(text: str, max_size: int) -> list[tuple[int, int]]:
    """v1 _split_text와 같은 정책의 세그먼트 구간: 문단, 크기를 넘는 문단은 문장."""
    segments: list[tuple[int, int]] = []
    pos = 0
    paras: list[tuple[int, int]] = []
    for m in _PARA_SPLIT_RE.finditer(text):
        paras.append((pos, m.start()))
        pos = m.end()
    paras.append((pos, len(text)))
    for a, b in paras:
        a, b = _trim(text, a, b)
        a += len(text[a:b]) - len(text[a:b].lstrip())  # 문단 앞쪽 들여쓰기도 v1처럼 제거
        if b <= a:
            continue
        if b - a <= max_size:
            segments.append((a, b))
            continue
        seg = text[a:b]
        p = 0
        sentence_bounds: list[tuple[int, int]] = []
        for m in _SENTENCE_RE.finditer(seg):
            sentence_bounds.append((p, m.start()))
            p = m.end()
        sentence_bounds.append((p, len(seg)))
        for x, y in sentence_bounds:
            if seg[x:y].strip():
                segments.append((a + x, a + y))
    return segments


def _merge_small(segments: list[tuple[int, int]], max_size: int) -> list[tuple[int, int]]:
    threshold = max_size * SMALL_RATIO
    merged: list[tuple[int, int]] = []
    for s, e in segments:
        if merged:
            ps, pe = merged[-1]
            fits = e - ps <= max_size
            if fits and ((e - s) < threshold or (pe - ps) < threshold):
                merged[-1] = (ps, e)
                continue
        merged.append((s, e))
    return merged


def chunk_text_v2(text: str, max_size: int = TEXT_CHUNK_SIZE) -> list[Chunk]:
    """일반 텍스트를 v1과 같은 정책(문단, 문장, 작은 조각 병합)으로 나누되 조각을 원문의 연속 구간으로 만듭니다."""
    if not text.strip():
        return []
    merged = _merge_small(_text_segments(text, max_size), max_size)

    spans: list[tuple[int, int]] = []
    overlap = min(TEXT_OVERLAP, max_size // 2)
    for s, e in merged:
        if e - s <= max_size:
            spans.append((s, e))
            continue
        pos = s
        while pos < e:
            end = min(pos + max_size, e)
            spans.append((pos, end))
            if end == e:
                break
            pos += max_size - overlap

    chunks: list[Chunk] = []
    for s, e in _hard_cap(text, spans, max_size):
        chunks.append(
            Chunk(
                content=text[s:e],
                chunk_metadata={
                    "chunk_index": len(chunks),
                    "char_start": s,
                    "char_end": e,
                    "chunker_version": CHUNKER_VERSION,
                    "format": "text",
                    "section_path": [],
                    "section_titles": [],
                    "block_types": ["paragraph"],
                },
            )
        )
    return chunks
