"""
청크 구조 지표 (순수 모듈).

청킹 결과가 문서의 구조(코드 블록, 표)를 얼마나 보존하는지, 청크가 원문과 어긋나지 않는지,
Git 청크의 임베딩 입력에 검색 단서(커밋 해시, 메시지, 파일 경로)가 있는지를 API 호출 없이 계산합니다.
표준 라이브러리만 import하며 app, scripts, 파일, DB, 네트워크에 접근하지 않습니다.
청커·임베딩 입력을 만드는 쪽은 호출자(scripts/eval/rag_docset.py의 structure_report)가 담당합니다.

Git 커밋 텍스트의 파일 구간 형식(app/pipelines/git_ingestion.py의 _build_commit_text / _build_diff_text):
    ...머리말과 커밋 메시지...
    Changed Files and Diff:
    File: <경로>
    Change Type: ...
    (이하 파일별 구간이 빈 줄 하나로 이어짐)
각 구간은 "File: <경로>\\nChange Type:"으로 시작해 다음 파일 구간 시작 직전(마지막은 텍스트 끝)까지입니다.
"""

import re
import statistics
from dataclasses import dataclass

_BLOCK_KINDS = ("code", "table")
_DIFF_MARKER = "Changed Files and Diff:"
_HEAD_CHARS = 60


def normalize_ws(text: str) -> str:
    """연속된 공백(개행·탭 포함)을 공백 하나로 줄이고 앞뒤를 자릅니다."""
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Block:
    kind: str  # "code" / "table"
    start: int
    end: int
    text: str


def find_blocks(text: str) -> list[Block]:
    """텍스트에서 코드 블록과 표를 찾아 시작 위치 순서로 반환합니다.

    code: 줄의 lstrip()이 ```로 시작하는 여는 줄부터 닫는 펜스 줄까지(닫히지 않으면 문서 끝까지).
    table: 펜스 바깥에서 |로 시작하는 줄이 3줄 이상 연속된 구간.
    """
    blocks: list[Block] = []
    lines = text.split("\n")
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1

    def line_end(i: int) -> int:
        return offsets[i] + len(lines[i])

    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].lstrip()
        if stripped.startswith("```"):
            j = i + 1
            while j < n and not lines[j].lstrip().startswith("```"):
                j += 1
            if j < n:
                end = line_end(j)
                next_i = j + 1
            else:
                end = len(text)
                next_i = n
            blocks.append(Block("code", offsets[i], end, text[offsets[i] : end]))
            i = next_i
            continue
        if stripped.startswith("|"):
            j = i
            while j < n and lines[j].lstrip().startswith("|") and not lines[j].lstrip().startswith("```"):
                j += 1
            if j - i >= 3:
                end = line_end(j - 1)
                blocks.append(Block("table", offsets[i], end, text[offsets[i] : end]))
            i = j
            continue
        i += 1
    return blocks


def block_cut_stats(text: str, chunk_contents: list[str], max_block_chars: int) -> dict:
    """블록이 청크 경계에서 잘렸는지(어느 청크에도 통째로 들어 있지 않은지) kind별로 셉니다.

    길이가 max_block_chars를 넘는 블록은 어떤 청크에도 들어갈 수 없으므로 분모에서 빼고 n_oversize로만 셉니다.
    포함 여부는 공백 정규화 후 비교합니다. cut_blocks는 상세 확인용입니다(kind, start, length, head).
    """
    normalized_chunks = [normalize_ws(c) for c in chunk_contents]
    blocks = find_blocks(text)
    result: dict[str, dict] = {}
    for kind in _BLOCK_KINDS:
        of_kind = [b for b in blocks if b.kind == kind]
        n_oversize = 0
        n_cut = 0
        cut_blocks: list[dict] = []
        for block in of_kind:
            if len(block.text) > max_block_chars:
                n_oversize += 1
                continue
            needle = normalize_ws(block.text)
            if any(needle in chunk for chunk in normalized_chunks):
                continue
            n_cut += 1
            cut_blocks.append(
                {
                    "kind": kind,
                    "start": block.start,
                    "length": len(block.text),
                    "head": block.text[:_HEAD_CHARS],
                }
            )
        n_eligible = len(of_kind) - n_oversize
        result[kind] = {
            "n_blocks": len(of_kind),
            "n_oversize": n_oversize,
            "n_eligible": n_eligible,
            "n_cut": n_cut,
            "cut_rate": n_cut / n_eligible if n_eligible else None,
            "cut_blocks": cut_blocks,
        }
    return result


def merge_block_cut_stats(stats_list: list[dict]) -> dict:
    """block_cut_stats 결과 여러 건을 kind별로 합산합니다(cut_rate는 합계로 다시 계산, cut_blocks는 이어 붙임)."""
    merged: dict[str, dict] = {}
    for kind in _BLOCK_KINDS:
        parts = [s[kind] for s in stats_list]
        n_eligible = sum(p["n_eligible"] for p in parts)
        n_cut = sum(p["n_cut"] for p in parts)
        merged[kind] = {
            "n_blocks": sum(p["n_blocks"] for p in parts),
            "n_oversize": sum(p["n_oversize"] for p in parts),
            "n_eligible": n_eligible,
            "n_cut": n_cut,
            "cut_rate": n_cut / n_eligible if n_eligible else None,
            "cut_blocks": [b for p in parts for b in p["cut_blocks"]],
        }
    return merged


def source_match_stats(
    source_text: str, chunks: list[tuple[str, int | None, int | None]], strip: bool = True
) -> dict:
    """청크가 원문과 어긋나지 않는지 봅니다. chunks는 (content, char_start, char_end) 목록입니다.

    chunk_document는 text.strip() 기준으로 오프셋을 기록하므로 stripped = source_text.strip()으로 비교합니다.
    strip=False면 source_text를 그대로 기준으로 삼습니다(원문 기준 오프셋을 기록하는 청커 v2용).
    (a) content가 stripped의 부분 문자열인가, (b) stripped[char_start:char_end]가 content와 같은가.
    """
    stripped = source_text.strip() if strip else source_text
    n_substring = 0
    n_offset_ok = 0
    failed: list[int] = []
    for index, (content, start, end) in enumerate(chunks):
        in_text = content in stripped
        offset_ok = start is not None and end is not None and stripped[start:end] == content
        n_substring += in_text
        n_offset_ok += offset_ok
        if not (in_text and offset_ok):
            failed.append(index)
    n = len(chunks)
    return {
        "n_chunks": n,
        "n_substring": n_substring,
        "n_offset_ok": n_offset_ok,
        "substring_rate": n_substring / n if n else None,
        "offset_rate": n_offset_ok / n if n else None,
        "failed_chunks": failed,
    }


def merge_source_match_stats(stats_list: list[dict]) -> dict:
    """source_match_stats 결과 여러 건을 합산합니다(failed_chunks는 합산하지 않음)."""
    n = sum(s["n_chunks"] for s in stats_list)
    n_substring = sum(s["n_substring"] for s in stats_list)
    n_offset_ok = sum(s["n_offset_ok"] for s in stats_list)
    return {
        "n_chunks": n,
        "n_substring": n_substring,
        "n_offset_ok": n_offset_ok,
        "substring_rate": n_substring / n if n else None,
        "offset_rate": n_offset_ok / n if n else None,
        "n_failed": sum(len(s["failed_chunks"]) for s in stats_list),
    }


def commit_file_spans(commit_text: str, paths: list[str]) -> list[tuple[str, int, int]]:
    """커밋 텍스트에서 파일별 구간 (path, start, end)를 뽑습니다. 오프셋은 commit_text.strip() 기준입니다.

    "File: <경로>\\nChange Type:"으로 시작하는 구간을 paths 순서대로 앞에서부터 찾고(같은 경로가 반복돼도 순서대로),
    각 구간은 다음 파일 구간 시작 직전(마지막은 텍스트 끝)까지입니다. 텍스트에서 찾지 못한 경로는 건너뜁니다.
    "Changed Files and Diff:" 줄이 있으면 그 뒤에서부터 찾아 메시지 본문에 같은 문구가 있어도 속지 않습니다.
    """
    text = commit_text.strip()
    cursor = text.find(_DIFF_MARKER)
    cursor = 0 if cursor == -1 else cursor + len(_DIFF_MARKER)
    starts: list[tuple[str, int]] = []
    for path in paths:
        marker = f"File: {path}\nChange Type:"
        found = text.find(marker, cursor)
        if found == -1:
            continue
        starts.append((path, found))
        cursor = found + len(marker)
    spans = []
    for i, (path, start) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(text)
        spans.append((path, start, end))
    return spans


def git_context_stats(
    commit_text: str,
    commit_hash: str,
    short_hash: str | None,
    message_first_line: str,
    file_spans: list[tuple[str, int, int]],
    chunks: list[tuple[str, str, int | None, int | None]],
) -> dict:
    """한 커밋의 청크들이 임베딩 입력에 검색 단서를 담고 있는지 셉니다.

    chunks는 (embed_input, content, char_start, char_end) 목록이고 commit_text는 commit_text.strip() 기준으로 봅니다.
    조건: (1) 전체 해시 또는 short hash(없으면 전체 해시 앞 7자) 포함, (2) 메시지 첫 줄 포함(비어 있으면 통과),
    (3) 청크 구간 [char_start, char_end)과 겹치는 파일 구간 중 하나 이상의 경로 포함(겹치는 파일이 없으면 해당 없음).
    오프셋이 원문과 맞지 않는 청크는 content의 위치를 찾아 계산하며 못 찾으면 n_unlocated로 따로 세고
    (3)은 해당 없음으로 둡니다. n_full은 해당하는 조건을 모두 만족한 청크 수입니다.
    """
    text = commit_text.strip()
    short = short_hash or commit_hash[:7]
    first_line = message_first_line.strip()
    n_has_hash = n_has_message = n_file_applicable = n_has_file = n_full = n_unlocated = 0
    for embed_input, content, start, end in chunks:
        location: tuple[int, int] | None = None
        if start is not None and end is not None and text[start:end] == content:
            location = (start, end)
        else:
            found = text.find(content)
            if found != -1:
                location = (found, found + len(content))
        if location is None:
            n_unlocated += 1

        has_hash = commit_hash in embed_input or (bool(short) and short in embed_input)
        has_message = not first_line or first_line in embed_input
        overlapping = (
            [p for p, s, e in file_spans if s < location[1] and location[0] < e] if location is not None else []
        )
        applicable = bool(overlapping)
        has_file = (not applicable) or any(p in embed_input for p in overlapping)

        n_has_hash += has_hash
        n_has_message += has_message
        n_file_applicable += applicable
        n_has_file += applicable and has_file
        n_full += has_hash and has_message and has_file
    return _git_context_result(len(chunks), n_has_hash, n_has_message, n_file_applicable, n_has_file, n_full, n_unlocated)


def _git_context_result(
    n: int, n_has_hash: int, n_has_message: int, n_file_applicable: int, n_has_file: int, n_full: int, n_unlocated: int
) -> dict:
    return {
        "n_chunks": n,
        "n_has_hash": n_has_hash,
        "n_has_message": n_has_message,
        "n_file_applicable": n_file_applicable,
        "n_has_file": n_has_file,
        "n_full": n_full,
        "hash_rate": n_has_hash / n if n else None,
        "message_rate": n_has_message / n if n else None,
        "file_rate": n_has_file / n_file_applicable if n_file_applicable else None,
        "full_rate": n_full / n if n else None,
        "n_unlocated": n_unlocated,
    }


def merge_git_context_stats(stats_list: list[dict]) -> dict:
    """git_context_stats 결과 여러 건을 합산합니다."""
    keys = ("n_chunks", "n_has_hash", "n_has_message", "n_file_applicable", "n_has_file", "n_full", "n_unlocated")
    total = {k: sum(s[k] for s in stats_list) for k in keys}
    return _git_context_result(
        total["n_chunks"],
        total["n_has_hash"],
        total["n_has_message"],
        total["n_file_applicable"],
        total["n_has_file"],
        total["n_full"],
        total["n_unlocated"],
    )


def document_context_stats(chunks: list[tuple[str, str, str, tuple[str, ...] | None]]) -> dict:
    """문서 청크의 문맥 보유율을 임베딩 입력 기준으로 셉니다.

    chunks는 (embed_input, content, 문서 제목, section_path 또는 None) 목록입니다.
    제목은 임베딩 입력에 제목 문자열이 들어 있으면, 경로는 section_path(v2, 비어 있지 않은 것만 대상)의
    모든 요소가 들어 있으면 보유로 셉니다. v1 청크(section_path 없음)는 제목만 셉니다.
    """
    n_title = n_path_applicable = n_path_full = 0
    embed_chars = content_chars = 0
    for embed_input, content, title, path in chunks:
        embed_chars += len(embed_input)
        content_chars += len(content)
        if title and title in embed_input:
            n_title += 1
        if path:
            n_path_applicable += 1
            if all(element in embed_input for element in path):
                n_path_full += 1
    n = len(chunks)
    return {
        "n_chunks": n,
        "n_has_title": n_title,
        "title_rate": n_title / n if n else None,
        "n_path_applicable": n_path_applicable,
        "n_has_path": n_path_full,
        "path_rate": n_path_full / n_path_applicable if n_path_applicable else None,
        "embed_input_chars": embed_chars,
        "content_chars": content_chars,
    }


def length_stats(lengths: list[int]) -> dict:
    """길이 목록의 개수, 최소, 중앙값, 최대(비어 있으면 값은 None)."""
    if not lengths:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {"n": len(lengths), "min": min(lengths), "median": statistics.median(lengths), "max": max(lengths)}


# ---------------------------------------------------------------------------
# 마크다운 렌더링
#
# report 형식(scripts/eval/rag_docset.py의 structure_report가 만듭니다):
#   doc_type_mode, block_max_chars
#   block_cut: {"overall": {code, table}, "by_group": {그룹 또는 "-": {code, table}}}
#   source_match: {"document": {...}, "git_commit": {...}}
#   git_context: git_context_stats 합산 결과(Git 청크가 없으면 None)
#   document_context: document_context_stats 결과(문서 청크가 없으면 None)
#   chunks: {"by_source": {kind: {"n_docs", "n_chunks", "chunk_length", "chunks_per_doc"}}}
#   docs: 문서별 행(doc_key, source_kind, doc_group, n_chunks, chunk_length, block_cut, source_match, git_context)
#   cut_blocks: 잘린 블록 목록(doc_key, doc_group, kind, start, length, head)
# ---------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _num(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{value:g}" if isinstance(value, float) else str(value)


def _cut_cell(stats: dict) -> str:
    return f"{stats['n_cut']}/{stats['n_eligible']} ({_pct(stats['cut_rate'])})"


def _block_cut_row(label: str, stats: dict) -> str:
    code, table = stats["code"], stats["table"]
    return (
        f"| {label} | {code['n_blocks']} | {code['n_oversize']} | {_cut_cell(code)} "
        f"| {table['n_blocks']} | {table['n_oversize']} | {_cut_cell(table)} |"
    )


def render_structure_markdown(report: dict, verbose: bool = False) -> str:
    """structure_report 결과를 표로 렌더링합니다. verbose면 문서별 행과 잘린 블록 목록을 덧붙입니다."""
    lines = [f"doc_type_mode: {report['doc_type_mode']}"]
    if report.get("chunker_version"):
        lines.append(f"chunker_version: {report['chunker_version']}")
    lines.append("")

    lines += [
        f"블록 절단율 (문서만, 블록 최대 길이 {report['block_max_chars']}자 초과는 제외하고 건수만 표시)",
        "",
        "| 구분 | code 블록 | code 초과 | code 절단 | table 블록 | table 초과 | table 절단 |",
        "|---|---|---|---|---|---|---|",
        _block_cut_row("전체", report["block_cut"]["overall"]),
    ]
    for group, stats in report["block_cut"]["by_group"].items():
        lines.append(_block_cut_row(f"그룹:{group}", stats))

    lines += [
        "",
        "원문 일치율",
        "",
        "| 소스 | 청크 수 | 부분 문자열 | 오프셋 일치 |",
        "|---|---|---|---|",
    ]
    for kind, stats in report["source_match"].items():
        lines.append(
            f"| {kind} | {stats['n_chunks']} | {stats['n_substring']} ({_pct(stats['substring_rate'])}) "
            f"| {stats['n_offset_ok']} ({_pct(stats['offset_rate'])}) |"
        )

    format_counts = report.get("format_counts")
    if format_counts:
        lines += ["", "문서 청크 포맷별 개수: " + ", ".join(f"{k}={v}" for k, v in format_counts.items())]

    lines += ["", "Git 문맥 보유율 (임베딩 입력 기준)", ""]
    git = report["git_context"]
    if git is None:
        lines.append("Git 청크가 없습니다.")
    else:
        lines += [
            "| 청크 수 | 해시 | 메시지 첫 줄 | 파일 경로 | 모두 충족 | 위치 불명 |",
            "|---|---|---|---|---|---|",
            f"| {git['n_chunks']} | {git['n_has_hash']} ({_pct(git['hash_rate'])}) "
            f"| {git['n_has_message']} ({_pct(git['message_rate'])}) "
            f"| {git['n_has_file']}/{git['n_file_applicable']} ({_pct(git['file_rate'])}) "
            f"| {git['n_full']} ({_pct(git['full_rate'])}) | {git['n_unlocated']} |",
        ]

    doc_ctx = report.get("document_context")
    if doc_ctx is not None:
        lines += [
            "",
            "문서 문맥 보유율 (임베딩 입력 기준)",
            "",
            "| 청크 수 | 제목 포함 | 경로 대상(v2) | 경로 전부 포함 | 임베딩 입력 글자 | 원문 글자 |",
            "|---|---|---|---|---|---|",
            f"| {doc_ctx['n_chunks']} | {doc_ctx['n_has_title']} ({_pct(doc_ctx['title_rate'])}) "
            f"| {doc_ctx['n_path_applicable']} | {doc_ctx['n_has_path']} ({_pct(doc_ctx['path_rate'])}) "
            f"| {doc_ctx['embed_input_chars']} | {doc_ctx['content_chars']} |",
        ]

    lines += [
        "",
        "청크 통계",
        "",
        "| 소스 | 문서 수 | 청크 수 | 길이 최소 | 길이 중앙 | 길이 최대 | 문서당 최소 | 문서당 중앙 | 문서당 최대 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for kind, stats in report["chunks"]["by_source"].items():
        length, per_doc = stats["chunk_length"], stats["chunks_per_doc"]
        lines.append(
            f"| {kind} | {stats['n_docs']} | {stats['n_chunks']} | {_num(length['min'])} | {_num(length['median'])} "
            f"| {_num(length['max'])} | {_num(per_doc['min'])} | {_num(per_doc['median'])} | {_num(per_doc['max'])} |"
        )

    if verbose:
        lines += [
            "",
            "문서별",
            "",
            "| doc_key | 소스 | 그룹 | 청크 수 | code 절단 | table 절단 | 원문 일치 | 오프셋 일치 | Git 모두 충족 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for doc in report["docs"]:
            cut = doc.get("block_cut")
            match = doc["source_match"]
            git_doc = doc.get("git_context")
            git_cell = f"{git_doc['n_full']}/{git_doc['n_chunks']}" if git_doc else "-"
            lines.append(
                f"| {doc['doc_key']} | {doc['source_kind']} | {doc['doc_group'] or '-'} | {doc['n_chunks']} "
                f"| {_cut_cell(cut['code']) if cut else '-'} | {_cut_cell(cut['table']) if cut else '-'} "
                f"| {match['n_substring']}/{match['n_chunks']} | {match['n_offset_ok']}/{match['n_chunks']} "
                f"| {git_cell} |"
            )
        cut_blocks = report["cut_blocks"]
        lines += ["", f"잘린 블록 ({len(cut_blocks)}건)"]
        if cut_blocks:
            lines += ["", "| doc_key | 종류 | 시작 | 길이 | 앞부분 |", "|---|---|---|---|---|"]
            for block in cut_blocks:
                head = block["head"].replace("\n", " ").replace("|", "\\|")
                lines.append(
                    f"| {block['doc_key']} | {block['kind']} | {block['start']} | {block['length']} | {head} |"
                )
        else:
            lines.append("없음")
    return "\n".join(lines)
