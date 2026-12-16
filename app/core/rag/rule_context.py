"""
규칙 기반 청크 문맥(문서).

문서 제목과 섹션 경로(chunk_metadata["section_path"])를 " > "로 이어 붙여 청크 문맥 문자열을 만듭니다.
LLM 호출, 설정 접근, I/O가 없는 순수 함수이며, 결과는 LLM 문맥과 같은 자리(임베딩 입력 앞,
chunk_metadata["context"])에 들어갑니다. 청크 content는 바꾸지 않습니다.

- 표의 이어지는 조각(chunk_metadata["table_header"])이면 다음 줄에 표 헤더(헤더 행+구분선)를 붙입니다.
- v1 청크에는 section_path가 없어 문서 제목만 붙습니다.
- 청크 본문이 이미 자기 헤더로 시작하면 경로의 마지막 요소를 빼서 같은 제목이 두 번 나오지 않게 합니다.
"""

from app.core.rag.format_detect import parse_atx_header

# 규칙 문맥 최대 길이(자). 넘으면 경로의 앞쪽(바깥 섹션)부터 덜어낸다.
MAX_RULE_CONTEXT_CHARS = 300
_SEP = " > "
_ELLIPSIS = "…"


def _fit(title: str, path: list[str], budget: int) -> str:
    """제목은 남기고 가장 깊은 경로 요소부터 우선해 앞쪽(바깥 섹션)을 덜어내 budget자 이하로 만듭니다."""
    path = list(path)

    def joined() -> str:
        return _SEP.join(([title] if title else []) + path)

    while len(joined()) > budget and len(path) > 1:
        path.pop(0)
    head = joined()
    if len(head) > budget:
        head = head[: max(budget - 1, 0)] + _ELLIPSIS
    return head


def build_rule_context(doc_title: str | None, chunk_metadata: dict) -> str | None:
    """문서 제목과 section_path로 문맥 문자열을 만듭니다. 붙일 정보가 없으면 None."""
    title = (doc_title or "").strip()
    path = [str(p).strip() for p in (chunk_metadata.get("section_path") or []) if str(p).strip()]
    if title and path and path[0] == title:
        path = path[1:]

    table_header = chunk_metadata.get("table_header")
    table_header = table_header.rstrip() if isinstance(table_header, str) else ""

    if not title and not path and not table_header:
        return None

    budget = MAX_RULE_CONTEXT_CHARS
    if table_header:
        # 표 헤더는 자르지 않는다(헤더만으로 상한을 넘을 때만 자른다).
        if len(table_header) >= budget:
            return table_header[:budget]
        budget -= len(table_header) + 1
    if not title and not path:
        return table_header
    head = _fit(title, path, budget)
    return f"{head}\n{table_header}" if table_header else head


def rule_context_for_chunk(doc_title: str | None, chunk) -> str | None:
    """청크(content + chunk_metadata)에서 규칙 문맥을 만듭니다.

    본문이 자기 헤더 줄로 시작하고 그 텍스트가 section_path의 마지막 요소와 같으면 그 요소를 뺍니다.
    """
    meta = dict(chunk.chunk_metadata)
    path = list(meta.get("section_path") or [])
    first_line = chunk.content.lstrip().split("\n", 1)[0] if chunk.content else ""
    header = parse_atx_header(first_line)
    if header is not None and path and header[1].strip() == str(path[-1]).strip():
        meta["section_path"] = path[:-1]
    return build_rule_context(doc_title, meta)
