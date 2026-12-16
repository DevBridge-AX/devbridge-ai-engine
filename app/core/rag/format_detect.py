"""
문서 포맷 판별 (순수 모듈).

detect_format(file_path, text, doc_type)가 청커가 쓰는 소문자 포맷 이름을 돌려줍니다.
  1. doc_type이 청커가 아는 포맷 이름이면 그대로(대소문자 구분: "SPEC" 같은 백엔드 문서 분류는 포맷이 아님, "md"는 "markdown")
  2. 파일 확장자(대소문자 무시)
  3. 내용: 펜스 밖 ATX 헤더 2줄 이상, 펜스 코드 블록, 표 구분선 중 하나라도 있으면 markdown
  4. 그 외 text

펜스·헤더 판별 도우미(parse_fence_open 등)는 마크다운 분할(md_chunker)도 같은 규칙으로 쓰도록 여기에 둡니다.
"""

import os
import re

from app.core.rag.chunker import _CODE_TYPES, _MARKDOWN_TYPES, _SQL_TYPES

# 청커가 아는 포맷 이름 (doc_type 우선 규칙에서 사용)
_KNOWN_FORMATS = frozenset({"markdown", "md", "text", "git_diff"}) | _CODE_TYPES | _SQL_TYPES | _MARKDOWN_TYPES

_EXTENSION_FORMATS = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".py": "python",
    ".java": "java",
    ".kt": "kotlin",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".sql": "sql",
}

ATX_HEADER_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*\S)[ \t]*$")
_ATX_CLOSING_RE = re.compile(r"[ \t]+#+$")
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_TABLE_SEPARATOR_RE = re.compile(r"[|:\- \t]+")


def parse_fence_open(line: str) -> tuple[str, int] | None:
    """펜스 여는 줄이면 (펜스 문자, 길이)를, 아니면 None을 반환합니다(``` 또는 ~~~, 3자 이상)."""
    m = _FENCE_OPEN_RE.match(line)
    if not m:
        return None
    fence = m.group(1)
    if fence[0] == "`" and "`" in m.group(2):
        return None  # 백틱 펜스의 정보 문자열에는 백틱이 올 수 없다(인라인 코드로 본다)
    return fence[0], len(fence)


def is_fence_close(line: str, char: str, length: int) -> bool:
    """여는 펜스와 같은 문자를 length개 이상 쓰고 다른 글자가 없는 줄이면 닫는 줄입니다."""
    stripped = line.strip()
    return len(stripped) >= length and stripped.strip(char) == "" and stripped[0] == char


def parse_atx_header(line: str) -> tuple[int, str] | None:
    """ATX 헤더 줄이면 (레벨, 헤더 텍스트)를, 아니면 None을 반환합니다. 텍스트에는 # 표시가 없습니다."""
    m = ATX_HEADER_RE.match(line)
    if not m:
        return None
    title = _ATX_CLOSING_RE.sub("", m.group(2)).strip()
    return len(m.group(1)), title or m.group(2).strip()


def is_table_separator(line: str) -> bool:
    """`|---|---|` 형태의 표 구분선 줄인지 확인합니다."""
    stripped = line.strip()
    return "|" in stripped and "-" in stripped and _TABLE_SEPARATOR_RE.fullmatch(stripped) is not None


def _looks_like_markdown(text: str) -> bool:
    n_headers = 0
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        if fence is not None:
            if is_fence_close(line, *fence):
                fence = None
            continue
        opened = parse_fence_open(line)
        if opened is not None:
            return True
        if parse_atx_header(line) is not None:
            n_headers += 1
            if n_headers >= 2:
                return True
        elif is_table_separator(line):
            return True
    return False


def detect_format(file_path: str | None, text: str, doc_type: str | None) -> str:
    """청킹에 쓸 포맷 이름을 판별합니다(우선순위는 모듈 설명 참고)."""
    if doc_type in _KNOWN_FORMATS:
        return "markdown" if doc_type in _MARKDOWN_TYPES else doc_type

    if file_path:
        ext = os.path.splitext(file_path)[1].lower()
        fmt = _EXTENSION_FORMATS.get(ext)
        if fmt is not None:
            return fmt

    return "markdown" if _looks_like_markdown(text) else "text"
