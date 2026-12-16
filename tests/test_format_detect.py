"""포맷 판별(detect_format) 우선순위 테스트."""

import pytest

from app.core.rag.format_detect import detect_format

MD_BODY = "# 제목\n\n본문\n\n## 소제목\n\n내용"


@pytest.mark.parametrize(
    "doc_type, expected",
    [
        ("markdown", "markdown"),
        ("md", "markdown"),
        ("text", "text"),
        ("python", "python"),
        ("sql", "sql"),
        ("git_diff", "git_diff"),
        ("typescript", "typescript"),
        ("rust", "rust"),
    ],
)
def test_doc_type_known_format_wins(doc_type, expected):
    # 확장자·내용과 달라도 doc_type이 우선한다.
    assert detect_format("a.sql", MD_BODY, doc_type) == expected


@pytest.mark.parametrize("doc_type", ["SPEC", "REPORT", "DESIGN", "Markdown", "MD", "PYTHON"])
def test_uppercase_doc_class_is_not_a_format(doc_type):
    assert detect_format("a.md", "plain", doc_type) == "markdown"
    assert detect_format(None, "plain prose", doc_type) == "text"


@pytest.mark.parametrize(
    "path, expected",
    [
        ("a.md", "markdown"),
        ("A.MARKDOWN", "markdown"),
        ("x.py", "python"),
        ("X.java", "java"),
        ("x.kt", "kotlin"),
        ("x.ts", "typescript"),
        ("x.tsx", "typescript"),
        ("x.js", "javascript"),
        ("x.jsx", "javascript"),
        ("x.go", "go"),
        ("x.rs", "rust"),
        ("x.c", "c"),
        ("x.h", "c"),
        ("x.cpp", "cpp"),
        ("x.hpp", "cpp"),
        ("x.cc", "cpp"),
        ("q.SQL", "sql"),
    ],
)
def test_extension_rules(path, expected):
    assert detect_format(path, "plain prose", "SPEC") == expected


def test_extension_beats_content():
    assert detect_format("notes.py", MD_BODY, None) == "python"
    assert detect_format("readme.md", "그냥 문장", None) == "markdown"


def test_txt_with_markdown_content_is_markdown():
    assert detect_format("memo.txt", MD_BODY, None) == "markdown"
    assert detect_format("memo.txt", "일반 문장입니다.\n둘째 줄.", None) == "text"


@pytest.mark.parametrize(
    "text",
    [
        "# A\n\ntext\n\n## B\n\ntext",
        "intro\n\n```python\nprint(1)\n```\n",
        "~~~\ncode\n~~~",
        "| a | b |\n|---|---|\n| 1 | 2 |",
        "| a | b |\n| :-- | --: |\n| 1 | 2 |",
    ],
)
def test_content_markers(text):
    assert detect_format(None, text, None) == "markdown"


@pytest.mark.parametrize(
    "text",
    ["# 하나뿐인 헤더\n\n본문", "평범한 문장.\n- 목록\n- 목록", "price - 10 | 20", ""],
)
def test_plain_prose_is_text(text):
    assert detect_format("a.txt", text, None) == "text"


def test_headers_inside_fence_not_counted():
    # 헤더 2줄이 모두 펜스 안이면 헤더로 세지 않지만, 펜스 자체가 markdown 근거다.
    assert detect_format(None, "```\n# a\n# b\n```", None) == "markdown"
    assert detect_format(None, "#hash 태그\n#또 태그", None) == "text"
