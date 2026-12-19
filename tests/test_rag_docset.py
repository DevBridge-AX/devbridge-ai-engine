"""
scripts/eval/rag_docset.py + 데이터셋(scripts/eval/datasets/rag_docset, rag_cases.jsonl) 정합성 테스트.

임베딩/LLM API를 호출하지 않으며 seed_docset_async도 호출하지 않습니다.
"""

import json
import re
from collections import Counter

import pytest

from app.core.rag.chunker import chunk_document
from scripts.eval.rag_docset import (
    CaseAccess,
    DOC_GROUPS,
    DocEntry,
    access_filter_for,
    doc_allowed,
    doc_group_of,
    load_cases,
    load_manifest,
    normalize_ws,
    source_texts,
    validate_substrings,
)

EXPECTED_COUNTS = {
    "single_doc": 30,
    "cross_doc": 10,
    "distractor": 15,
    "acl_task": 25,
    "acl_restricted": 13,
    "out_of_corpus": 9,
}

# 6,000자 이상·청크 5개 이상이어야 하는 긴 문서(cross-chunk 질의용)
LONG_DOC_MIN_CHARS = {
    "architecture-overview": 8000,
    "incident-postmortem-2026-08": 6000,
    "release-notes-2026": 6000,
    "api-style-guide": 6000,
}


@pytest.fixture(scope="module")
def manifest():
    return load_manifest()


@pytest.fixture(scope="module")
def cases():
    return load_cases()


@pytest.fixture(scope="module")
def by_key(manifest):
    return {e.doc_key: e for e in manifest}


def test_manifest_files_exist_and_keys_unique(manifest):
    assert len(manifest) == 40
    assert len({e.doc_key for e in manifest}) == len(manifest)
    assert len({e.file for e in manifest}) == len(manifest)
    for entry in manifest:
        assert entry.path.is_file(), entry.file
        length = len(entry.path.read_text(encoding="utf-8"))
        if entry.doc_key in LONG_DOC_MIN_CHARS:
            assert length >= LONG_DOC_MIN_CHARS[entry.doc_key], entry.file
        else:
            assert 150 <= length <= 700, entry.file


def test_long_docs_have_enough_chunks(manifest):
    for entry in manifest:
        if entry.doc_key in LONG_DOC_MIN_CHARS:
            text = entry.path.read_text(encoding="utf-8")
            assert len(chunk_document(text, "md")) >= 5, entry.doc_key


def test_docs_have_no_pii(manifest):
    pii = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}|01[0-9]-\d{3,4}-\d{4}", re.IGNORECASE)
    for entry in manifest:
        assert not pii.search(entry.path.read_text(encoding="utf-8")), entry.doc_key


def test_manifest_access_design(manifest):
    public = [e for e in manifest if e.task_id is None and e.sensitivity_level == "normal"]
    billing = [e for e in manifest if e.task_id == "task-billing"]
    onboarding = [e for e in manifest if e.task_id == "task-onboarding"]
    restricted = [e for e in manifest if e.sensitivity_level == "restricted"]
    assert (len(public), len(billing), len(onboarding), len(restricted)) == (29, 7, 1, 3)
    assert all(e.task_id is None for e in restricted)


def test_cases_load_and_counts(cases):
    assert len({c.id for c in cases}) == len(cases)
    assert Counter(c.category for c in cases) == EXPECTED_COUNTS
    assert [c.id for c in cases] == [f"r{i:03d}" for i in range(1, 103)]


def test_case_keys_exist_in_manifest(cases, by_key):
    for case in cases:
        for key in case.expected_doc_keys + case.forbidden_doc_keys:
            assert key in by_key, f"{case.id}: {key}"


def test_case_acl_consistency(cases, by_key):
    for case in cases:
        for key in case.expected_doc_keys:
            assert doc_allowed(by_key[key], case.access), f"{case.id}: expected {key}는 접근 불가"
        if case.category.startswith("acl_") and not case.expected_doc_keys:
            assert case.forbidden_doc_keys, case.id
        if case.category.startswith("acl_"):
            for key in case.forbidden_doc_keys:
                assert not doc_allowed(by_key[key], case.access), f"{case.id}: forbidden {key}가 허용됨"
        if case.category == "distractor":
            assert len(case.expected_doc_keys) == 1 and len(case.forbidden_doc_keys) >= 1
            assert not set(case.expected_doc_keys) & set(case.forbidden_doc_keys), case.id
        if case.category == "out_of_corpus":
            assert not case.expected_doc_keys and not case.forbidden_doc_keys


def test_acl_denied_cases(cases, by_key):
    """권한 없는 조건 케이스: 건수, 질문 중복 없음, 권한이 걸린 문서 전부를 다룸."""
    denied = [c for c in cases if c.category.startswith("acl_") and not c.expected_doc_keys]
    assert Counter(c.category for c in denied) == {"acl_task": 21, "acl_restricted": 11}
    assert len({normalize_ws(c.question) for c in denied}) == len(denied)
    gated = {k for k, e in by_key.items() if e.task_id is not None or e.sensitivity_level == "restricted"}
    assert {key for c in denied for key in c.forbidden_doc_keys} == gated


def test_cross_doc_has_two_expected(cases):
    for case in cases:
        if case.category == "cross_doc":
            assert len(case.expected_doc_keys) == 2


def test_expected_substrings_live_only_in_expected_docs(cases, manifest, by_key):
    with_subs = [c for c in cases if c.expected_substrings]
    assert len(with_subs) == 8
    for case in with_subs:
        assert all(key in LONG_DOC_MIN_CHARS for key in case.expected_doc_keys), case.id
    assert validate_substrings(cases, source_texts(manifest)) == []


def test_load_cases_defaults_expected_substrings(cases):
    assert next(c for c in cases if c.id == "r001").expected_substrings == []


def _entry(task_id=None, sensitivity="normal"):
    return DocEntry("k", "f.md", "t", "markdown", task_id, sensitivity, "topic", "")


def test_doc_allowed_predicate():
    full = CaseAccess(None, True)
    assert doc_allowed(_entry("task-a"), full)
    assert doc_allowed(_entry(None, "restricted"), full)
    assert not doc_allowed(_entry(None, "restricted"), CaseAccess(None, False))
    assert doc_allowed(_entry(None), CaseAccess([], False))
    assert not doc_allowed(_entry("task-a"), CaseAccess([], False))
    assert not doc_allowed(_entry("task-a"), CaseAccess(["task-b"], True))
    assert doc_allowed(_entry("task-a"), CaseAccess(["task-a"], False))
    assert doc_allowed(_entry("task-a"), CaseAccess(None, False))


def test_access_filter_for(cases):
    case = next(c for c in cases if c.access.accessible_task_ids == ["task-billing"])
    flt = access_filter_for(case)
    assert flt.accessible_task_ids == ["task-billing"]
    assert flt.can_view_restricted is False


def test_each_doc_produces_chunks(manifest):
    for entry in manifest:
        text = entry.path.read_text(encoding="utf-8", errors="replace")
        assert len(chunk_document(text, "md")) >= 1, entry.doc_key


def test_load_cases_rejects_bad_input(tmp_path):
    bad_cat = tmp_path / "a.jsonl"
    bad_cat.write_text(
        json.dumps(
            {
                "id": "x", "category": "nope", "question": "q", "expected_doc_keys": [],
                "forbidden_doc_keys": [], "access": {"accessible_task_ids": None, "can_view_restricted": True},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_cases(bad_cat)

    missing = tmp_path / "b.jsonl"
    missing.write_text(json.dumps({"id": "x", "category": "single_doc", "question": "q"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_cases(missing)


def test_new_case_fields_default_to_none(cases):
    assert all(c.split is None and c.origin is None and c.seed_id is None for c in cases)


def test_new_categories_are_valid(tmp_path):
    for name in ("long_doc_section", "table_lookup", "code_block", "git_commit", "plain_text"):
        path = _write(tmp_path, [_case("x", category=name)])
        assert load_cases(path)[0].category == name


def _case(id, **extra):
    base = {
        "id": id, "category": "single_doc", "question": "q", "expected_doc_keys": ["d1"],
        "forbidden_doc_keys": [], "access": {"accessible_task_ids": None, "can_view_restricted": True},
    }
    base.update(extra)
    return base


def _write(tmp_path, items, name="c.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    return path


def test_load_cases_reads_new_fields(tmp_path):
    path = _write(
        tmp_path,
        [
            _case("s1", origin="seed", split="tune"),
            _case("p1", origin="paraphrase", split="tune", seed_id="s1"),
        ],
    )
    s1, p1 = load_cases(path)
    assert (s1.origin, s1.split, s1.seed_id) == ("seed", "tune", None)
    assert (p1.origin, p1.split, p1.seed_id) == ("paraphrase", "tune", "s1")


@pytest.mark.parametrize(
    "items",
    [
        [_case("a", origin="other")],
        [_case("a", split="dev")],
        [_case("a", origin="seed", seed_id="b")],
        [_case("a", origin="paraphrase", split="tune")],
        [_case("a", origin="paraphrase", split="tune", seed_id="missing")],
        [
            _case("s", origin="seed", split="tune"),
            _case("a", origin="paraphrase", split="holdout", seed_id="s"),
        ],
        [
            _case("s", origin="paraphrase", split="tune", seed_id="t"),
            _case("t", origin="seed", split="tune"),
            _case("a", origin="paraphrase", split="tune", seed_id="s"),
        ],
        [_case("a"), _case("a")],
    ],
)
def test_load_cases_rejects_invalid_new_fields(tmp_path, items):
    with pytest.raises(ValueError):
        load_cases(_write(tmp_path, items))


def test_paraphrase_before_seed_is_valid(tmp_path):
    path = _write(
        tmp_path,
        [
            _case("p1", origin="paraphrase", split="holdout", seed_id="s1"),
            _case("s1", origin="seed", split="holdout"),
        ],
    )
    assert [c.id for c in load_cases(path)] == ["p1", "s1"]


def test_normalize_ws():
    assert normalize_ws("  a \n\t b   c\r\n") == "a b c"
    assert normalize_ws("") == ""


def _sub_case(subs, expected=("d1",)):
    return load_cases_from([_case("c1", expected_doc_keys=list(expected), expected_substrings=subs)])


def load_cases_from(items):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        return load_cases(_write(Path(tmp), items))


def test_validate_substrings_ok_with_whitespace_difference():
    cases = _sub_case(["alpha beta"])
    texts = {"d1": "intro alpha\n  beta end", "d2": "unrelated"}
    assert validate_substrings(cases, texts) == []


def test_validate_substrings_too_long_and_empty():
    long_sub = "a" * 301
    assert validate_substrings(_sub_case([long_sub]), {"d1": long_sub}) != []
    assert validate_substrings(_sub_case(["a" * 300]), {"d1": "a" * 300}) == []
    assert validate_substrings(_sub_case([""]), {"d1": "x"}) != []


def test_validate_substrings_not_in_expected_doc():
    assert validate_substrings(_sub_case(["zzz"]), {"d1": "abc", "d2": "zzz"}) != []


def test_validate_substrings_present_in_other_doc():
    out = validate_substrings(_sub_case(["abc"]), {"d1": "abc", "d2": "x  abc"})
    assert len(out) == 1 and "d2" in out[0]


def test_validate_substrings_missing_doc_key():
    out = validate_substrings(_sub_case(["abc"]), {"d2": "other"})
    assert any("d1" in v for v in out)


def test_validate_substrings_other_expected_doc_is_allowed():
    cases = _sub_case(["abc"], expected=("d1", "d2"))
    assert validate_substrings(cases, {"d1": "abc", "d2": "abc", "d3": "x"}) == []


def _entry_with_note(note):
    return DocEntry("k", "f.md", "t", "markdown", None, "normal", "topic", note)


@pytest.mark.parametrize("group", DOC_GROUPS)
def test_doc_group_of_known_prefix(group):
    assert doc_group_of(_entry_with_note(f"{group}: 설명 문구")) == group
    assert doc_group_of(_entry_with_note(f" {group} : 공백 포함")) == group


@pytest.mark.parametrize("note", ["short: 설명", "설명 문구만 있음", "long 설명: 접두사 아님", "", ":long"])
def test_doc_group_of_unknown_or_no_colon(note):
    assert doc_group_of(_entry_with_note(note)) is None


def test_load_manifest_rejects_git_commit_with_task(tmp_path):
    item = {
        "doc_key": "c1", "file": "commits.json", "title": "t", "document_type": "git_commit",
        "task_id": "task-x", "sensitivity_level": "normal", "topic": "t",
        "source_kind": "git_commit", "commit_hash": "abc",
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps([item]), encoding="utf-8")
    with pytest.raises(ValueError, match="task_id"):
        load_manifest(path)

    item["task_id"] = None
    path.write_text(json.dumps([item]), encoding="utf-8")
    assert load_manifest(path)[0].task_id is None
