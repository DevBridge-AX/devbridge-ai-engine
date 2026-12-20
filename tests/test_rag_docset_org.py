"""
조직 문서 셋(8개 팀 문서 120건 + Git 커밋 24건) 데이터 무결성 테스트.

scripts/eval/datasets/rag_docset_org/ 와 rag_cases_org.jsonl, rag_cases_org_acl.jsonl, rag_answers_org.jsonl 의
구성을 고정합니다. 네트워크/LLM 호출과 모델 로딩은 없습니다.
"""

import hashlib
import re
from collections import Counter

import pytest

from app.config import get_settings
from scripts.eval.rag_augment_filters import digit_set
from scripts.eval.rag_docset import (
    DEFAULT_MANIFEST,
    ORG_ACL_CASES,
    ORG_ANSWERS,
    ORG_CASES,
    ORG_MANIFEST,
    STRUCT_MANIFEST,
    GoldAnswer,
    chunk_corpus,
    dataset_sha256,
    doc_allowed,
    load_answers,
    load_cases,
    load_manifest,
    normalize_ws,
    resolve_commits,
    source_texts,
    validate_answers,
    validate_substrings,
)

_TEAMS = ("dev", "design", "product", "qa", "ops", "fin", "hr", "legal")
_N_SEEDS = 496
_N_PARAPHRASES = 987
_N_ACL = 74
_N_ANSWERS = 464
_N_REVISED_PAIRS = 16
_SEED_CATEGORIES = {
    "single_doc": 157,
    "table_lookup": 82,
    "long_doc_section": 48,
    "plain_text": 48,
    "git_commit": 48,
    "distractor": 32,
    "cross_doc": 32,
    "out_of_corpus": 32,
    "code_block": 17,
}
_FROZEN_CASES_SHA256 = "1ce81270ab5e07acf86b852b267aa1f8b495975aac99103f8f55a21efd697fb6"
_FROZEN_ACL_SHA256 = "702202011a63b65bb96b550d82fbb4d0ecb741c93d312bf50c5cd8dc8a5c49ef"
_FROZEN_ANSWERS_SHA256 = "442d1eda54551270ef6532b987316006bf94e666d0f5c88942f89e99bd2b9aaf"


def _team(doc_key: str) -> str:
    return doc_key.split("-", 1)[0]


@pytest.fixture(scope="module")
def entries():
    return load_manifest(ORG_MANIFEST)


@pytest.fixture(scope="module")
def by_key(entries):
    return {e.doc_key: e for e in entries}


@pytest.fixture(scope="module")
def documents(entries):
    return [e for e in entries if e.source_kind == "document"]


@pytest.fixture(scope="module")
def cases():
    return load_cases(ORG_CASES)


@pytest.fixture(scope="module")
def seeds(cases):
    return [c for c in cases if c.origin == "seed"]


@pytest.fixture(scope="module")
def acl_cases():
    return load_cases(ORG_ACL_CASES)


@pytest.fixture(scope="module")
def answers():
    return load_answers(ORG_ANSWERS)


@pytest.fixture(scope="module")
def texts(entries):
    return source_texts(entries)


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


def test_manifest_composition(entries, documents):
    assert len(entries) == 144
    assert Counter(e.source_kind for e in entries) == {"document": 120, "git_commit": 24}
    assert Counter(_team(e.doc_key) for e in documents) == {t: 15 for t in _TEAMS}
    for team in _TEAMS:
        groups = Counter(e.note.partition(":")[0] for e in documents if _team(e.doc_key) == team)
        assert groups == {"long": 2, "mid": 10, "txt": 3}, team
    commits = [e for e in entries if e.source_kind == "git_commit"]
    assert all(e.doc_key.startswith("dev-commit-") and e.note.startswith("git:") for e in commits)


def test_commits_are_workspace_public(entries):
    commits = [e for e in entries if e.source_kind == "git_commit"]
    assert len(commits) == 24
    assert all(e.task_id is None for e in commits)


def test_restricted_documents(documents):
    restricted = [e for e in documents if e.sensitivity_level == "restricted"]
    assert len(restricted) == 16
    assert Counter(_team(e.doc_key) for e in restricted) == {t: 2 for t in _TEAMS}


def test_commits_resolvable(entries):
    commits = resolve_commits(entries)
    assert len(commits) == 24
    assert all(e.doc_key in commits for e in entries if e.source_kind == "git_commit")


def test_document_files_exist(documents):
    for e in documents:
        assert e.path.is_file(), e.file


def test_doc_keys_do_not_collide(entries):
    keys = {e.doc_key for e in entries}
    for other in (DEFAULT_MANIFEST, STRUCT_MANIFEST):
        assert not keys & {e.doc_key for e in load_manifest(other)}, other


def test_revised_pairs(entries):
    keys = {e.doc_key for e in entries}
    old = sorted(k for k in keys if k.endswith("-2026"))
    new = sorted(k for k in keys if k.endswith("-2027"))
    assert len(old) == len(new) == _N_REVISED_PAIRS
    for k in old:
        assert k.removesuffix("-2026") + "-2027" in keys, k
    assert Counter(_team(k) for k in old) == {t: 2 for t in _TEAMS}


# ---------------------------------------------------------------------------
# 케이스
# ---------------------------------------------------------------------------


def test_case_ids_unique_across_files(cases, acl_cases):
    ids = [c.id for c in cases] + [c.id for c in acl_cases]
    assert len(ids) == len(set(ids)) == len(cases) + _N_ACL


def test_case_counts(cases, seeds):
    assert len(seeds) == _N_SEEDS
    assert sum(1 for c in cases if c.origin == "paraphrase") == _N_PARAPHRASES
    assert len(cases) == _N_SEEDS + _N_PARAPHRASES
    assert Counter(c.category for c in seeds) == _SEED_CATEGORIES


def test_split_follows_rule(seeds):
    """분할 규칙: (유형, id 접두어) 층 안에서 sha256("org-split-v1:" + id) 순으로 앞 40%(반올림)가 holdout입니다."""
    strata: dict[tuple[str, str], list[str]] = {}
    for case in seeds:
        strata.setdefault((case.category, case.id.split("-")[0]), []).append(case.id)
    expected: dict[str, str] = {}
    for ids in strata.values():
        ordered = sorted(ids, key=lambda i: hashlib.sha256(f"org-split-v1:{i}".encode()).hexdigest())
        n_holdout = int(len(ordered) * 0.4 + 0.5)
        for n, case_id in enumerate(ordered):
            expected[case_id] = "holdout" if n < n_holdout else "tune"
    assert {c.id: c.split for c in seeds} == expected
    # 층이 작아 유형별 비율은 반올림만큼 흔들립니다(전체는 40% 안팎).
    assert Counter(c.split for c in seeds) == {"tune": 299, "holdout": 197}


def test_main_cases_full_access(cases):
    assert all(c.access.accessible_task_ids is None and c.access.can_view_restricted for c in cases)


def test_validate_substrings_clean(cases, acl_cases, texts):
    assert validate_substrings(cases, texts) == []
    assert validate_substrings(acl_cases, texts) == []


def test_out_of_corpus_cases(cases):
    ooc = [c for c in cases if c.category == "out_of_corpus"]
    assert ooc
    assert all(not c.expected_doc_keys and not c.expected_substrings for c in ooc)


def test_cross_doc_seeds(seeds, by_key):
    group = [c for c in seeds if c.category == "cross_doc"]
    assert len(group) == 32
    for c in group:
        assert len(c.expected_doc_keys) == 2, c.id
        assert all(k in by_key for k in c.expected_doc_keys), c.id
        assert len({_team(k) for k in c.expected_doc_keys}) == 2, c.id
        assert len(c.expected_substrings) == 2, c.id


def test_distractor_seeds(seeds, by_key):
    group = [c for c in seeds if c.category == "distractor"]
    assert len(group) == 32
    for c in group:
        assert len(c.expected_doc_keys) == 1 and len(c.forbidden_doc_keys) == 1, c.id
        new_key, old_key = c.expected_doc_keys[0], c.forbidden_doc_keys[0]
        assert new_key in by_key and old_key in by_key, c.id
        assert new_key.endswith("-2027"), c.id
        assert old_key == new_key.removesuffix("-2027") + "-2026", c.id
        assert not any(word in c.question for word in ("2026", "2027", "개정")), c.id


def test_git_commit_cases_expect_commits(cases, by_key):
    group = [c for c in cases if c.category == "git_commit"]
    assert group
    for c in group:
        assert c.expected_doc_keys, c.id
        assert all(by_key[k].source_kind == "git_commit" for k in c.expected_doc_keys), c.id


def test_paraphrase_invariants(cases, seeds):
    seed_by_id = {s.id: s for s in seeds}
    per_seed = Counter()
    for c in cases:
        if c.origin != "paraphrase":
            continue
        seed = seed_by_id[c.seed_id]
        per_seed[c.seed_id] += 1
        assert c.category == seed.category, c.id
        assert c.expected_doc_keys == seed.expected_doc_keys, c.id
        assert c.forbidden_doc_keys == seed.forbidden_doc_keys, c.id
        assert c.expected_substrings == seed.expected_substrings, c.id
        assert c.split == seed.split, c.id
        assert c.question != seed.question, c.id
        assert digit_set(c.question) == digit_set(seed.question), c.id
    assert per_seed and max(per_seed.values()) <= 2


# ---------------------------------------------------------------------------
# 접근 제어 케이스
# ---------------------------------------------------------------------------


def test_acl_cases(cases, acl_cases, by_key):
    assert len(acl_cases) == _N_ACL
    assert {c.category for c in acl_cases} == {"acl_restricted", "acl_task"}
    main_by_id = {c.id: c for c in cases if c.origin == "seed"}
    modes = Counter()
    for c in acl_cases:
        for key in c.expected_doc_keys:
            assert doc_allowed(by_key[key], c.access), c.id
        for key in c.forbidden_doc_keys:
            assert not doc_allowed(by_key[key], c.access), c.id
        match = re.search(r"derived=([\w-]+); (allow|deny|public-commit)", c.note)
        assert match, (c.id, c.note)
        seed = main_by_id.get(match.group(1))
        assert seed is not None, c.id
        assert c.question == seed.question and c.split == seed.split, c.id
        if match.group(2) in ("allow", "public-commit"):
            assert c.expected_doc_keys and not c.forbidden_doc_keys, c.id
        else:
            assert not c.expected_doc_keys and c.forbidden_doc_keys, c.id
        modes[(c.id.rsplit("-", 1)[0], match.group(2))] += 1
    # 문서는 (파생 케이스)마다 allow/deny 한 쌍, 커밋은 allow/public-commit 한 쌍
    prefixes = {c.id.rsplit("-", 1)[0] for c in acl_cases}
    for prefix in prefixes:
        if prefix.startswith("acl-commits-"):
            assert modes[(prefix, "allow")] == modes[(prefix, "public-commit")] == 1, prefix
            assert modes[(prefix, "deny")] == 0, prefix
        else:
            assert modes[(prefix, "allow")] == modes[(prefix, "deny")] == 1, prefix


def test_acl_commit_other_task_cases_expect_commit(acl_cases, by_key):
    others = [c for c in acl_cases if c.id.endswith("-t-other")]
    assert len(others) == 7
    assert not [c for c in acl_cases if c.id.endswith("-t-deny") and c.id.startswith("acl-commits-")]
    for c in others:
        assert len(c.expected_doc_keys) == 1, c.id
        assert by_key[c.expected_doc_keys[0]].source_kind == "git_commit", c.id
        assert c.forbidden_doc_keys == [], c.id
        assert c.access.accessible_task_ids, c.id


# ---------------------------------------------------------------------------
# 정답 문장
# ---------------------------------------------------------------------------


def test_answers(cases, answers):
    assert len(answers) == _N_ANSWERS
    assert validate_answers(cases, answers) == []


def test_validate_answers_reports_violations(seeds):
    case = next(c for c in seeds if c.category == "single_doc" and re.search(r"\d", c.expected_substrings[0]))
    ok = GoldAnswer(case.id, [case.expected_substrings[0]], "답")
    assert validate_answers([case], {case.id: ok}) == []
    assert validate_answers([case], {}) != []
    assert validate_answers([case], {case.id: ok, "x": ok}) != []
    assert validate_answers([case], {case.id: GoldAnswer(case.id, ["없는 문장"], "답")}) != []


def test_load_answers_errors(tmp_path):
    path = tmp_path / "a.jsonl"
    cases_ = [
        ('{"id": "a", "answer_facts": ["x"]}', "reference_answer"),
        ('{"id": "a", "answer_facts": [], "reference_answer": "r"}', "answer_facts"),
        ('{"id": "a", "answer_facts": ["x"], "reference_answer": ""}', "reference_answer"),
        ('{"id": "a", "answer_facts": ["x"], "reference_answer": "r"}\n'
         '{"id": "a", "answer_facts": ["x"], "reference_answer": "r"}', "중복"),
    ]
    for body, needle in cases_:
        path.write_text(body + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=needle) as info:
            load_answers(path)
        assert f"{path}:" in str(info.value)


# ---------------------------------------------------------------------------
# 청크 보존
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["v1", "v2"])
def chunks_by_doc(request, entries, texts):
    mp = pytest.MonkeyPatch()
    if request.param == "v2":
        mp.setenv("CHUNKER_VERSION", "v2")
    get_settings.cache_clear()
    try:
        by_doc: dict[str, list[str]] = {}
        for chunk in chunk_corpus(entries, texts=texts):
            by_doc.setdefault(chunk.doc_key, []).append(normalize_ws(chunk.content))
        yield request.param, by_doc
    finally:
        mp.undo()
        get_settings.cache_clear()


def test_chunk_preservation(seeds, chunks_by_doc):
    version, by_doc = chunks_by_doc
    if version == "v2":
        assert get_settings().chunker_version == "v2"
    lost = []
    for c in seeds:
        for sub in c.expected_substrings:
            needle = normalize_ws(sub)
            if not any(needle in chunk for key in c.expected_doc_keys for chunk in by_doc.get(key, [])):
                lost.append((c.id, sub[:40]))
    assert lost == []


# ---------------------------------------------------------------------------
# 동결
# ---------------------------------------------------------------------------


def test_dataset_frozen():
    assert dataset_sha256(ORG_MANIFEST, ORG_CASES) == _FROZEN_CASES_SHA256
    assert dataset_sha256(ORG_MANIFEST, ORG_ACL_CASES) == _FROZEN_ACL_SHA256
    assert hashlib.sha256(ORG_ANSWERS.read_bytes()).hexdigest() == _FROZEN_ANSWERS_SHA256
