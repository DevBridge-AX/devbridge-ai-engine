"""
구조·Git 문서 셋(A2, 긴 문서 보강 A2b) 데이터 무결성 테스트와 오프라인 스모크.

scripts/eval/datasets/rag_docset_struct/ 와 rag_cases_struct.jsonl 의 구성을 고정합니다.
임베딩은 결정적 가짜로 대체하며 네트워크/LLM 호출은 없습니다.
"""

import asyncio
import hashlib
import math
import re
from collections import Counter

import pytest

from app.config import get_settings
from app.core.rag.chunker import chunk_document
from app.core.embeddings.embedder import EmbedResult
from app.db.vector_store import get_vector_store
from app.pipelines.git_ingestion import _build_commit_text
from scripts.eval import rag_eval
from scripts.eval.rag_augment_filters import check_candidate, styles_for
from scripts.eval.rag_docset import (
    DEFAULT_MANIFEST,
    STRUCT_CASES,
    STRUCT_MANIFEST,
    load_cases,
    load_manifest,
    normalize_ws,
    preserve_report,
    resolve_commits,
    source_texts,
    validate_substrings,
    dataset_sha256,
)

_DIM = 128
_TOP_K = 5
_INGEST_TYPES = {"SPEC", "DESIGN", "REPORT", "MEETING_NOTE", "ETC"}
_HASH_RE = re.compile(r"^[0-9a-f]{40}$")
_EXPECTED_DISTRIBUTION = {
    "long_doc_section": (15, 7),
    "table_lookup": (10, 5),
    "code_block": (9, 4),
    "git_commit": (11, 5),
    "plain_text": (4, 2),
}
_N_SEEDS = 72
# 긴 문서 보강(xlong) 씨앗: 문서당 4건(섹션 2, 표 1, 코드 1)
_XLONG_PER_DOC = {"long_doc_section": 2, "table_lookup": 1, "code_block": 1}


@pytest.fixture(scope="module")
def entries():
    return load_manifest(STRUCT_MANIFEST)


@pytest.fixture(scope="module")
def cases():
    return load_cases(STRUCT_CASES)


@pytest.fixture(scope="module")
def seeds(cases):
    return [c for c in cases if c.origin == "seed"]


@pytest.fixture(scope="module")
def commits(entries):
    return resolve_commits(entries)


@pytest.fixture(scope="module")
def texts(entries):
    return source_texts(entries)


def _h2_sections(text: str) -> list[tuple[str, int, int, list[str]]]:
    """코드 펜스 바깥의 H2 섹션마다 (제목, 시작 오프셋, 끝 오프셋, 그 안의 H3 제목 목록)."""
    sections: list[list] = []
    in_fence = False
    offset = 0
    for raw in text.splitlines(keepends=True):
        start, offset = offset, offset + len(raw)
        if raw.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and raw.startswith("## "):
            if sections:
                sections[-1][2] = start
            sections.append([raw[3:].strip(), start, len(text), []])
        elif not in_fence and raw.startswith("### ") and sections:
            sections[-1][3].append(raw[4:].strip())
    return [tuple(s) for s in sections]


def _docs(entries, prefix):
    return [e for e in entries if e.source_kind == "document" and e.note.startswith(prefix)]


def _analyze(text: str) -> dict:
    """코드 펜스 바깥의 마크다운 구조(헤더, 표)와 코드 블록을 센다.

    h3_titles는 H3 제목 목록, table_rows는 표의 줄마다 (줄 시작 오프셋, 줄 끝 오프셋, 표 번호, 데이터 행 번호)이며
    데이터 행 번호는 1부터다(헤더·구분선은 0 이하).
    """
    headers = 0
    h3_titles: list[str] = []
    row_spans: list[tuple[int, int, int, int]] = []
    pending: list[tuple[int, int]] = []
    offset = 0
    blocks: list[list[str]] = []
    tables: list[int] = []  # 표마다 데이터 행 수
    current: list[str] | None = None
    table_rows: list[str] = []

    def flush_table():
        nonlocal table_rows
        # 헤더 + 구분선 + 데이터 1행 이상이어야 표로 센다.
        if len(table_rows) >= 3:
            row_spans.extend((start, end, len(tables), n - 1) for n, (start, end) in enumerate(pending))
            tables.append(len(table_rows) - 2)
        table_rows = []
        pending.clear()

    for raw in text.splitlines(keepends=True):
        start, offset = offset, offset + len(raw)
        line = raw.rstrip("\n")
        if line.lstrip().startswith("```"):
            flush_table()
            if current is None:
                current = []
            else:
                blocks.append(current)
                current = None
            continue
        if current is not None:
            current.append(line)
            continue
        if line.startswith("|"):
            table_rows.append(line)
            pending.append((start, offset))
            continue
        flush_table()
        if re.match(r"^#{2,3}\s", line):
            headers += 1
        if line.startswith("### "):
            h3_titles.append(line[4:].strip())
    flush_table()
    return {"headers": headers, "blocks": blocks, "tables": tables, "h3_titles": h3_titles, "table_rows": row_spans}


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


def test_manifest_composition(entries):
    kinds = Counter(e.source_kind for e in entries)
    assert len(entries) == 39
    assert kinds == {"document": 19, "git_commit": 20}
    assert len(_docs(entries, "long")) == 6
    assert len(_docs(entries, "xlong")) == 3
    assert len(_docs(entries, "mid")) == 6
    txt = _docs(entries, "txt")
    assert len(txt) == 4
    assert all(e.file.endswith(".txt") for e in txt)


def test_manifest_documents_exist_and_types(entries):
    for e in entries:
        if e.source_kind != "document":
            continue
        assert e.path.is_file(), e.file
        assert e.ingest_doc_type in _INGEST_TYPES, (e.doc_key, e.ingest_doc_type)


def test_doc_keys_do_not_collide_with_default_docset(entries):
    default_keys = {e.doc_key for e in load_manifest(DEFAULT_MANIFEST)}
    assert not {e.doc_key for e in entries} & default_keys


# ---------------------------------------------------------------------------
# 문서 요구사항
# ---------------------------------------------------------------------------


def test_long_documents(entries, texts):
    for e in _docs(entries, "long"):
        text = texts[e.doc_key]
        info = _analyze(text)
        assert 8000 <= len(text) <= 15000, (e.doc_key, len(text))
        assert info["headers"] >= 25, (e.doc_key, info["headers"])
        assert len(info["blocks"]) >= 3, (e.doc_key, len(info["blocks"]))
        assert any(any(line.startswith("#") for line in b) for b in info["blocks"]), e.doc_key
        assert len(info["tables"]) >= 2, (e.doc_key, info["tables"])
        assert max(info["tables"]) >= 15, (e.doc_key, info["tables"])


def test_xlong_documents(entries, texts):
    """긴 문서 보강(A2b): 상위 5개 청크가 문서의 1/3 이하가 되고, 같은 소제목이 섹션마다 반복된다.

    반복 섹션 하나는 청크 크기(1,500자)보다 길어야 한다. 짧으면 섹션 제목과 본문이 항상 같은 청크에 들어가
    "대상 이름이 제목에만 있는" 경우를 잴 수 없다.
    """
    other_topics = {e.topic for e in load_manifest(DEFAULT_MANIFEST)}
    other_topics |= {e.topic for e in entries if not e.note.startswith("xlong")}
    xlong = _docs(entries, "xlong")
    assert len({e.topic for e in xlong}) == 3
    for e in xlong:
        text = texts[e.doc_key]
        info = _analyze(text)
        assert e.topic not in other_topics, e.doc_key
        assert 22000 <= len(text) <= 28000, (e.doc_key, len(text))
        assert len(chunk_document(text, e.ingest_doc_type)) >= 16, e.doc_key
        assert info["headers"] >= 50, (e.doc_key, info["headers"])
        top_h3, repeats = Counter(info["h3_titles"]).most_common(1)[0]
        assert repeats >= 10, (e.doc_key, top_h3, repeats)
        repeated = [(title, end - start) for title, start, end, h3s in _h2_sections(text) if top_h3 in h3s]
        assert len(repeated) >= 10, (e.doc_key, len(repeated))
        assert all(size >= 2000 for _, size in repeated), (e.doc_key, [r for r in repeated if r[1] < 2000])
        assert len(info["blocks"]) >= 6, (e.doc_key, len(info["blocks"]))
        assert sum(1 for b in info["blocks"] if any(line.startswith("#") for line in b)) >= 2, e.doc_key
        assert len(info["tables"]) >= 3, (e.doc_key, info["tables"])
        assert max(info["tables"]) >= 30, (e.doc_key, info["tables"])


def test_mid_documents(entries, texts):
    for e in _docs(entries, "mid"):
        text = texts[e.doc_key]
        info = _analyze(text)
        assert 2500 <= len(text) <= 5000, (e.doc_key, len(text))
        assert len(info["blocks"]) >= 1, e.doc_key
        assert len(info["tables"]) >= 1, e.doc_key


def test_txt_documents(entries, texts):
    for e in _docs(entries, "txt"):
        text = texts[e.doc_key]
        assert 1500 <= len(text) <= 4000, (e.doc_key, len(text))
        assert "```" not in text, e.doc_key
        assert not any(line.startswith(("#", "|")) for line in text.splitlines()), e.doc_key


# ---------------------------------------------------------------------------
# 커밋
# ---------------------------------------------------------------------------


def test_commits(entries, commits):
    hashes = [e.commit_hash for e in entries if e.source_kind == "git_commit"]
    assert len(hashes) == len(set(hashes)) == 20
    assert all(_HASH_RE.match(h) for h in hashes)
    assert len(commits) == 20
    assert sum(1 for c in commits.values() if 3 <= len(c.changed_files) <= 6) >= 12
    assert sum(1 for c in commits.values() if len(_build_commit_text(c)) > 800) >= 14
    assert all(c.author_email.endswith("@example.com") for c in commits.values())


# ---------------------------------------------------------------------------
# 케이스
# ---------------------------------------------------------------------------


def test_cases_ids_and_origin(cases, seeds):
    assert len(seeds) == _N_SEEDS
    assert [c.id for c in seeds] == [f"s{i:03d}" for i in range(1, _N_SEEDS + 1)]
    assert all(c.seed_id is None for c in seeds)
    # 씨앗이 파일 앞 72건이고, 증강 케이스는 그 뒤에만 붙는다.
    assert cases[:_N_SEEDS] == seeds
    assert all(c.origin == "paraphrase" for c in cases[_N_SEEDS:])


def test_cases_distribution(seeds):
    counts = Counter((c.category, c.split) for c in seeds)
    expected = {
        (cat, split): n
        for cat, (tune, holdout) in _EXPECTED_DISTRIBUTION.items()
        for split, n in (("tune", tune), ("holdout", holdout))
    }
    assert dict(counts) == expected


def test_cases_substrings_and_keys(cases, entries):
    by_key = {e.doc_key: e for e in entries}
    for c in cases:
        assert 1 <= len(c.expected_substrings) <= 2, c.id
        assert all(20 <= len(s) <= 300 for s in c.expected_substrings), c.id
        for key in c.expected_doc_keys + c.forbidden_doc_keys:
            assert key in by_key, (c.id, key)
        targets = [by_key[k] for k in c.expected_doc_keys]
        assert targets, c.id
        for t in targets:
            if c.category == "git_commit":
                assert t.source_kind == "git_commit", c.id
            elif c.category == "plain_text":
                assert t.source_kind == "document" and t.file.endswith(".txt"), c.id
            else:
                assert t.source_kind == "document" and t.file.endswith(".md"), c.id


def test_validate_substrings_clean(cases, texts):
    assert validate_substrings(cases, texts) == []


def test_question_does_not_contain_answer(cases):
    for c in cases:
        question = normalize_ws(c.question)
        for sub in c.expected_substrings:
            assert normalize_ws(sub) not in question, c.id


def test_late_commit_substrings_and_forbidden(seeds, texts):
    late = 0
    for c in seeds:
        if c.category != "git_commit":
            continue
        text = normalize_ws(texts[c.expected_doc_keys[0]])
        for sub in c.expected_substrings:
            if text.find(normalize_ws(sub)) >= 800:
                late += 1
    assert late >= 8
    assert sum(1 for c in seeds if c.forbidden_doc_keys) >= 9


# ---------------------------------------------------------------------------
# 긴 문서 보강(xlong) 씨앗 규칙
# ---------------------------------------------------------------------------


def _xlong_cases(cases, entries):
    keys = {e.doc_key for e in _docs(entries, "xlong")}
    return [c for c in cases if c.expected_doc_keys[0] in keys]


def _answer_positions(case, text):
    """정답 문구의 원문 내 시작 오프셋 목록. 원문에서 그대로 복사한 문구여야 한다."""
    positions = [text.find(sub) for sub in case.expected_substrings]
    assert all(p >= 0 for p in positions), case.id
    return positions


def test_xlong_cases_distribution(seeds, entries):
    xlong = _xlong_cases(seeds, entries)
    assert [c.id for c in xlong] == [f"s{i:03d}" for i in range(61, _N_SEEDS + 1)]
    by_doc: dict[str, list] = {}
    for c in xlong:
        assert len(c.expected_doc_keys) == 1, c.id
        by_doc.setdefault(c.expected_doc_keys[0], []).append(c)
    assert len(by_doc) == 3
    for key, group in by_doc.items():
        assert Counter(c.category for c in group) == _XLONG_PER_DOC, key
        assert {c.split for c in group} == {"tune", "holdout"}, key


def test_xlong_answer_positions(seeds, entries, texts):
    """문서마다 뒤 1/3에 1건 이상, 전체 12건 중 앞 1/3은 3건 이하, 같은 문서의 정답끼리 1,500자 이상."""
    front = 0
    by_doc: dict[str, list[tuple[str, int]]] = {}
    for c in _xlong_cases(seeds, entries):
        key = c.expected_doc_keys[0]
        first = _answer_positions(c, texts[key])[0]
        front += first < len(texts[key]) / 3
        by_doc.setdefault(key, []).append((c.id, first))
    assert front <= 3
    for key, items in by_doc.items():
        assert any(pos >= len(texts[key]) * 2 / 3 for _, pos in items), key
        ordered = sorted(pos for _, pos in items)
        assert all(b - a >= 1500 for a, b in zip(ordered, ordered[1:])), (key, ordered)


def test_xlong_section_answers(seeds, entries, texts):
    """섹션 질문: 정답은 상위 H2 제목에서 1,600자 이상 뒤에 있고, 형제 섹션에 숫자만 다른 같은 문장이 있다.

    1,600자는 청크 크기(1,500자)보다 커서 제목 줄과 정답이 한 청크에 함께 들어갈 수 없는 거리다.
    질문에는 정답의 숫자가 없어야 한다(상위 제목에 있는 숫자는 제외).
    """
    n = 0
    for c in _xlong_cases(seeds, entries):
        if c.category != "long_doc_section":
            continue
        n += 1
        text = texts[c.expected_doc_keys[0]]
        sections = _h2_sections(text)
        for sub, pos in zip(c.expected_substrings, _answer_positions(c, text)):
            title, start, _, _ = next(s for s in sections if s[1] <= pos < s[2])
            assert pos - start >= 1600, (c.id, pos - start)
            assert re.search(r"\d", sub), c.id
            pattern = re.sub(r"(?:\\?\d)+", r"\\d+", re.escape(sub))
            assert len(re.findall(pattern, text)) >= 8, (c.id, sub[:40])
            leaked = set(re.findall(r"\d+", sub)) & set(re.findall(r"\d+", c.question)) - set(re.findall(r"\d+", title))
            assert not leaked, (c.id, leaked)
    assert n == 6


def test_xlong_table_lookup_rows(seeds, entries, texts):
    """30행 이상 표의 20번째 행 이후를 묻는다."""
    for c in _xlong_cases(seeds, entries):
        if c.category != "table_lookup":
            continue
        text = texts[c.expected_doc_keys[0]]
        info = _analyze(text)
        for pos in _answer_positions(c, text):
            span = next((s for s in info["table_rows"] if s[0] <= pos < s[1]), None)
            assert span is not None, c.id
            _, _, table_idx, row = span
            assert info["tables"][table_idx] >= 30, (c.id, info["tables"][table_idx])
            assert row > 20, (c.id, row)


def test_xlong_substrings_occur_once(seeds, entries, texts):
    """형제 섹션끼리 값이 같으면 어느 섹션의 청크든 정답이 되므로, 정답 문구는 문서 안에서 한 번만 나온다."""
    for c in _xlong_cases(seeds, entries):
        text = normalize_ws(texts[c.expected_doc_keys[0]])
        for sub in c.expected_substrings:
            assert text.count(normalize_ws(sub)) == 1, (c.id, sub[:40])


# ---------------------------------------------------------------------------
# preserve_report (오프라인, 수치는 고정하지 않음)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force, mode", [(None, "manifest"), ("md", "forced:md")])
def test_preserve_report_on_real_dataset(entries, cases, force, mode):
    report = preserve_report(entries, cases, force_doc_type=force)
    assert report["doc_type_mode"] == mode
    assert len(report["cases"]) == len(cases)
    assert report["overall"]["n_cases"] == len(cases)
    assert set(report["chunk_counts"]["by_source_kind"]) == {"document", "git_commit"}
    groups = [report["overall"], *report["categories"].values(), *report["splits"].values()]
    for g in groups:
        assert 0.0 <= g["substring_rate"] <= 1.0
        assert 0.0 <= g["case_rate"] <= 1.0


# ---------------------------------------------------------------------------
# 오프라인 스모크 (가짜 임베딩)
# ---------------------------------------------------------------------------


def _fake_vector(text: str) -> list[float]:
    vec = [0.0] * _DIM
    compact = "".join(text.split())
    grams = [compact[i : i + 2] for i in range(len(compact) - 1)] or [compact or " "]
    for gram in grams:
        vec[int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % _DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


async def _fake_embed_texts(texts, **kwargs):
    return EmbedResult(
        embeddings=[_fake_vector(t) for t in texts],
        embedding_model="fake-embedding",
        embedding_model_version="fake-1",
        total_tokens=0.0,
        provider_tokens=len(texts),
    )


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    """_collect_records가 os.environ을 직접 바꾸므로 setenv로 원복을 보장하고 캐시를 전후로 비웁니다."""
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vs-placeholder"))
    monkeypatch.setenv("METRICS_DIR", str(tmp_path / "metrics-placeholder"))
    monkeypatch.delenv("RUN_LIVE_LLM", raising=False)
    get_settings.cache_clear()
    get_vector_store.cache_clear()
    yield
    get_settings.cache_clear()
    get_vector_store.cache_clear()


def test_offline_smoke_on_real_dataset(monkeypatch, isolated_env, entries, cases):
    monkeypatch.setattr("app.pipelines.document_ingestion.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("app.pipelines.git_ingestion.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("app.core.rag.retriever.embed_texts", _fake_embed_texts)

    records = asyncio.run(rag_eval._collect_records(None, _TOP_K, STRUCT_MANIFEST, STRUCT_CASES))

    assert len(records) == len(cases)
    manifest_keys = {e.doc_key for e in entries}
    keys = {i["doc_key"] for r in records for i in r["retrieved"]}
    assert not any(k.startswith("unknown:") for k in keys)
    assert keys <= manifest_keys
    assert any(r["category"] == "git_commit" for r in records)
    assert sum(1 for r in records if r["category"] == "git_commit") == sum(
        1 for c in cases if c.category == "git_commit"
    )

    metrics = rag_eval.compute_metrics(records, k=_TOP_K)
    assert {"tune", "holdout"} <= metrics["splits"].keys()
    assert "seed" in metrics["origins"]
    if len(cases) > _N_SEEDS:
        assert "paraphrase" in metrics["origins"]
    assert metrics["overall"]["n_chunk_recall_scored"] == sum(1 for c in cases if c.expected_substrings)
    assert metrics["doc_groups"]["xlong"]["n"] == len(_xlong_cases(cases, entries))
    assert all(r["doc_group"] in {"long", "mid", "txt", "git", "xlong"} for r in records)
    assert all(r["doc_group"] == "git" for r in records if r["category"] == "git_commit")
    assert "doc_groups" in rag_eval.compute_metrics(records, k=_TOP_K)


# ---------------------------------------------------------------------------
# 증강(paraphrase) 케이스 불변식 (증강이 0건이어도 통과)
# ---------------------------------------------------------------------------


# 동결한 데이터셋(2026-12-14). 문서, 커밋, 케이스 중 하나라도 바뀌면 값이 달라진다.
# 바꿔야 한다면 그 전에 잰 기준선과는 비교할 수 없게 되므로 기준선부터 다시 잰다(docs/rag-eval.md의 "데이터셋 동결").
_FROZEN_SHA256 = "1b08ea634f4ed814031c1d6bd190727a56096edd536bd65f2ac70c587b3909db"


def test_dataset_frozen(cases, seeds):
    paraphrases = [c for c in cases if c.origin == "paraphrase"]
    assert len(cases) == 216 and len(paraphrases) == 144
    per_seed = Counter(c.seed_id for c in paraphrases)
    assert set(per_seed) == {s.id for s in seeds} and set(per_seed.values()) == {2}
    assert Counter(c.note.split("; ")[0] for c in paraphrases) == {
        "paraphrase: colloquial": 48,
        "paraphrase: keyword": 48,
        "paraphrase: synonym": 48,
    }
    assert Counter(c.split for c in cases) == {"tune": 147, "holdout": 69}
    assert dataset_sha256(STRUCT_MANIFEST, STRUCT_CASES) == _FROZEN_SHA256


def test_paraphrase_invariants(cases, seeds):
    seed_by_id = {s.id: s for s in seeds}
    seed_index = {s.id: i for i, s in enumerate(seeds)}
    paraphrases = [c for c in cases if c.origin == "paraphrase"]
    by_seed: dict[str, list] = {}
    for c in paraphrases:
        match = re.fullmatch(r"(s\d{3})-p([12])", c.id)
        assert match, c.id
        assert c.seed_id == match.group(1) and c.seed_id in seed_by_id, c.id
        by_seed.setdefault(c.seed_id, []).append((int(match.group(2)), c))

    for seed_id, items in by_seed.items():
        numbers = [n for n, _ in items]
        assert len(numbers) <= 2 and len(set(numbers)) == len(numbers), seed_id
        seed = seed_by_id[seed_id]
        for number, c in items:
            assert c.category == seed.category, c.id
            assert c.split == seed.split, c.id
            assert c.expected_doc_keys == seed.expected_doc_keys, c.id
            assert c.forbidden_doc_keys == seed.forbidden_doc_keys, c.id
            assert c.expected_substrings == seed.expected_substrings, c.id
            assert c.access == seed.access, c.id
            match = re.fullmatch(r"paraphrase: (\w+)(?:; edited)?", c.note)
            assert match, (c.id, c.note)
            assert match.group(1) == styles_for(seed_index[seed_id])[number - 1], c.id
            others = [o.question for o in cases if o is not c and o.id != seed_id]
            assert check_candidate(seed.question, c.question, seed.expected_substrings, others) == [], c.id

    order = [(seed_index[c.seed_id], int(c.id[-1])) for c in paraphrases]
    assert order == sorted(order)
