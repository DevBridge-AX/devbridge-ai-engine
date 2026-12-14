"""
질문 증강 CLI(scripts/eval/rag_augment.py)의 오프라인 테스트.

모든 출력은 tmp_path 아래에만 씁니다. 실제 data/eval/ 과 실제 케이스 파일은 건드리지 않습니다.
"""

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from scripts.eval import rag_augment
from scripts.eval.rag_augment import (
    AUGMENT_REVIEW_COLUMNS,
    SEED_REVIEW_COLUMNS,
    build_generation_prompt,
    build_precheck_prompt,
    build_seed_review_rows,
    main,
    read_csv,
    section_path,
    write_csv,
)
from scripts.eval.rag_augment_filters import STYLES, styles_for
from scripts.eval.rag_docset import (
    STRUCT_CASES,
    STRUCT_MANIFEST,
    VALID_CATEGORIES,
    CaseAccess,
    DocEntry,
    RagCase,
    load_cases,
    load_manifest,
    normalize_ws,
    source_texts,
)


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
def texts(entries):
    return source_texts(entries)


def gen_text(question: str, style: str) -> str:
    """원문 질문을 통째로 품은 결정적 바꿔 쓰기(숫자·식별자가 그대로라 필터를 통과한다)."""
    return {
        "colloquial": f"혹시 {question} 바쁘시겠지만 알려주세요",
        "keyword": f"{question} 관련 내용 정리 부탁",
        "synonym": f"궁금한 게 있는데요, {question} 확인 가능할까요",
    }[style]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> Path:
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return Path(path)


def generate_for(input_files: list[Path]) -> list[dict]:
    """생성 입력 파일을 읽어 외부 생성기가 했을 법한 결과 줄을 만든다."""
    out = []
    for path in input_files:
        for rec in read_jsonl(path):
            for style in rec["styles"]:
                out.append({"seed_id": rec["seed_id"], "style": style, "question": gen_text(rec["question"], style)})
    return out


def run(capsys, *argv) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def assert_no_leak(blob: str, cases, label: str) -> None:
    flat = normalize_ws(blob)
    for c in cases:
        for sub in c.expected_substrings:
            assert normalize_ws(sub) not in flat, (label, c.id)
        for key in c.expected_doc_keys:
            assert key not in blob, (label, c.id, key)
        if c.note:
            assert c.note not in blob, (label, c.id, c.note)
    for category in VALID_CATEGORIES:
        assert category not in blob, (label, category)


# ---------------------------------------------------------------------------
# 파이프라인 픽스처(실제 데이터셋, 모듈당 한 번)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """실제 씨앗 72건으로 입력 내보내기 -> 생성 -> 가져오기까지 한 번 돌린 결과 경로 모음."""
    base = tmp_path_factory.mktemp("pipeline")
    assert main(["--export-input", "--out", str(base / "in.jsonl")]) == 0
    inputs = sorted(base.glob("in-b*.jsonl"))
    prompts = sorted(base.glob("in-b*.prompt.txt"))
    generated = write_jsonl(base / "gen.jsonl", generate_for(inputs))
    cands = base / "cands.jsonl"
    assert main(["--import-candidates", str(generated), "--generator", "tester", "--out", str(cands)]) == 0
    return {"base": base, "inputs": inputs, "prompts": prompts, "generated": generated, "cands": cands}


# ---------------------------------------------------------------------------
# CSV 왕복, section_path
# ---------------------------------------------------------------------------


def test_csv_roundtrip(tmp_path):
    rows = [
        {"a": '쉼표, 따옴표 "인용" 그리고 한글', "b": "줄\n바꿈", "c": ""},
        {"a": "‖ ⏎ 【기호】", "b": "plain", "c": "x"},
    ]
    path = tmp_path / "r.csv"
    write_csv(path, ("a", "b", "c"), rows)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert read_csv(path, ("a", "b", "c")) == rows


def test_section_path_cases():
    text = (
        "# 제목\n\n머리말\n\n## 첫 H2\n\n본문 A\n\n### 첫 H3\n\n본문 B\n\n"
        "```\n## 코드 안 H2\n### 코드 안 H3\n```\n\n본문 C\n\n## 둘째 H2\n\n본문 D\n"
    )
    assert section_path(text, text.index("머리말")) == ""
    assert section_path(text, text.index("본문 A")) == "첫 H2"
    assert section_path(text, text.index("본문 B")) == "첫 H2 > 첫 H3"
    assert section_path(text, text.index("본문 C")) == "첫 H2 > 첫 H3"
    assert section_path(text, text.index("본문 D")) == "둘째 H2"
    assert section_path("헤더 없는 문서\n본문", 3) == ""
    # 새 H2가 나오면 앞 H2의 H3는 버린다.
    assert "첫 H3" not in section_path(text, text.index("본문 D"))


# ---------------------------------------------------------------------------
# --export-seed-review / --check-seed-review
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def seed_review(tmp_path_factory):
    path = tmp_path_factory.mktemp("seedreview") / "seed.csv"
    assert main(["--export-seed-review", "--out", str(path)]) == 0
    return path


def test_export_seed_review_real_dataset(seed_review, seeds, entries):
    assert seed_review.read_bytes().startswith(b"\xef\xbb\xbf")
    assert seed_review.with_suffix(".guide.txt").is_file()
    with seed_review.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == SEED_REVIEW_COLUMNS
        rows = list(reader)
    assert len(rows) == 72
    assert [r["seed_id"] for r in rows] == [s.id for s in seeds]
    assert all(r["verdict"] == "" and r["comment"] == "" for r in rows)
    by_key = {e.doc_key: e for e in entries}
    for row, seed in zip(rows, seeds):
        assert row["question"] == seed.question
        assert row["doc_key"] == ";".join(seed.expected_doc_keys)
        for sub in seed.expected_substrings:
            assert "【" + sub.replace("\n", " ⏎ ") + "】" in row["answer_context"]
        assert "answer-not-found" not in row["flags"]
        entry = by_key[seed.expected_doc_keys[0]]
        if entry.source_kind == "git_commit" or entry.file.endswith(".txt"):
            assert row["section_path"] == "", seed.id
        else:
            assert row["section_path"] != "", seed.id
    assert sum("header-only-clue" in r["flags"] for r in rows) == 19
    two = [r for r in rows if " ‖ " in r["expected_substring"]]
    assert len(two) == sum(1 for s in seeds if len(s.expected_substrings) == 2)


def test_seed_review_row_joins_two_substrings():
    """정답 문구가 2개인 씨앗은 문구, 섹션 제목, 문맥을 각각 ' ‖ '로 이어 한 행에 담는다."""
    text = "# 문서\n\n## 1. 첫 섹션\n\n첫 번째 정답 문장입니다.\n\n## 2. 둘째 섹션\n\n### 2.1 하위\n\n두 번째 정답 문장입니다.\n"
    entry = DocEntry(
        doc_key="doc-a", file="a.md", title="문서", document_type="SPEC", task_id=None,
        sensitivity_level="normal", topic="t", note="",
    )
    seed = RagCase(
        id="s001", category="long_doc_section", question="두 문장을 모두 묻는 질문입니다",
        expected_doc_keys=["doc-a"], forbidden_doc_keys=[],
        access=CaseAccess(accessible_task_ids=None, can_view_restricted=True), note="",
        expected_substrings=["첫 번째 정답 문장입니다.", "두 번째 정답 문장입니다."], split="tune", origin="seed",
    )
    (row,) = build_seed_review_rows([seed], [entry], {"doc-a": text})
    assert row["expected_substring"] == "첫 번째 정답 문장입니다. ‖ 두 번째 정답 문장입니다."
    assert row["section_path"] == "1. 첫 섹션 ‖ 2. 둘째 섹션 > 2.1 하위"
    assert row["answer_context"].count("【") == 2 and row["answer_context"].count(" ‖ ") == 1
    assert row["flags"] == ""


def _read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_check_seed_review_errors_and_summary(seed_review, seeds, tmp_path, capsys):
    rows = _read_rows(seed_review)

    def write(name, mutate):
        copy = [dict(r) for r in rows]
        mutate(copy)
        path = tmp_path / name
        write_csv(path, SEED_REVIEW_COLUMNS, copy)
        return path

    # 빈 verdict
    path = write("empty.csv", lambda rs: [r.update(verdict="ok") for r in rs[1:]])
    code, out, err = run(capsys, "--check-seed-review", path)
    assert code == 1 and "s001" in err and out == ""

    # 모르는 값
    def unknown_value(rs):
        for r in rs:
            r["verdict"] = "ok"
        rs[0]["verdict"] = "maybe"

    path = write("unknown.csv", unknown_value)
    code, _, err = run(capsys, "--check-seed-review", path)
    assert code == 1 and "maybe" in err

    # 씨앗 집합 불일치
    def drop_and_add(rs):
        for r in rs:
            r["verdict"] = "ok"
        rs.pop()
        rs.append({**rs[0], "seed_id": "s999"})

    code, _, err = run(capsys, "--check-seed-review", write("mismatch.csv", drop_and_add))
    assert code == 1 and "s072" in err and "s999" in err

    # 정상
    def fine(rs):
        for r in rs:
            r["verdict"] = " OK "
        rs[1].update(verdict="ng", comment="답이 문서의 다른 곳에도 있음")
        rs[2].update(verdict="Ng", comment="")
        rs[3].update(question="직접 고쳐 쓴 질문입니다")

    code, out, err = run(capsys, "--check-seed-review", write("fine.csv", fine))
    assert code == 0 and err == ""
    assert "ok 70건, ng 2건" in out
    assert "ng s002: 답이 문서의 다른 곳에도 있음" in out
    assert "ng s003:" in out
    assert "question-edited s004: 직접 고쳐 쓴 질문입니다" in out
    assert "question-edited s001" not in out


def test_check_seed_review_does_not_touch_cases(seed_review, tmp_path, capsys):
    rows = _read_rows(seed_review)
    for r in rows:
        r["verdict"] = "ok"
    path = tmp_path / "ok.csv"
    write_csv(path, SEED_REVIEW_COLUMNS, rows)
    before = STRUCT_CASES.read_bytes()
    assert run(capsys, "--check-seed-review", path)[0] == 0
    assert STRUCT_CASES.read_bytes() == before


# ---------------------------------------------------------------------------
# --export-input, 프롬프트
# ---------------------------------------------------------------------------


def test_export_input_batches_and_keys(pipeline, seeds):
    inputs, prompts = pipeline["inputs"], pipeline["prompts"]
    assert [p.name for p in inputs] == ["in-b1.jsonl", "in-b2.jsonl", "in-b3.jsonl"]
    assert [p.name for p in prompts] == ["in-b1.prompt.txt", "in-b2.prompt.txt", "in-b3.prompt.txt"]
    records = [r for p in inputs for r in read_jsonl(p)]
    assert [len(read_jsonl(p)) for p in inputs] == [24, 24, 24]
    assert [r["seed_id"] for r in records] == [s.id for s in seeds]
    for i, (rec, seed) in enumerate(zip(records, seeds)):
        assert set(rec) == {"seed_id", "question", "styles"}
        assert rec["question"] == seed.question
        assert tuple(rec["styles"]) == styles_for(i)
    for path, prompt_path in zip(inputs, prompts):
        batch = read_jsonl(path)
        assert prompt_path.read_text(encoding="utf-8") == build_generation_prompt(batch)


def test_export_input_has_no_leak(pipeline, cases):
    for path in pipeline["inputs"] + pipeline["prompts"]:
        assert_no_leak(path.read_text(encoding="utf-8"), cases, path.name)
    assert_no_leak(build_generation_prompt([]), cases, "empty prompt")


def test_build_generation_prompt_contents():
    prompt = build_generation_prompt([{"seed_id": "s001", "question": "질문입니다 뭘까요", "styles": ["colloquial", "keyword"]}])
    for style in STYLES:
        assert style in prompt
    assert '{"seed_id"' in prompt and '"style"' in prompt and '"question"' in prompt
    assert "코드 펜스" in prompt
    assert prompt.rstrip().endswith('"styles": ["colloquial", "keyword"]}')
    assert "8자 이상 200자 이하" in prompt


def test_export_input_batch_size_option(tmp_path, capsys):
    code, out, _ = run(capsys, "--export-input", "--batch-size", "30", "--out", tmp_path / "x.jsonl")
    assert code == 0
    assert [len(read_jsonl(p)) for p in sorted(tmp_path.glob("x-b*.jsonl"))] == [30, 30, 12]


# ---------------------------------------------------------------------------
# --import-candidates
# ---------------------------------------------------------------------------


def test_import_candidates_real_pipeline(pipeline, seeds, capsys):
    records = read_jsonl(pipeline["cands"])
    assert len(records) == 144
    assert all(list(r) == list(rag_augment.CANDIDATE_KEYS) for r in records)
    assert all(r["filter_reasons"] == [] and r["attempt"] == 1 for r in records)
    assert all(r["precheck"] is None and r["precheck_reason"] is None for r in records)
    assert all(r["generator"] == "tester" for r in records)
    expected_order = [(s.id, st) for i, s in enumerate(seeds) for st in styles_for(i)]
    assert [(r["seed_id"], r["style"]) for r in records] == expected_order


def test_import_candidates_multi_files_fence_blank_and_sorting(tmp_path, seeds, capsys):
    lines = [
        {"seed_id": s.id, "style": st, "question": gen_text(s.question, st)}
        for i, s in enumerate(seeds[:3])
        for st in styles_for(i)
    ]
    f1 = tmp_path / "g1.txt"
    f1.write_text(
        "```json\n"
        + "\n\n".join(json.dumps(r, ensure_ascii=False) for r in reversed(lines[3:]))
        + "\n```\n",
        encoding="utf-8",
    )
    f2 = write_jsonl(tmp_path / "g2.txt", lines[:3])
    out = tmp_path / "c.jsonl"
    code, stdout, _ = run(capsys, "--import-candidates", f1, f2, "--generator", "g", "--out", out)
    assert code == 0
    records = read_jsonl(out)
    assert [(r["seed_id"], r["style"]) for r in records] == [(r["seed_id"], r["style"]) for r in lines]
    assert "생성 6건, 통과 6건" in stdout
    assert "통과 후보가 2개 미만인 씨앗 69건" in stdout
    assert "s004" in stdout and "s001" not in stdout.split("2개 미만인 씨앗")[1]
    assert "통과 후보가 없는 (씨앗, 유형): 138건 / 전체 144건" in stdout


def test_import_candidates_error_paths(tmp_path, seeds, capsys):
    good = {"seed_id": "s001", "style": "colloquial", "question": gen_text(seeds[0].question, "colloquial")}
    out = tmp_path / "c.jsonl"

    def attempt(records_or_text, *extra):
        path = tmp_path / "in.txt"
        if isinstance(records_or_text, str):
            path.write_text(records_or_text, encoding="utf-8")
        else:
            write_jsonl(path, records_or_text)
        return run(capsys, "--import-candidates", path, "--generator", "g", "--out", out, *extra)

    code, _, err = attempt([{**good, "seed_id": "s999"}])
    assert code == 1 and "s999" in err and "in.txt:1" in err
    code, _, err = attempt([{**good, "style": "synonym"}])
    assert code == 1 and "배정되지 않은" in err
    code, _, err = attempt([good, good])
    assert code == 1 and "중복" in err and "in.txt:2" in err
    code, _, err = attempt(json.dumps(good, ensure_ascii=False) + "\n이건 JSON이 아님\n")
    assert code == 1 and "in.txt:2" in err
    code, _, err = attempt('{"seed_id": "s001", "style": "colloquial"}\n')
    assert code == 1 and "question" in err and "in.txt:1" in err
    assert not out.exists()

    with pytest.raises(SystemExit) as exc:
        main(["--import-candidates", str(tmp_path / "in.txt"), "--out", str(out)])
    assert exc.value.code == 2


def test_import_filter_reasons_and_duplicates(tmp_path, seeds, capsys):
    s1 = seeds[0]
    first = gen_text(s1.question, "colloquial")
    lines = [
        {"seed_id": s1.id, "style": "colloquial", "question": first},
        # 앞 후보와 문장부호·공백만 다름 -> 뒤의 것이 duplicate
        {"seed_id": s1.id, "style": "keyword", "question": first.replace(" ", "  ") + "!!"},
        # 짧고 숫자도 바뀜
        {"seed_id": seeds[1].id, "style": "keyword", "question": "짧다 3"},
        {"seed_id": seeds[1].id, "style": "synonym", "question": gen_text(seeds[1].question, "synonym")},
    ]
    src = write_jsonl(tmp_path / "g.jsonl", lines)
    out = tmp_path / "c.jsonl"
    code, stdout, _ = run(capsys, "--import-candidates", src, "--generator", "g", "--out", out)
    assert code == 0
    by_key = {(r["seed_id"], r["style"]): r for r in read_jsonl(out)}
    assert by_key[(s1.id, "colloquial")]["filter_reasons"] == []
    assert "duplicate" in by_key[(s1.id, "keyword")]["filter_reasons"]
    bad = by_key[(seeds[1].id, "keyword")]["filter_reasons"]
    assert "length" in bad and "digits" in bad
    assert by_key[(seeds[1].id, "synonym")]["filter_reasons"] == []
    assert "length 1건" in stdout and "duplicate 1건" in stdout
    assert "생성 4건, 통과 2건, 탈락 2건" in stdout


# ---------------------------------------------------------------------------
# --only-missing / --merge
# ---------------------------------------------------------------------------


def test_only_missing_and_merge(pipeline, seeds, tmp_path, capsys):
    cands = read_jsonl(pipeline["cands"])
    broken = [dict(r) for r in cands]
    # s001 colloquial을 짧은 문장으로 바꿔 탈락시키고, s002는 keyword 후보를 아예 뺀다.
    broken[0]["question"] = "짧음"
    broken = [r for r in broken if (r["seed_id"], r["style"]) != ("s002", "keyword")]
    src = write_jsonl(tmp_path / "gen.jsonl", [{k: r[k] for k in ("seed_id", "style", "question")} for r in broken])
    cpath = tmp_path / "c.jsonl"
    assert run(capsys, "--import-candidates", src, "--generator", "g1", "--out", cpath)[0] == 0
    records = read_jsonl(cpath)
    assert records[0]["filter_reasons"] == ["length"]

    code, out, _ = run(capsys, "--export-input", "--only-missing", cpath, "--out", tmp_path / "m.jsonl")
    assert code == 0
    files = sorted(tmp_path.glob("m-b*.jsonl"))
    assert len(files) == 1 and len(sorted(tmp_path.glob("m-b*.prompt.txt"))) == 1
    missing = read_jsonl(files[0])
    assert missing == [
        {"seed_id": "s001", "question": seeds[0].question, "styles": ["colloquial"]},
        {"seed_id": "s002", "question": seeds[1].question, "styles": ["keyword"]},
    ]
    assert files[0].with_name("m-b1.prompt.txt").read_text(encoding="utf-8") == build_generation_prompt(missing)

    # 재생성분을 합친다.
    regen = write_jsonl(tmp_path / "regen.jsonl", generate_for([files[0]]))
    merged = tmp_path / "merged.jsonl"
    code, out, _ = run(
        capsys, "--import-candidates", regen, "--generator", "g2", "--merge", cpath, "--out", merged
    )
    assert code == 0
    final = read_jsonl(merged)
    assert len(final) == 144
    by_key = {(r["seed_id"], r["style"]): r for r in final}
    assert by_key[("s001", "colloquial")]["attempt"] == 2
    assert by_key[("s001", "colloquial")]["filter_reasons"] == []
    assert by_key[("s001", "colloquial")]["generator"] == "g2"
    assert by_key[("s002", "keyword")]["attempt"] == 1
    assert by_key[("s001", "keyword")]["generator"] == "g1"
    assert [(r["seed_id"], r["style"]) for r in final] == [(r["seed_id"], r["style"]) for r in cands]
    assert "통과 후보가 2개 미만인 씨앗 0건" in out

    # 더 낼 것이 없으면 파일을 만들지 않는다.
    code, out, _ = run(capsys, "--export-input", "--only-missing", merged, "--out", tmp_path / "none.jsonl")
    assert code == 0 and "없습니다" in out
    assert not list(tmp_path.glob("none-b*"))

    # 통과해 있는 (씨앗, 유형)을 다시 넣으면 오류
    again = write_jsonl(
        tmp_path / "again.jsonl",
        [{"seed_id": "s001", "style": "keyword", "question": gen_text(seeds[0].question, "keyword") + " 또"}],
    )
    code, _, err = run(
        capsys, "--import-candidates", again, "--generator", "g3", "--merge", merged, "--out", tmp_path / "x.jsonl"
    )
    assert code == 1 and "이미 통과" in err
    assert not (tmp_path / "x.jsonl").exists()


def test_merge_checks_new_against_existing_passed(pipeline, seeds, tmp_path, capsys):
    """기존에 통과한 후보와 같은 문장이면 새로 들어온 쪽이 duplicate."""
    cands = read_jsonl(pipeline["cands"])
    cpath = tmp_path / "c.jsonl"
    broken = [dict(r) for r in cands]
    broken[0]["question"] = "짧음"
    write_jsonl(cpath, [{**broken[0], "filter_reasons": ["length"]}, *cands[1:]])
    dup = write_jsonl(
        tmp_path / "dup.jsonl",
        [{"seed_id": "s001", "style": "colloquial", "question": cands[1]["question"]}],
    )
    out = tmp_path / "o.jsonl"
    assert run(capsys, "--import-candidates", dup, "--generator", "g", "--merge", cpath, "--out", out)[0] == 0
    first = read_jsonl(out)[0]
    assert first["attempt"] == 2 and "duplicate" in first["filter_reasons"]


# ---------------------------------------------------------------------------
# --export-precheck-input / --set-precheck
# ---------------------------------------------------------------------------


def test_precheck_flow(pipeline, cases, tmp_path, capsys):
    cands = read_jsonl(pipeline["cands"])
    cpath = tmp_path / "c.jsonl"
    cands[0]["filter_reasons"] = ["length"]  # s001 colloquial은 탈락 후보로 취급
    write_jsonl(cpath, cands)

    pre = tmp_path / "pre.jsonl"
    assert run(capsys, "--export-precheck-input", cpath, "--out", pre)[0] == 0
    records = read_jsonl(pre)
    assert len(records) == 143
    assert all(set(r) == {"seed_id", "style", "seed_question", "candidate"} for r in records)
    assert (records[0]["seed_id"], records[0]["style"]) == ("s001", "keyword")
    prompt = pre.with_suffix(".prompt.txt")
    assert prompt.read_text(encoding="utf-8") == build_precheck_prompt(records)
    assert_no_leak(pre.read_text(encoding="utf-8") + prompt.read_text(encoding="utf-8"), cases, "precheck")
    for word in ("same", "different", "unsure"):
        assert word in prompt.read_text(encoding="utf-8")

    def verdict_file(items):
        return write_jsonl(tmp_path / "v.jsonl", [{"seed_id": s, "style": st, "verdict": v, "reason": r} for s, st, v, r in items])

    # 오류 경로
    for items, needle in (
        ([("s001", "keyword", "maybe", "x")], "maybe"),
        ([("s999", "keyword", "same", "x")], "s999"),
        ([("s001", "colloquial", "same", "x")], "탈락"),
        ([("s001", "keyword", "same", "x"), ("s001", "keyword", "different", "y")], "중복"),
    ):
        before = cpath.read_bytes()
        code, _, err = run(capsys, "--set-precheck", verdict_file(items), "--candidates", cpath)
        assert code == 1 and needle in err, items
        assert cpath.read_bytes() == before
    with pytest.raises(SystemExit):
        main(["--set-precheck", str(verdict_file([]))])

    # 제자리 갱신
    items = [("s001", "keyword", "same", "같다"), ("s002", "keyword", "different", "대상이 바뀜"), ("s002", "synonym", "unsure", "모호")]
    code, out, _ = run(capsys, "--set-precheck", verdict_file(items), "--candidates", cpath)
    assert code == 0
    assert "same 1건, different 1건, unsure 1건" in out
    assert "판정이 없는 통과 후보: 140건" in out
    by_key = {(r["seed_id"], r["style"]): r for r in read_jsonl(cpath)}
    assert by_key[("s002", "keyword")]["precheck"] == "different"
    assert by_key[("s002", "keyword")]["precheck_reason"] == "대상이 바뀜"
    assert by_key[("s003", "synonym")]["precheck"] is None

    # --out이 있으면 원본은 그대로
    other = tmp_path / "other.jsonl"
    snapshot = cpath.read_bytes()
    items2 = [("s003", "synonym", "same", "ok")]
    assert run(capsys, "--set-precheck", verdict_file(items2), "--candidates", cpath, "--out", other)[0] == 0
    assert cpath.read_bytes() == snapshot
    assert {(r["seed_id"], r["style"]): r for r in read_jsonl(other)}[("s003", "synonym")]["precheck"] == "same"


# ---------------------------------------------------------------------------
# --export-review
# ---------------------------------------------------------------------------


def test_export_review(pipeline, seeds, tmp_path, capsys):
    cands = read_jsonl(pipeline["cands"])
    s1 = seeds[0]
    assert "header-only-clue" in s1.note
    # s001 colloquial: 대상 이름 '용인'을 뺀 후보, s001 keyword: 필터 탈락
    cands[0]["question"] = "그 센터에서 동기화는 몇 초마다 돌고 재시도는 몇 번 하나요"
    cands[0]["precheck"], cands[0]["precheck_reason"] = "different", "센터 이름이 빠짐"
    cands[1]["filter_reasons"] = ["length"]
    cands[2]["precheck"], cands[2]["precheck_reason"] = "same", "같다"
    cpath = write_jsonl(tmp_path / "c.jsonl", cands)
    out = tmp_path / "review.csv"
    code, stdout, _ = run(capsys, "--export-review", cpath, "--out", out)
    assert code == 0 and "143행" in stdout
    assert out.read_bytes().startswith(b"\xef\xbb\xbf") and out.with_suffix(".guide.txt").is_file()
    with out.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == AUGMENT_REVIEW_COLUMNS
        rows = list(reader)
    assert len(rows) == 143
    assert (rows[0]["seed_id"], rows[0]["style"]) == ("s001", "colloquial")
    assert all(r["verdict"] == "" for r in rows)
    assert ("s001", "keyword") not in {(r["seed_id"], r["style"]) for r in rows}
    first = rows[0]
    flags = first["flags"].split(";")
    assert flags[0] == "header-only-clue"
    assert "target-term-missing:용인" in flags
    assert "target-term-missing:센터" not in flags
    assert first["precheck"] == "different: 센터 이름이 빠짐"
    assert first["seed_question"] == s1.question
    assert first["expected_substring"] == s1.expected_substrings[0]
    assert first["category"] == s1.category and first["split"] == s1.split
    assert rows[1]["precheck"] == "same"  # s002 colloquial? (s001 keyword 다음 행)
    assert [r for r in rows if r["precheck"] == ""]
    plain = next(r for r in rows if r["seed_id"] == "s003")
    assert "header-only-clue" not in plain["flags"]


# ---------------------------------------------------------------------------
# --apply-review: 합성 케이스
# ---------------------------------------------------------------------------


def _synthetic_cases(path: Path, trailing_newline: bool = True) -> list[dict]:
    seeds = []
    questions = [
        "결제 서비스의 승인 타임아웃은 몇 초인가요 알려주세요",
        "배송 센터의 야간 점검 시간은 언제부터 시작하나요",
        "쿠폰 발급 큐의 재시도 횟수는 몇 회까지인가요 확인 부탁",
        "회원 등급 산정 기준일은 매월 며칠인지 궁금합니다",
    ]
    for i, q in enumerate(questions, start=1):
        seeds.append(
            {
                "id": f"s{i:03d}",
                "category": "single_doc" if i % 2 else "table_lookup",
                "question": q,
                "expected_doc_keys": [f"doc-{i}"],
                "forbidden_doc_keys": ["other"] if i == 2 else [],
                "access": {"accessible_task_ids": ["T1"] if i == 3 else None, "can_view_restricted": i != 4},
                "note": "합성",
                "expected_substrings": [f"정답 문구 {i}번 입니다"],
                "split": "tune" if i % 2 else "holdout",
                "origin": "seed",
            }
        )
    text = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in seeds)
    if not trailing_newline:
        text = text.rstrip("\n")
    path.write_text(text, encoding="utf-8")
    return seeds


class Synthetic:
    def __init__(self, tmp_path: Path, capsys, trailing_newline: bool = True):
        self.tmp = tmp_path
        self.capsys = capsys
        self.cases = tmp_path / "cases.jsonl"
        self.seeds = _synthetic_cases(self.cases, trailing_newline)
        gen = []
        for i, seed in enumerate(self.seeds):
            for style in styles_for(i):
                gen.append({"seed_id": seed["id"], "style": style, "question": gen_text(seed["question"], style)})
        self.gen = write_jsonl(tmp_path / "gen.jsonl", gen)
        self.cands = tmp_path / "cands.jsonl"
        code, _, err = run(
            capsys, "--import-candidates", self.gen, "--generator", "g", "--cases", self.cases, "--out", self.cands
        )
        assert code == 0, err

    def rows(self, verdict="ok", **overrides) -> list[dict]:
        """후보 파일의 통과 후보마다 검수 행을 만든다. overrides: {(seed_id, style): {열: 값}}"""
        out = []
        question_of = {s["id"]: s["question"] for s in self.seeds}
        for rec in read_jsonl(self.cands):
            row = {c: "" for c in AUGMENT_REVIEW_COLUMNS}
            row.update(
                seed_id=rec["seed_id"],
                style=rec["style"],
                seed_question=question_of[rec["seed_id"]],
                candidate=rec["question"],
                verdict=verdict,
            )
            row.update(overrides.get((rec["seed_id"], rec["style"]), {}))
            out.append(row)
        return out

    def csv(self, rows, name="review.csv") -> Path:
        path = self.tmp / name
        write_csv(path, AUGMENT_REVIEW_COLUMNS, rows)
        return path

    def apply(self, rows, *extra, name="review.csv"):
        return run(
            self.capsys, "--apply-review", self.csv(rows, name), "--candidates", self.cands, "--cases", self.cases, *extra
        )


def test_apply_review_synthetic_success(tmp_path, capsys):
    syn = Synthetic(tmp_path, capsys)
    original = syn.cases.read_bytes()
    rows = syn.rows()
    # s002 keyword만 ng, s004 colloquial은 직접 고쳐 씀
    for row in rows:
        if (row["seed_id"], row["style"]) == ("s002", "keyword"):
            row.update(verdict="ng", comment="대상이 바뀜")
        if (row["seed_id"], row["style"]) == ("s004", "colloquial"):
            row["candidate"] = "회원 등급 산정 기준일이 매월 며칠인지 좀 알려주실 수 있을까요"
    out = tmp_path / "out.jsonl"
    code, stdout, err = syn.apply(rows, "--out", out)
    assert code == 0, err
    assert syn.cases.read_bytes() == original  # --out이면 원본 그대로
    assert out.read_bytes().startswith(original)

    result = load_cases(out)
    new = [c for c in result if c.origin == "paraphrase"]
    assert [c.id for c in new] == ["s001-p1", "s001-p2", "s002-p2", "s003-p1", "s003-p2", "s004-p1", "s004-p2"]
    by_id = {c.id: c for c in new}
    assert by_id["s002-p2"].note == "paraphrase: synonym"  # 한쪽만 ok여도 번호는 유형 위치
    assert by_id["s001-p1"].note == "paraphrase: colloquial"
    assert by_id["s003-p2"].note == "paraphrase: colloquial"  # s003: (synonym, colloquial)
    assert by_id["s004-p1"].note == "paraphrase: colloquial; edited"
    assert by_id["s004-p1"].question.startswith("회원 등급 산정 기준일이 매월")
    assert by_id["s004-p2"].note == "paraphrase: keyword"
    seed_by_id = {c.id: c for c in result if c.origin == "seed"}
    for c in new:
        s = seed_by_id[c.seed_id]
        assert c.seed_id == s.id and c.origin == "paraphrase"
        assert (c.category, c.split, c.expected_doc_keys, c.forbidden_doc_keys, c.expected_substrings) == (
            s.category,
            s.split,
            s.expected_doc_keys,
            s.forbidden_doc_keys,
            s.expected_substrings,
        )
        assert c.access == s.access
    # 키 순서
    last = json.loads(out.read_text(encoding="utf-8").splitlines()[-1])
    assert list(last) == list(rag_augment.CASE_KEYS)
    assert "추가 7건" in stdout and "고쳐 쓴 1건, ng 1건" in stdout
    assert "씨앗당 분포: 0건 0씨앗, 1건 1씨앗, 2건 3씨앗" in stdout
    assert "colloquial 3건" in stdout


def test_apply_review_default_writes_cases_file(tmp_path, capsys):
    syn = Synthetic(tmp_path, capsys)
    original = syn.cases.read_bytes()
    code, _, err = syn.apply(syn.rows())
    assert code == 0, err
    data = syn.cases.read_bytes()
    assert data.startswith(original) and len(load_cases(syn.cases)) == 4 + 8
    # 이미 paraphrase가 있으면 다시 반영할 수 없다.
    before = syn.cases.read_bytes()
    code, _, err = syn.apply(syn.rows())
    assert code == 1 and "paraphrase" in err
    assert syn.cases.read_bytes() == before


def test_apply_review_deterministic_two_outputs(tmp_path, capsys):
    syn = Synthetic(tmp_path, capsys)
    rows = syn.rows()
    rows[1]["verdict"] = "ng"
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert syn.apply(rows, "--out", a)[0] == 0
    assert syn.apply(rows, "--out", b)[0] == 0
    assert a.read_bytes() == b.read_bytes()


def test_apply_review_no_trailing_newline(tmp_path, capsys):
    syn = Synthetic(tmp_path, capsys, trailing_newline=False)
    original = syn.cases.read_bytes()
    assert not original.endswith(b"\n")
    out = tmp_path / "o.jsonl"
    assert syn.apply(syn.rows(), "--out", out)[0] == 0
    data = out.read_bytes()
    assert data.startswith(original + b"\n")
    assert data.endswith(b"\n")
    lines = data.decode("utf-8").splitlines()
    assert len(lines) == 12 and all(json.loads(line) for line in lines)
    assert len(load_cases(out)) == 12


def test_apply_review_errors_leave_files_untouched(tmp_path, capsys):
    syn = Synthetic(tmp_path, capsys)
    original = syn.cases.read_bytes()
    out = tmp_path / "never.jsonl"

    def expect_error(rows, needle, name="r.csv"):
        code, _, err = syn.apply(rows, name=name)
        assert code == 1 and needle in err, (needle, err)
        assert syn.cases.read_bytes() == original
        code, _, err = syn.apply(rows, "--out", out, name=name)
        assert code == 1 and not out.exists()

    rows = syn.rows()
    rows[0]["verdict"] = ""
    expect_error(rows, "비어")
    rows = syn.rows()
    rows[0]["verdict"] = "good"
    expect_error(rows, "ok 또는 ng")
    rows = syn.rows()
    rows[0].update(seed_id="s001", style="synonym")  # s001에 배정되지 않은 유형
    expect_error(rows, "통과 후보에 없는")
    rows = syn.rows()
    rows[0]["seed_id"] = "s777"
    expect_error(rows, "통과 후보에 없는")
    rows = syn.rows()
    rows.append(dict(rows[0]))
    expect_error(rows, "중복")
    rows = syn.rows()
    rows[2]["seed_question"] = "예전에 쓰던 씨앗 질문입니다 낡은 CSV"
    expect_error(rows, "낡은 CSV")
    # 고친 후보가 필터 탈락(숫자 추가)
    rows = syn.rows()
    rows[0]["candidate"] = rows[0]["candidate"] + " 3개"
    expect_error(rows, "digits")
    # 고친 후보가 다른 ok 행의 최종 문장과 같음
    rows = syn.rows()
    rows[1]["candidate"] = rows[0]["candidate"].replace("혹시", "혹시  ")
    rows[0]["candidate"] = rows[0]["candidate"]
    expect_error(rows, "duplicate")
    # 정답 누출
    rows = syn.rows()
    rows[0]["candidate"] = "결제 서비스의 승인 타임아웃 질문, 정답 문구 1번 입니다"
    expect_error(rows, "answer_leak")
    # 통과 후보의 행이 빠져 있으면 검수하지 않은 것으로 본다.
    rows = syn.rows()
    dropped = rows.pop(1)
    expect_error(rows, f"검수 행이 없는 통과 후보 1건: ({dropped['seed_id']}, {dropped['style']})")
    # ng 행이면 고친 문장 검사를 하지 않는다.
    rows = syn.rows()
    rows[0].update(verdict="ng", candidate="x")
    code, _, err = syn.apply(rows, "--out", out)
    assert code == 0, err


def test_review_csv_in_other_encoding_is_reported(tmp_path, capsys):
    """표 프로그램이 UTF-8이 아닌 인코딩으로 저장한 CSV는 다시 저장하라고 알린다."""
    syn = Synthetic(tmp_path, capsys)
    original = syn.cases.read_bytes()
    path = syn.csv(syn.rows())
    path.write_bytes(path.read_text(encoding="utf-8-sig").encode("cp949"))
    code, _, err = run(capsys, "--apply-review", path, "--candidates", syn.cands, "--cases", syn.cases)
    assert code == 1 and "CSV UTF-8" in err, err
    assert syn.cases.read_bytes() == original


# ---------------------------------------------------------------------------
# --apply-review: 실제 케이스 파일 복사본
# ---------------------------------------------------------------------------


def test_apply_review_on_real_dataset_copy(pipeline, seeds, tmp_path, capsys):
    # 실제 데이터셋에는 반영된 증강 케이스가 있으므로 씨앗 줄만 원문 그대로 떼어 사본을 만든다.
    cases_copy = tmp_path / "cases.jsonl"
    seed_lines = [
        line
        for line in Path(STRUCT_CASES).read_text(encoding="utf-8").splitlines(keepends=True)
        if json.loads(line)["origin"] == "seed"
    ]
    cases_copy.write_text("".join(seed_lines), encoding="utf-8")
    original = cases_copy.read_bytes()
    review = tmp_path / "review.csv"
    code, _, err = run(
        capsys, "--export-review", pipeline["cands"], "--cases", cases_copy, "--out", review
    )
    assert code == 0, err
    rows = _read_rows(review)
    assert len(rows) == 144
    for r in rows:
        r["verdict"] = "ok"
    rows[0]["verdict"] = "ng"
    write_csv(review, AUGMENT_REVIEW_COLUMNS, rows)

    out = tmp_path / "out.jsonl"
    code, stdout, err = run(
        capsys, "--apply-review", review, "--candidates", pipeline["cands"], "--cases", cases_copy, "--out", out
    )
    assert code == 0, err
    assert cases_copy.read_bytes() == original
    assert out.read_bytes().startswith(original)
    result = load_cases(out)
    assert len(result) == 72 + 143
    assert [c for c in result[:72]] == [c for c in load_cases(cases_copy)]
    new = result[72:]
    order = [(f"{s.id}-p{p}") for s in seeds for p in (1, 2)]
    order.remove("s001-p1")
    assert [c.id for c in new] == order
    assert Counter(c.note for c in new)["paraphrase: colloquial"] == 47
    assert "추가 143건" in stdout
    # 한쪽만 ok였던 씨앗
    assert "씨앗당 분포: 0건 0씨앗, 1건 1씨앗, 2건 71씨앗" in stdout

    # 이미 paraphrase가 들어 있는 파일에는 다시 반영할 수 없다.
    before = out.read_bytes()
    code, _, err = run(
        capsys, "--apply-review", review, "--candidates", pipeline["cands"], "--cases", out, "--out", tmp_path / "o2.jsonl"
    )
    assert code == 1 and not (tmp_path / "o2.jsonl").exists() and out.read_bytes() == before


# ---------------------------------------------------------------------------
# 인자 검증, 소스 검사
# ---------------------------------------------------------------------------


def test_command_is_required_and_exclusive(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["--export-seed-review", "--export-input"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["--export-input", "--merge", str(tmp_path / "x.jsonl")])
    assert exc.value.code == 2


def test_missing_file_is_reported_in_korean(tmp_path, capsys):
    code, _, err = run(capsys, "--check-seed-review", tmp_path / "없음.csv")
    assert code == 1 and err.startswith("오류:")


def test_source_has_no_app_import_or_llm_calls():
    source = Path(rag_augment.__file__).read_text(encoding="utf-8")
    assert "import app" not in source and "from app" not in source
    assert "call_with_model" not in source and "embed_texts" not in source


def test_seed_style_counts(seeds):
    counts = Counter(st for i in range(len(seeds)) for st in styles_for(i))
    assert counts == {s: 48 for s in STYLES}
