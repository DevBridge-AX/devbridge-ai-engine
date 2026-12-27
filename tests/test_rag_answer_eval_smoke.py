"""
scripts/eval/rag_answer_eval.py --live 경로 오프라인 스모크 테스트.

임베딩은 결정적 가짜(문자 bigram 해시 벡터)로, 메인 LLM 스트림과 그라운딩 LLM은 가짜 함수로 대체하므로
네트워크·모델 호출이 없습니다. 답변 품질은 가짜라 의미가 없으며 구조, 매핑, 격리, 메타, 캐시 재집계만 검증합니다.
"""

import hashlib
import json
import math

import pytest

from app.config import get_settings
from app.core.embeddings.embedder import EmbedResult
from app.core.llm.provider import LLMUsage
from app.db.vector_store import get_vector_store
from scripts.eval import rag_answer_eval as ae
from scripts.eval.rag_docset import load_cases, load_manifest

_DIM = 256
_REQUIRED_KEYS = {
    "id",
    "category",
    "split",
    "origin",
    "seed_id",
    "question",
    "expected_doc_keys",
    "expected_substrings",
    "answer",
    "is_groundable",
    "confidence",
    "citations",
    "answer_facts",
    "latency_ms",
    "ttft_ms",
    "token_usage",
    "scores",
    "cited_context_chars",
}
_CITATION_KEYS = {"doc_key", "chunk_id", "chunk_index", "similarity", "substring_hit"}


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
    )


async def _fake_main_stream(messages, system_prompt, max_tokens=4096):
    """프롬프트의 검색 컨텍스트를 그대로 되풀이하고 컨텍스트에 없는 숫자 하나를 붙입니다."""
    context = system_prompt.split("[검색된 컨텍스트]", 1)[1].split("규칙:", 1)[0]
    for piece in (context[:600], " 합계 987654입니다."):
        yield piece, None
    yield None, LLMUsage(model="fake-main", prompt_tokens=11, completion_tokens=7)


async def _fake_grounding(prompt, *, system_prompt=None):
    return {"is_groundable": True, "confidence": 0.9}, LLMUsage(model="fake-grounding", prompt_tokens=5, completion_tokens=2)


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    from app.core import chat_pipeline
    from app.core.rag import grounding

    monkeypatch.setattr("app.pipelines.document_ingestion.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("app.pipelines.git_ingestion.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("app.core.chat_pipeline.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("app.core.rag.retriever.embed_texts", _fake_embed_texts)
    monkeypatch.setattr(chat_pipeline.llm, "call_main_stream", _fake_main_stream)
    monkeypatch.setattr(grounding.llm, "call_grounding", _fake_grounding)
    monkeypatch.setenv("VECTOR_STORE_PATH", str(tmp_path / "vs-placeholder"))
    monkeypatch.setenv("METRICS_DIR", str(tmp_path / "app-metrics"))
    monkeypatch.setenv("RUN_LIVE_LLM", "1")
    monkeypatch.setenv("GMS_API_KEY", "dummy-key")
    monkeypatch.setenv("SEMANTIC_CACHE_ENABLED", "false")
    monkeypatch.setenv("RERANK_ENABLED", "false")
    monkeypatch.setenv("QUERY_TRANSFORM_MODE", "off")
    get_settings.cache_clear()
    get_vector_store.cache_clear()
    yield
    get_settings.cache_clear()
    get_vector_store.cache_clear()


@pytest.fixture(scope="module")
def _cases_by_id():
    return {c.id: c for c in load_cases(ae.ORG_CASES)}


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_live(tmp_path, *extra):
    out = tmp_path / "answers.jsonl"
    code = ae.main(["--live", "--out", str(out), *extra])
    return code, out


def test_select_cases_defaults_and_limit(_cases_by_id):
    cases = list(_cases_by_id.values())
    seeds = ae.select_cases(cases)
    assert seeds and all(c.origin == "seed" and c.split == "tune" for c in seeds)
    assert [c.id for c in seeds] == sorted(c.id for c in seeds)
    assert len(ae.select_cases(cases, limit=5)) == 5
    assert ae.select_cases(cases, limit=5) == seeds[:5]
    holdout = ae.select_cases(cases, split="holdout")
    assert holdout and all(c.split == "holdout" for c in holdout)
    every = ae.select_cases(cases, origin="all", split="all")
    assert len(every) == len(cases)
    only = ae.select_cases(cases, categories=["out_of_corpus"])
    assert only and {c.category for c in only} == {"out_of_corpus"}


def test_live_end_to_end_records_meta_and_isolation(tmp_path, capsys, _cases_by_id):
    app_metrics = tmp_path / "app-metrics"
    code, out = _run_live(tmp_path, "--origin", "all", "--categories", "single_doc,out_of_corpus", "--limit", "8")
    assert code == 0
    records = _read(out)
    assert len(records) == 8
    assert any(r["is_groundable"] for r in records)
    manifest_keys = {e.doc_key for e in load_manifest(ae.ORG_MANIFEST)}
    gold = ae.load_answers(ae.ORG_ANSWERS)

    for r in records:
        assert _REQUIRED_KEYS <= r.keys(), r["id"]
        assert "error" not in r
        assert tuple(r["scores"]) == ae.SCORE_KEYS
        assert r["split"] == "tune"
        assert isinstance(r["latency_ms"], float)
        assert r["token_usage"]["main"]["model"]
        for c in r["citations"]:
            assert set(c) == _CITATION_KEYS
            assert c["doc_key"] in manifest_keys  # 문서/커밋 id가 doc_key로 매핑됨
        # 청크 원문은 저장하지 않는다
        assert "content" not in json.dumps(r["citations"])
        if r["is_groundable"]:
            assert r["answer"].endswith("987654입니다.")
            assert r["cited_context_chars"] > 0
            assert "987654" in r["unsupported_numbers"]
            assert r["scores"]["has_unsupported_number"] is True
            assert r["token_usage"]["main"]["prompt_tokens"] == 11
        else:
            assert r["scores"]["hard_abstain"] is True and r["answer"] == ""
        # 파이프라인이 돌려준 근거 청크가 정답 문구를 담으면 context_hit
        if r["expected_substrings"]:
            assert r["scores"]["context_hit"] == any(c["substring_hit"] for c in r["citations"])

    # 파라프레이즈는 씨앗의 기준 답변을 쓴다
    paraphrases = [r for r in records if r["origin"] == "paraphrase"]
    assert paraphrases
    for r in paraphrases:
        assert r["seed_id"] and r["answer_facts"] == gold[r["seed_id"]].answer_facts
    for r in records:
        if r["category"] == "out_of_corpus":
            assert r["answer_facts"] is None and r["scores"]["fact_recall"] is None
            assert r["scores"]["citation_doc_hit"] is None
        elif r["origin"] == "seed":
            assert r["answer_facts"] == gold[r["id"]].answer_facts

    # 정답 문서를 인용한 케이스가 있으면 citation_doc_hit이 doc_key로 계산된다
    for r in records:
        if r["expected_doc_keys"]:
            assert r["scores"]["citation_doc_hit"] == any(c["doc_key"] in r["expected_doc_keys"] for c in r["citations"])

    meta = json.loads(ae._meta_path(out).read_text(encoding="utf-8"))
    for key in (
        "dataset_sha256",
        "answers_sha256",
        "git_sha",
        "embedding_provider",
        "embedding_model",
        "chunker_version",
        "chunk_context_mode",
        "rerank_enabled",
        "rerank_provider",
        "rerank_candidates",
        "query_transform_mode",
        "main_model",
        "grounding_model",
        "role",
        "selection",
        "counts",
        "seeding",
    ):
        assert key in meta, key
    assert meta["role"] == ae.DEFAULT_ROLE
    assert meta["main_model"] == get_settings().main_model
    assert meta["selection"] == {
        "origin": "all",
        "split": "tune",
        "categories": ["single_doc", "out_of_corpus"],
        "limit": 8,
    }
    assert meta["counts"]["records"] == 8 and meta["counts"]["errors"] == 0
    assert meta["semantic_cache_enabled"] is False
    assert meta["answers_sha256"] == ae._file_sha256(ae.ORG_ANSWERS)

    printed = capsys.readouterr().out
    assert "수집 완료: 8건" in printed and "정답이 있는 케이스" in printed

    # 평가 트래픽이 애플리케이션 메트릭 디렉터리에 쓰이지 않는다
    assert not app_metrics.exists() or not list(app_metrics.rglob("*"))
    # 환경 변수와 설정 캐시가 원래대로 돌아온다
    assert get_settings().metrics_dir == str(app_metrics)


def test_from_cache_reproduces_the_live_report(tmp_path, capsys):
    code, out = _run_live(tmp_path, "--origin", "all", "--limit", "6")
    assert code == 0
    live_report = capsys.readouterr().out.split("\n\n", 1)[1].strip()
    assert ae.main(["--from-cache", str(out)]) == 0
    assert capsys.readouterr().out.strip() == live_report


def test_from_cache_rescores_from_stored_fields(tmp_path, capsys):
    path = tmp_path / "cache.jsonl"
    record = {
        "id": "x",
        "category": "single_doc",
        "split": "tune",
        "origin": "seed",
        "expected_doc_keys": ["d"],
        "expected_substrings": ["s"],
        "answer": "월 99.99%입니다",
        "answer_facts": ["월 99.99%"],
        "is_groundable": True,
        "citations": [{"doc_key": "d", "chunk_id": 1, "chunk_index": 0, "similarity": 0.5, "substring_hit": True}],
        "unsupported_numbers": [],
        "latency_ms": 10.0,
        "ttft_ms": 5.0,
        "token_usage": None,
        "scores": {k: None for k in ae.SCORE_KEYS},  # 오래된 점수는 무시하고 다시 계산한다
    }
    holdout = {**record, "id": "y", "split": "holdout"}
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in (record, holdout)) + "\n", encoding="utf-8")
    assert ae.main(["--from-cache", str(path)]) == 0
    default = capsys.readouterr().out
    assert "| overall | 1 | 100.0% | 100.0%" in default and "split:holdout" not in default
    assert ae.main(["--from-cache", str(path), "--include-holdout"]) == 0
    assert "split:holdout" in capsys.readouterr().out


def test_live_gate_closed(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("RUN_LIVE_LLM", raising=False)

    async def exploding(*a, **k):
        raise AssertionError("게이트가 닫혀 있으면 호출하면 안 됩니다.")

    monkeypatch.setattr(ae, "seed_docset_async", exploding)
    code, out = _run_live(tmp_path)
    assert code == 1 and not out.exists()
    assert "RUN_LIVE_LLM=1" in capsys.readouterr().err


def test_live_gate_requires_api_key(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GMS_API_KEY", "")
    get_settings.cache_clear()
    code, out = _run_live(tmp_path)
    assert code == 1 and not out.exists()
    assert "GMS_API_KEY" in capsys.readouterr().err


def test_refuses_when_semantic_cache_enabled(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SEMANTIC_CACHE_ENABLED", "true")
    get_settings.cache_clear()

    async def exploding(*a, **k):
        raise AssertionError("캐시가 켜져 있으면 시딩하면 안 됩니다.")

    monkeypatch.setattr(ae, "seed_docset_async", exploding)
    code, out = _run_live(tmp_path)
    assert code == 1 and not out.exists()
    assert "SEMANTIC_CACHE_ENABLED" in capsys.readouterr().err


def test_forbid_session_local_blocks_and_restores():
    import app.db.session as session_module

    original = session_module.SessionLocal
    with ae._forbid_session_local():
        with pytest.raises(RuntimeError):
            session_module.SessionLocal()
    assert session_module.SessionLocal is original


def test_pipeline_error_is_recorded_not_fatal(monkeypatch, tmp_path):
    from app.core import chat_pipeline

    calls = {"n": 0}

    async def flaky(messages, system_prompt, max_tokens=4096):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        async for item in _fake_main_stream(messages, system_prompt, max_tokens):
            yield item

    monkeypatch.setattr(chat_pipeline.llm, "call_main_stream", flaky)
    code, out = _run_live(tmp_path, "--categories", "single_doc", "--limit", "3")
    assert code == 0
    records = _read(out)
    errors = [r for r in records if r.get("error")]
    assert len(errors) == 1 and len(records) == 3
    for r in errors:
        assert r["error"].startswith("RuntimeError") and tuple(r["scores"]) == ae.SCORE_KEYS
    meta = json.loads(ae._meta_path(out).read_text(encoding="utf-8"))
    assert meta["counts"]["errors"] == len(errors)


# ---------------------------------------------------------------------------
# 오프라인 생성: --export-prompts / --answers-file / --query-transform-file
# ---------------------------------------------------------------------------


def _export(tmp_path, name="prompts.jsonl", *extra):
    path = tmp_path / name
    out = tmp_path / f"{name}.out.jsonl"
    code = ae.main(["--live", "--export-prompts", str(path), "--out", str(out), *extra])
    return code, path, out


_SEL = ("--origin", "all", "--categories", "single_doc,out_of_corpus", "--limit", "8")


def test_export_prompts_writes_keyed_lines_and_is_deterministic(tmp_path, capsys):
    from scripts.eval import rag_offline_llm as off

    code, path, out = _export(tmp_path, "a.jsonl", *_SEL)
    assert code == 0 and not out.exists()  # 자리표시 레코드는 저장하지 않는다
    lines = _read(path)
    assert lines
    for line in lines:
        assert set(line) == {"id", "key", "system_prompt", "messages", "max_tokens"}
        assert line["key"] == off.prompt_key(line["system_prompt"], line["messages"])
    assert len({line["key"] for line in lines}) == len({line["id"] for line in lines})
    err = capsys.readouterr().err
    assert f"프롬프트 내보내기: {len(lines)}건" in err

    meta = json.loads(ae._meta_path(path).read_text(encoding="utf-8"))
    assert meta["answer_source"] == "export" and meta["grounding_judge"] == "disabled(fail-open)"

    # 같은 입력으로 다시 내보내면 키가 같다.
    code, path2, _ = _export(tmp_path, "b.jsonl", *_SEL)
    assert code == 0
    assert [(r["id"], r["key"]) for r in _read(path2)] == [(r["id"], r["key"]) for r in lines]


def test_replay_answers_scores_records_and_missing_key_is_error(tmp_path, capsys):
    _, path, _ = _export(tmp_path, "p.jsonl", *_SEL)
    lines = _read(path)
    assert len(lines) >= 2
    answers = tmp_path / "answers.jsonl"
    given = lines[1:]  # 첫 줄의 답변은 일부러 뺀다
    answers.write_text(
        "\n".join(json.dumps({"key": r["key"], "answer": f"오프라인 답변 {r['id']}", "model": "offline-m"}) for r in given)
        + "\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    out = tmp_path / "replay.jsonl"
    code = ae.main(["--live", "--answers-file", str(answers), "--out", str(out), *_SEL])
    assert code == 0
    records = {r["id"]: r for r in _read(out)}
    assert len(records) == 8
    for r in records.values():
        assert r["answer_source"] == "file"
    ok = records[given[0]["id"]]
    assert ok["answer"] == f"오프라인 답변 {given[0]['id']}" and ok["answer_model"] == "offline-m"
    assert "error" not in ok and tuple(ok["scores"]) == ae.SCORE_KEYS
    missing = records[lines[0]["id"]]
    assert missing["error"].startswith("LookupError: no offline answer") and missing["answer_model"] is None
    assert "키 없음 1건" in capsys.readouterr().err

    meta = json.loads(ae._meta_path(out).read_text(encoding="utf-8"))
    assert meta["answer_source"] == "file"
    assert meta["answers_file_sha256"] == hashlib.sha256(answers.read_bytes()).hexdigest()
    assert meta["answer_models"] == ["offline-m"]
    assert meta["grounding_judge"] == "disabled(fail-open)"
    assert meta["counts"]["errors"] == 1


def test_offline_modes_never_call_llm(monkeypatch, tmp_path):
    from app.core import chat_pipeline
    from app.core.rag import grounding

    async def exploding_stream(messages, system_prompt, max_tokens=4096):
        raise AssertionError("메인 LLM을 호출하면 안 됩니다.")
        yield  # pragma: no cover

    async def exploding_judge(prompt, *, system_prompt=None):
        raise AssertionError("그라운딩 판정 LLM을 호출하면 안 됩니다.")

    monkeypatch.setattr(chat_pipeline.llm, "call_main_stream", exploding_stream)
    monkeypatch.setattr(grounding.llm, "call_grounding", exploding_judge)
    code, path, _ = _export(tmp_path, "p.jsonl", *_SEL)
    assert code == 0 and _read(path)
    # 종료 후 원래 속성으로 복원된다.
    assert chat_pipeline.llm.call_main_stream is exploding_stream


def test_offline_gate_without_key(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GMS_API_KEY", "")
    get_settings.cache_clear()
    # 일반 --live는 계속 키를 요구한다.
    code, _ = _run_live(tmp_path)
    assert code == 1 and "GMS_API_KEY" in capsys.readouterr().err
    # 임베딩이 gemini면 오프라인 모드도 키가 필요하다.
    code, path, _ = _export(tmp_path)
    assert code == 1 and not path.exists()
    # 임베딩이 local이면 키 없이 허용된다.
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    get_settings.cache_clear()
    code, path, _ = _export(tmp_path, "ok.jsonl", *_SEL)
    assert code == 0 and path.exists()


def test_offline_refuses_api_calling_settings_without_key(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GMS_API_KEY", "")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("QUERY_TRANSFORM_MODE", "hyde")
    get_settings.cache_clear()
    code, path, _ = _export(tmp_path)
    assert code == 1 and not path.exists()
    assert "--query-transform-file" in capsys.readouterr().err

    monkeypatch.setenv("QUERY_TRANSFORM_MODE", "off")
    monkeypatch.setenv("RERANK_ENABLED", "true")
    monkeypatch.setenv("RERANK_PROVIDER", "llm")
    get_settings.cache_clear()
    code, path, _ = _export(tmp_path)
    assert code == 1 and "RERANK_PROVIDER" in capsys.readouterr().err


def test_offline_flag_validation(tmp_path, capsys):
    p = tmp_path / "x.jsonl"
    with pytest.raises(SystemExit):
        ae.main(["--live", "--export-prompts", str(p), "--answers-file", str(p)])
    assert "동시에" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        ae.main(["--from-cache", str(p), "--answers-file", str(p)])
    tf = tmp_path / "tf.jsonl"
    tf.write_text("", encoding="utf-8")
    # QUERY_TRANSFORM_MODE=off(기본 fixture)에서는 파일을 줘도 거부한다.
    assert ae.main(["--live", "--query-transform-file", str(tf), "--limit", "1", "--out", str(tmp_path / "o.jsonl")]) == 1
    assert "QUERY_TRANSFORM_MODE" in capsys.readouterr().err


def test_query_transform_file_with_export(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("QUERY_TRANSFORM_MODE", "multi_query")
    monkeypatch.setenv("QUERY_TRANSFORM_VARIANTS", "2")
    get_settings.cache_clear()
    case = ae.select_cases(load_cases(ae.ORG_CASES), limit=2)
    tf = tmp_path / "tf.jsonl"
    tf.write_text(
        json.dumps({"mode": "multi_query", "question": case[0].question, "raw": "변형 가\n변형 나", "model": "offline-t"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    code, path, _ = _export(tmp_path, "p.jsonl", "--limit", "2", "--query-transform-file", str(tf))
    assert code == 0
    assert "적중 1건, 없음 1건" in capsys.readouterr().err
    meta = json.loads(ae._meta_path(path).read_text(encoding="utf-8"))
    assert meta["query_transform_source"] == "file" and meta["query_transform_model"] == "offline-t"
    assert meta["query_transform_file_models"] == ["offline-t"]
