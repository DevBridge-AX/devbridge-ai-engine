"""
scripts/eval/rag_eval_metrics.py 및 rag_eval.py CLI 단위 테스트 (합성 레코드, API/DB 호출 없음).
"""

import json

import pytest

from scripts.eval.rag_eval_metrics import (
    acl_leak,
    _aggregate,
    chunk_hit_at_1,
    chunk_hit_at_k,
    chunk_mrr,
    chunk_recall_at_k,
    compute_metrics,
    forbidden_exposed,
    hit_at_1,
    margin,
    mrr,
    recall_at_k,
    render_diff_markdown,
    render_markdown,
    substring_hits_for_chunk,
)


def _rec(id, category, expected, retrieved_keys, forbidden=(), top=None, subs=None, hits=(), sims=None):
    sims = sims if sims is not None else [0.9 - 0.1 * i for i in range(len(retrieved_keys))]
    retrieved = [
        {"doc_key": k, "similarity": sims[i], "rank": i + 1, "substring_hit": (i + 1) in hits}
        for i, k in enumerate(retrieved_keys)
    ]
    return {
        "id": id,
        "category": category,
        "expected_doc_keys": expected,
        "forbidden_doc_keys": list(forbidden),
        "expected_substrings": list(subs or []),
        "retrieved": retrieved,
        "top_similarity": top if top is not None else (retrieved[0]["similarity"] if retrieved else 0.0),
    }


def test_recall_hit_mrr_single():
    r = _rec("a", "single_doc", ["d1"], ["d2", "d1", "d3"])
    assert recall_at_k(r, 1) == 0.0
    assert recall_at_k(r, 2) == 1.0
    assert hit_at_1(r) is False
    assert mrr(r) == pytest.approx(0.5)


def test_recall_partial_cross_doc():
    r = _rec("b", "cross_doc", ["d1", "d2"], ["d1", "d3", "d4"])
    assert recall_at_k(r, 3) == 0.5
    assert hit_at_1(r) is True
    assert mrr(r) == 1.0


def test_not_found_and_empty_expected():
    r = _rec("c", "single_doc", ["d1"], ["d2"])
    assert mrr(r) == 0.0 and recall_at_k(r, 5) == 0.0
    e = _rec("d", "acl_task", [], ["d2"], forbidden=["d9"])
    assert recall_at_k(e, 5) is None and mrr(e) is None and hit_at_1(e) is None


def test_duplicate_chunks_collapse_to_doc_rank():
    r = _rec("e", "single_doc", ["d2"], ["d1", "d1", "d2"])
    assert mrr(r) == pytest.approx(0.5)


def test_acl_leak():
    assert acl_leak(_rec("f", "acl_task", [], ["d1", "d9"], forbidden=["d9"])) is True
    assert acl_leak(_rec("g", "acl_task", [], ["d1"], forbidden=["d9"])) is False
    assert acl_leak(_rec("h", "single_doc", ["d1"], ["d1"])) is False
    assert acl_leak(_rec("i", "acl_restricted", [], ["d9"], forbidden=["d9"])) is True


def test_distractor_forbidden_is_exposure_not_leak():
    r = _rec("j", "distractor", ["d1"], ["d1", "d2"], forbidden=["d2"])
    assert acl_leak(r) is False
    assert forbidden_exposed(r) is True
    m = compute_metrics([r, _rec("k", "acl_task", [], ["d9"], forbidden=["d9"])], k=5)
    assert m["categories"]["distractor"]["leak_count"] == 0
    assert m["categories"]["distractor"]["forbidden_exposed_count"] == 1
    assert m["overall"]["leak_count"] == 1 and m["overall"]["forbidden_exposed_count"] == 2


def test_compute_metrics_aggregation():
    records = [
        _rec("a", "single_doc", ["d1"], ["d1"]),
        _rec("b", "single_doc", ["d1"], ["d2", "d1"]),
        _rec("c", "acl_task", [], ["d9"], forbidden=["d9"]),
        _rec("d", "acl_task", [], [], forbidden=["d9"]),
        _rec("e", "out_of_corpus", [], ["d3"], top=0.4),
        _rec("f", "out_of_corpus", [], ["d3"], top=0.2),
    ]
    m = compute_metrics(records, k=5)
    single = m["categories"]["single_doc"]
    assert single["n"] == 2 and single["n_scored"] == 2
    assert single["recall_at_k"] == 1.0
    assert single["hit_at_1"] == 0.5
    assert single["mrr"] == pytest.approx(0.75)
    acl = m["categories"]["acl_task"]
    assert acl["leak_count"] == 1 and acl["recall_at_k"] is None
    ooc = m["categories"]["out_of_corpus"]
    assert ooc["top_similarity_mean"] == pytest.approx(0.3)
    assert ooc["top_similarity_max"] == 0.4
    assert m["overall"]["leak_count"] == 1 and m["overall"]["n"] == 6


def test_render_markdown():
    records = [
        _rec("a", "single_doc", ["d1"], ["d1"]),
        _rec("e", "out_of_corpus", [], ["d3"], top=0.4),
    ]
    md = render_markdown(compute_metrics(records, k=5))
    assert "recall@5" in md
    assert "| overall |" in md
    assert "| single_doc | 1 | 1 | 100.0% | 1.000 | 100.0% | 0 |" in md
    assert "| out_of_corpus |" in md
    assert "mean=0.400" in md


def test_chunk_hit_at_k():
    # expected_substrings가 없으면 채점 제외(None)
    assert chunk_hit_at_k(_rec("a", "single_doc", ["d1"], ["d1"]), 5) is None
    # 레거시 레코드(필드 자체가 없음)도 None
    legacy = _rec("b", "single_doc", ["d1"], ["d1"])
    del legacy["expected_substrings"]
    assert chunk_hit_at_k(legacy, 5) is None
    r = _rec("c", "single_doc", ["d1"], ["d1", "d1", "d2"], subs=["x"], hits=(3,))
    assert chunk_hit_at_k(r, 2) == 0.0
    assert chunk_hit_at_k(r, 3) == 1.0
    miss = _rec("d", "single_doc", ["d1"], ["d1"], subs=["x"])
    assert chunk_hit_at_k(miss, 5) == 0.0


def test_margin():
    assert margin(_rec("a", "single_doc", ["d1"], ["d1"])) is None
    assert margin(_rec("b", "single_doc", ["d1"], [])) is None
    r = _rec("c", "single_doc", ["d1"], ["d1", "d2", "d3"], sims=[0.80, 0.74, 0.5])
    assert margin(r) == pytest.approx(0.06)


def test_chunk_hit_and_margin_aggregation():
    records = [
        _rec("a", "single_doc", ["d1"], ["d1", "d2"], subs=["x"], hits=(1,), sims=[0.8, 0.7]),
        _rec("b", "single_doc", ["d1"], ["d2", "d1"], subs=["x"], sims=[0.6, 0.55]),
        _rec("c", "single_doc", ["d1"], ["d1"]),
        _rec("d", "distractor", ["d1"], ["d1", "d2"], forbidden=["d2"], sims=[0.80, 0.76]),
        _rec("e", "distractor", ["d1"], ["d2", "d1"], forbidden=["d2"], sims=[0.80, 0.78]),
        _rec("f", "distractor", ["d1"], ["d1", "d3"], forbidden=["d2"], sims=[0.80, 0.70]),
    ]
    m = compute_metrics(records, k=5)
    single = m["categories"]["single_doc"]
    assert single["n_chunk_scored"] == 2
    assert single["chunk_hit_at_k"] == pytest.approx(0.5)
    assert single["margin_mean"] == pytest.approx((0.1 + 0.05) / 2)  # 'c'는 결과 1건이라 제외
    assert single["margin_min"] == pytest.approx(0.05)
    dis = m["categories"]["distractor"]
    assert dis["chunk_hit_at_k"] is None
    # 정답이 1위인 케이스: d(0.04), f(0.10)
    assert dis["distractor_margin_mean"] == pytest.approx(0.07)
    assert dis["distractor_margin_min"] == pytest.approx(0.04)
    # 정답 1위 + forbidden 2위: d 한 건
    assert dis["forbidden_second_count"] == 1
    assert dis["forbidden_second_margin_mean"] == pytest.approx(0.04)
    assert m["overall"]["margin_min"] == pytest.approx(0.02)


def test_render_markdown_new_columns():
    records = [
        _rec("a", "single_doc", ["d1"], ["d1", "d2"], subs=["x"], hits=(1,), sims=[0.8, 0.7]),
        _rec("d", "distractor", ["d1"], ["d1", "d2"], forbidden=["d2"], sims=[0.80, 0.76]),
    ]
    md = render_markdown(compute_metrics(records, k=5))
    assert "청크 hit@5" in md and "마진 평균/최소" in md
    assert "| single_doc | 1 | 1 | 100.0% | 1.000 | 100.0% | 0 | 0 | 100.0% (1) | 0.100/0.100 |" in md
    assert "| distractor | 1 | 1 | 100.0% | 1.000 | 100.0% | 0 | 1 | - | 0.040/0.040 |" in md
    assert "distractor margin(정답 1위): mean=0.040, min=0.040; forbidden 2위 1건 mean=0.040" in md


def test_rag_eval_cli_requires_mode_and_from_cache(tmp_path, capsys):
    from scripts.eval.rag_eval import main

    with pytest.raises(SystemExit):
        main([])

    cache = tmp_path / "rag.jsonl"
    cache.write_text(json.dumps(_rec("a", "single_doc", ["d1"], ["d1"]), ensure_ascii=False) + "\n", encoding="utf-8")
    assert main(["--from-cache", str(cache)]) == 0
    assert "| single_doc |" in capsys.readouterr().out


def test_rag_eval_live_blocked_without_gate(monkeypatch, capsys):
    from scripts.eval.rag_eval import main

    monkeypatch.delenv("RUN_LIVE_LLM", raising=False)
    assert main(["--live"]) == 1


def _reranked_rec(id, category, expected, retrieved_keys, reranked_keys):
    rec = _rec(id, category, expected, retrieved_keys)
    rec["reranked"] = [
        {"doc_key": k, "similarity": 0.9 - 0.1 * i, "rank": i + 1, "substring_hit": False}
        for i, k in enumerate(reranked_keys)
    ]
    return rec


def test_compute_metrics_source_reranked_and_fallback():
    with_rerank = _reranked_rec("a", "single_doc", ["d1"], ["x", "d1", "y"], ["d1", "x", "y"])
    without = _rec("b", "single_doc", ["d1"], ["x", "d1"])

    base = compute_metrics([with_rerank, without], k=5)
    rer = compute_metrics([with_rerank, without], k=5, source="reranked")

    assert base["overall"]["hit_at_1"] == 0.0
    # reranked가 있는 레코드는 그 순서로, 없는 레코드는 retrieved로 대체
    assert rer["overall"]["hit_at_1"] == 0.5
    assert rer["overall"]["mrr"] == pytest.approx((1.0 + 0.5) / 2)
    # source 기본값은 기존 동작과 동일
    assert compute_metrics([with_rerank], k=5) == compute_metrics([with_rerank], k=5, source="retrieved")


def test_rag_eval_from_cache_prints_baseline_rerank_and_diff(tmp_path, capsys):
    from scripts.eval.rag_eval import main

    cache = tmp_path / "rag.jsonl"
    rec = _reranked_rec("a", "single_doc", ["d1"], ["x", "d1", "y"], ["d1", "x", "y"])
    cache.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

    assert main(["--from-cache", str(cache)]) == 0
    out = capsys.readouterr().out
    assert "기준선 (retrieved)" in out and "리랭크 (reranked)" in out
    assert "차이 (리랭크 - 기준선)" in out
    assert "| single_doc | +0.0%p | +0.500 | +100.0%p |" in out


def test_rag_eval_rerank_requires_enabled_setting(monkeypatch, capsys):
    from app.config import get_settings
    from scripts.eval.rag_eval import main

    monkeypatch.delenv("RERANK_ENABLED", raising=False)
    get_settings.cache_clear()
    try:
        assert main(["--live", "--rerank"]) == 1
    finally:
        get_settings.cache_clear()
    assert "RERANK_ENABLED" in capsys.readouterr().err


def _crec(id, category, subs, hits_by_rank, keys=None, **extra):
    """새 형식 레코드. hits_by_rank: rank 순서대로 각 청크의 substring_hits 목록."""
    keys = keys or ["d1"] * len(hits_by_rank)
    rec = {
        "id": id,
        "category": category,
        "expected_doc_keys": ["d1"],
        "forbidden_doc_keys": [],
        "expected_substrings": subs,
        "retrieved": [
            {
                "doc_key": keys[i],
                "similarity": 0.9 - 0.1 * i,
                "rank": i + 1,
                "substring_hit": bool(h),
                "substring_hits": list(h),
            }
            for i, h in enumerate(hits_by_rank)
        ],
        "top_similarity": 0.9,
        "substring_format": 2,
    }
    rec.update(extra)
    return rec


def test_substring_hits_for_chunk_whitespace_normalized():
    assert substring_hits_for_chunk("가 나  다\n라", ["나 다 라", "없음", "가"]) == [0, 2]
    assert substring_hits_for_chunk("abc", []) == []
    assert substring_hits_for_chunk("a b", ["a\nb"]) == [0]


def test_private_normalize_ws_matches_docset():
    from scripts.eval.rag_docset import normalize_ws
    from scripts.eval.rag_eval_metrics import _normalize_ws

    for text in ["", "  a \n b\t", "x\r\n\r\ny", "한글  공백\n"]:
        assert _normalize_ws(text) == normalize_ws(text)


def test_chunk_recall_partial_and_union():
    r = _crec("a", "single_doc", ["x", "y"], [[0], [], [1]])
    assert chunk_recall_at_k(r, 1) == 0.5
    assert chunk_recall_at_k(r, 2) == 0.5
    assert chunk_recall_at_k(r, 3) == 1.0
    dup = _crec("b", "single_doc", ["x", "y"], [[0], [0]])
    assert chunk_recall_at_k(dup, 5) == 0.5


def test_chunk_mrr_and_hit_at_1_use_chunk_rank():
    # 같은 문서 청크 3개: 문서 순위로는 1위지만 청크 순위로는 3위
    r = _crec("a", "single_doc", ["x"], [[], [], [0]])
    assert chunk_mrr(r) == pytest.approx(1 / 3)
    assert chunk_hit_at_1(r) is False
    first = _crec("b", "single_doc", ["x"], [[0], []])
    assert chunk_mrr(first) == 1.0 and chunk_hit_at_1(first) is True
    miss = _crec("c", "single_doc", ["x"], [[], []])
    assert chunk_mrr(miss) == 0.0 and chunk_hit_at_1(miss) is False
    assert chunk_recall_at_k(miss, 5) == 0.0


def test_chunk_metrics_none_for_old_format_or_no_substrings():
    old = _rec("a", "single_doc", ["d1"], ["d1"], subs=["x"], hits=(1,))
    assert chunk_recall_at_k(old, 5) is None and chunk_mrr(old) is None and chunk_hit_at_1(old) is None
    plain = _crec("b", "single_doc", [], [[]])
    assert chunk_recall_at_k(plain, 5) is None and chunk_mrr(plain) is None and chunk_hit_at_1(plain) is None


def test_chunk_metrics_empty_retrieved_new_format_marker():
    r = _crec("a", "single_doc", ["x"], [])
    assert chunk_recall_at_k(r, 5) == 0.0 and chunk_mrr(r) == 0.0 and chunk_hit_at_1(r) is False
    # 마커가 없고 항목도 없으면 옛 형식으로 본다
    del r["substring_format"]
    assert chunk_recall_at_k(r, 5) is None


def test_aggregate_chunk_keys():
    old = _rec("o", "single_doc", ["d1"], ["d1"], subs=["x"], hits=(1,))
    agg = _aggregate([old], 5)
    assert agg["n_chunk_recall_scored"] == 0
    assert agg["chunk_recall_at_k"] is None and agg["chunk_mrr"] is None and agg["chunk_hit_at_1"] is None
    new = [
        _crec("a", "single_doc", ["x", "y"], [[0], []]),
        _crec("b", "single_doc", ["x"], [[], [0]]),
    ]
    agg = _aggregate(new, 5)
    assert agg["n_chunk_recall_scored"] == 2
    assert agg["chunk_recall_at_k"] == pytest.approx(0.75)
    assert agg["chunk_mrr"] == pytest.approx(0.75)
    assert agg["chunk_hit_at_1"] == pytest.approx(0.5)
    # 기존 키 유지
    assert agg["n_chunk_scored"] == 2 and agg["chunk_hit_at_k"] == 1.0


def test_compute_metrics_splits_origins_only_when_present():
    plain = compute_metrics([_crec("a", "single_doc", ["x"], [[0]])], k=5)
    assert "splits" not in plain and "origins" not in plain
    records = [
        _crec("a", "single_doc", ["x"], [[0]], split="tune", origin="seed"),
        _crec("b", "single_doc", ["x"], [[]], split="holdout", origin="paraphrase"),
        _crec("c", "single_doc", ["x"], [[0]], split="tune", origin="paraphrase"),
        _crec("d", "single_doc", ["x"], [[0]]),
    ]
    m = compute_metrics(records, k=5)
    assert set(m["splits"]) == {"tune", "holdout"} and set(m["origins"]) == {"seed", "paraphrase"}
    assert m["splits"]["tune"]["n"] == 2 and m["splits"]["holdout"]["chunk_hit_at_1"] == 0.0
    assert m["origins"]["seed"]["n"] == 1 and m["overall"]["n"] == 4
    only_split = compute_metrics([_crec("a", "single_doc", ["x"], [[0]], split="tune")], k=5)
    assert "splits" in only_split and "origins" not in only_split


def test_compute_metrics_chunk_source_reranked():
    rec = _crec("a", "single_doc", ["x"], [[], [0]])
    rec["reranked"] = [
        {"doc_key": "d1", "similarity": 0.9, "rank": 1, "substring_hit": True, "substring_hits": [0]},
        {"doc_key": "d1", "similarity": 0.8, "rank": 2, "substring_hit": False, "substring_hits": []},
    ]
    assert compute_metrics([rec], k=5)["overall"]["chunk_mrr"] == 0.5
    rer = compute_metrics([rec], k=5, source="reranked")["overall"]
    assert rer["chunk_mrr"] == 1.0 and rer["chunk_hit_at_1"] == 1.0


def test_render_markdown_old_format_has_no_chunk_table():
    records = [
        _rec("a", "single_doc", ["d1"], ["d1", "d2"], subs=["x"], hits=(1,), sims=[0.8, 0.7]),
        _rec("e", "out_of_corpus", [], ["d3"], top=0.4),
    ]
    md = render_markdown(compute_metrics(records, k=5))
    assert "청크 recall@" not in md and "청크 MRR" not in md and "구분" not in md
    assert md.splitlines()[0].startswith("| 카테고리 | n | 채점 n | recall@5")
    assert md.splitlines()[-1].startswith("out_of_corpus top similarity")


def test_compute_metrics_doc_groups():
    records = [
        _crec("a", "single_doc", ["x"], [[0]], doc_group="long"),
        _crec("b", "single_doc", ["x"], [[]], doc_group="long"),
        _crec("c", "single_doc", ["x"], [[], [0]], doc_group="git"),
        _crec("d", "single_doc", ["x"], [[0]], doc_group=None),
        _crec("e", "single_doc", ["x"], [[0]]),
    ]
    m = compute_metrics(records, k=5)
    assert set(m["doc_groups"]) == {"long", "git"}
    assert m["doc_groups"]["long"]["n"] == 2
    assert m["doc_groups"]["long"]["n_chunk_recall_scored"] == 2
    assert m["doc_groups"]["long"]["chunk_recall_at_k"] == pytest.approx(0.5)
    assert m["doc_groups"]["long"]["chunk_hit_at_1"] == pytest.approx(0.5)
    assert m["doc_groups"]["git"]["n"] == 1
    assert m["doc_groups"]["git"]["chunk_mrr"] == pytest.approx(0.5)
    assert m["overall"]["n"] == 5


def test_compute_metrics_no_doc_groups_key():
    assert "doc_groups" not in compute_metrics([_crec("a", "single_doc", ["x"], [[0]])], k=5)
    all_none = [_crec("a", "single_doc", ["x"], [[0]], doc_group=None)]
    assert "doc_groups" not in compute_metrics(all_none, k=5)


def test_render_markdown_doc_group_table_order_and_absence():
    with_group = [
        _crec("a", "single_doc", ["x"], [[0]], doc_group="git"),
        _crec("b", "single_doc", ["x"], [[0]], doc_group="xlong"),
        _crec("c", "single_doc", ["x"], [[]], doc_group="long"),
        _crec("d", "single_doc", ["x"], [[0]], doc_group="mid"),
        _crec("e", "single_doc", ["x"], [[0]], doc_group="txt"),
        _crec("f", "single_doc", ["x"], [[0]], doc_group="zzz"),
    ]
    md = render_markdown(compute_metrics(with_group, k=5))
    assert "| 문서 그룹 | n | 채점 n | 청크 recall@5 | 청크 MRR | 청크 hit@1 |" in md
    table = md.split("| 문서 그룹")[1].splitlines()[2:]
    assert [line.split("|")[1].strip() for line in table] == ["long", "mid", "xlong", "txt", "git", "zzz"]
    assert "| long | 1 | 1 | 0.0% | 0.000 | 0.0% |" in md
    assert md.index("| 구분 |") < md.index("\n\n| 문서 그룹")
    assert "doc_group:" not in md

    without = [{k: v for k, v in r.items() if k != "doc_group"} for r in with_group]
    plain = render_markdown(compute_metrics(without, k=5))
    assert "문서 그룹" not in plain
    # 그룹 표를 제외한 나머지 출력은 doc_group 유무와 같다
    assert md.split("\n\n| 문서 그룹")[0] == plain


def test_render_markdown_new_format_adds_chunk_table():
    records = [
        _crec("a", "single_doc", ["x", "y"], [[0], []], split="tune", origin="seed"),
        _crec("b", "table_lookup", ["x"], [[], [0]], split="holdout", origin="seed"),
        _rec("c", "acl_task", [], ["d9"], forbidden=["d9"]),
    ]
    md = render_markdown(compute_metrics(records, k=5))
    assert "| 구분 | 채점 n | 청크 recall@5 | 청크 MRR | 청크 hit@1 |" in md
    assert "| overall | 2 | 75.0% | 0.750 | 50.0% |" in md
    assert "| single_doc | 1 | 50.0% | 1.000 | 100.0% |" in md
    assert "| table_lookup | 1 | 100.0% | 0.500 | 0.0% |" in md
    assert "| split:tune |" in md and "| split:holdout |" in md and "| origin:seed |" in md
    assert "| acl_task | 1 | 0 |" not in md.split("| 구분")[1]
    # 기존 표는 그대로 앞에 있고 빈 줄로 구분된다
    assert md.index("| 카테고리 |") < md.index("\n\n| 구분")


def test_render_diff_markdown_chunk_table():
    base = compute_metrics([_crec("a", "single_doc", ["x"], [[], [0]])], k=5)
    rer = compute_metrics([_crec("a", "single_doc", ["x"], [[0], []])], k=5)
    md = render_diff_markdown(base, rer)
    assert "| 구분 | 청크 recall@5 차이 | 청크 MRR 차이 | 청크 hit@1 차이 |" in md
    assert "| overall | +0.0%p | +0.500 | +100.0%p |" in md
    old = compute_metrics([_rec("a", "single_doc", ["d1"], ["d1"])], k=5)
    assert "청크" not in render_diff_markdown(old, old)


def test_from_cache_mixes_old_and_new_format(tmp_path, capsys):
    from scripts.eval.rag_eval import main

    cache = tmp_path / "rag.jsonl"
    recs = [
        _rec("a", "single_doc", ["d1"], ["d1"], subs=["x"], hits=(1,)),
        _crec("b", "single_doc", ["x"], [[0]]),
    ]
    cache.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    assert main(["--from-cache", str(cache)]) == 0
    out = capsys.readouterr().out
    assert "| overall | 1 | 100.0% | 1.000 | 100.0% |" in out
