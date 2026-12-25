"""scripts/eval/rag_stats.py 단위 테스트 (합성 레코드, 파일은 tmp_path만 사용)."""

import json

import pytest

from scripts.eval import rag_stats as st


def _rec(cid, hit_ranks, seed=None, category="c", split=None, n_items=5, **extra):
    """청크 정답이 hit_ranks 순위에 있는 새 형식 레코드(정답 문구 1개)."""
    items = [
        {
            "doc_key": f"d{r}",
            "similarity": 1.0 / r,
            "rank": r,
            "substring_hit": r in hit_ranks,
            "substring_hits": [0] if r in hit_ranks else [],
        }
        for r in range(1, n_items + 1)
    ]
    rec = {
        "id": cid,
        "category": category,
        "expected_doc_keys": ["d1"],
        "forbidden_doc_keys": [],
        "expected_substrings": ["x"],
        "substring_format": 2,
        "retrieved": items,
    }
    if seed:
        rec["seed_id"] = seed
    if split:
        rec["split"] = split
    rec.update(extra)
    return rec


def _write(path, records):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")


def test_case_scores_metrics_and_skip_none():
    records = [_rec("a", {1}), _rec("b", {3}), _rec("c", set()), {"id": "z", "expected_doc_keys": [], "retrieved": []}]
    assert st.case_scores(records, "chunk_hit1") == {"a": 1.0, "b": 0.0, "c": 0.0}
    mrr = st.case_scores(records, "chunk_mrr")
    assert mrr["a"] == 1.0 and mrr["b"] == pytest.approx(1 / 3) and mrr["c"] == 0.0
    assert st.case_scores(records, "chunk_recall", k=2) == {"a": 1.0, "b": 0.0, "c": 0.0}
    assert st.case_scores(records, "chunk_recall", k=3)["b"] == 1.0
    assert "z" not in st.case_scores(records, "doc_recall")
    assert st.case_scores(records, "doc_hit1")["a"] == 1.0
    with pytest.raises(ValueError):
        st.case_scores(records, "nope")


def test_case_scores_reranked_with_fallback():
    base = _rec("a", {4})
    reranked = _rec("a", {1}, n_items=2)["retrieved"]
    with_key = {**base, "reranked": reranked}
    without_key = _rec("b", {4})
    scores = st.case_scores([with_key, without_key], "chunk_hit1", source="reranked")
    assert scores == {"a": 1.0, "b": 0.0}


def test_cluster_of():
    assert st.cluster_of({"id": "p1", "seed_id": "s1"}) == "s1"
    assert st.cluster_of({"id": "p1"}) == "p1"
    assert st.cluster_of({"id": "p1", "seed_id": None}) == "p1"


def test_mean_ci_deterministic_and_contains_mean():
    scores = {f"c{i}": float(i % 2) for i in range(40)}
    clusters = {k: k for k in scores}
    r1 = st.mean_ci(scores, clusters, iters=500, seed=3)
    r2 = st.mean_ci(scores, clusters, iters=500, seed=3)
    assert r1 == r2
    assert r1["n_cases"] == 40 and r1["n_clusters"] == 40
    assert r1["mean"] == 0.5
    assert r1["ci_low"] <= 0.5 <= r1["ci_high"]
    assert 0.0 < r1["ci_low"] and r1["ci_high"] < 1.0


def test_mean_ci_constant_and_cluster_count():
    scores = {"a1": 1.0, "a2": 1.0, "b1": 1.0}
    clusters = {"a1": "a", "a2": "a", "b1": "b"}
    r = st.mean_ci(scores, clusters, iters=100)
    assert r["n_clusters"] == 2
    assert r["ci_low"] == r["ci_high"] == 1.0
    assert st.mean_ci({}, {})["mean"] is None


def test_cluster_resampling_widens_interval():
    # 한 seed 안의 케이스가 같은 점수이면 seed 단위 재표집 구간이 케이스 단위보다 넓다.
    scores = {f"s{s}_{j}": float(s % 2) for s in range(10) for j in range(4)}
    by_seed = {c: c.split("_")[0] for c in scores}
    by_case = {c: c for c in scores}
    wide = st.mean_ci(scores, by_seed, iters=2000, seed=1)
    narrow = st.mean_ci(scores, by_case, iters=2000, seed=1)
    assert wide["ci_high"] - wide["ci_low"] > narrow["ci_high"] - narrow["ci_low"]


def test_paired_diff_sign_and_counts():
    a = {"c1": 0.0, "c2": 0.0, "c3": 1.0, "c4": 0.5, "only_a": 1.0}
    b = {"c1": 1.0, "c2": 1.0, "c3": 0.0, "c4": 0.5, "only_b": 1.0}
    r = st.paired_diff(a, b, {}, iters=300, seed=0)
    assert r["n_cases"] == 4
    assert (r["improved"], r["regressed"], r["tied"]) == (2, 1, 1)
    assert r["mean_a"] == pytest.approx(0.375) and r["mean_b"] == pytest.approx(0.625)
    assert r["diff"] == pytest.approx(0.25)
    assert r["ci_low"] <= r["diff"] <= r["ci_high"]
    assert r == st.paired_diff(a, b, {}, iters=300, seed=0)


def test_paired_diff_all_improved_positive_ci():
    a = {f"c{i}": 0.0 for i in range(10)}
    b = {f"c{i}": 1.0 for i in range(10)}
    r = st.paired_diff(a, b, {}, iters=200)
    assert r["diff"] == 1.0 and r["ci_low"] > 0
    assert r["sign_p"] == pytest.approx(2 / 1024)


def test_paired_diff_no_overlap():
    r = st.paired_diff({"a": 1.0}, {"b": 1.0}, {})
    assert r["n_cases"] == 0 and r["diff"] is None and r["sign_p"] == 1.0


def test_sign_test_p_values():
    assert st.sign_test_p(5, 0) == pytest.approx(0.0625)
    assert st.sign_test_p(0, 5) == pytest.approx(0.0625)
    assert st.sign_test_p(3, 3) == 1.0
    assert st.sign_test_p(0, 0) == 1.0
    assert st.sign_test_p(4, 1) == pytest.approx(0.375)  # 2 * (1 + 5) / 32


def _rank_record(cid, seed=None, split=None):
    """벡터는 청크 (d1,0)에, BM25는 청크 (d2,0)에 정답이 있는 순위 목록 레코드."""
    vector = [
        {"doc_key": "d1", "chunk_index": 0, "allowed": True, "substring_hits": [0], "score": 0.9},
        {"doc_key": "d2", "chunk_index": 0, "allowed": True, "substring_hits": [], "score": 0.8},
    ]
    bm25 = [
        {"doc_key": "d2", "chunk_index": 0, "allowed": True, "substring_hits": [], "rank": 0},
        {"doc_key": "d1", "chunk_index": 0, "allowed": True, "substring_hits": [0], "rank": 1},
    ]
    rec = _rec(cid, {1}, seed=seed, split=split, expected_doc_keys=["d1"])
    rec.update(vector_ranked=vector, bm25_ranked=bm25, retrieve_k=5, acl_restricted=False)
    return rec


def test_variant_recompute_vector_vs_bm25(tmp_path):
    records = [_rank_record(f"c{i}", seed=f"s{i}") for i in range(6)]
    path = tmp_path / "dump.jsonl"
    _write(path, records)
    args = st._build_parser().parse_args([str(path), "--a-variant", "bm25", "--b-variant", "vector"])
    out = st._run(args)
    # 벡터 1위가 정답, BM25 1위는 오답이므로 hit@1은 0 -> 1
    assert "0.0%" in out and "100.0%" in out and "+100.0%p" in out
    assert "6/0/0" in out
    vec, _ = st._resolve_variant(records, "vector", 15, 5, path)
    assert st.case_scores(vec, "chunk_hit1") == {f"c{i}": 1.0 for i in range(6)}
    bm, _ = st._resolve_variant(records, "bm25", 15, 5, path)
    assert st.case_scores(bm, "chunk_hit1") == {f"c{i}": 0.0 for i in range(6)}


def test_holdout_excluded_by_default(tmp_path):
    records = [_rec("t1", {1}, split="tune"), _rec("n1", {1}), _rec("h1", {1}, split="holdout")]
    path = tmp_path / "a.jsonl"
    _write(path, records)
    parser = st._build_parser()
    out = st._run(parser.parse_args([str(path), "--iters", "50"]))
    assert "대상 2건" in out
    out = st._run(parser.parse_args([str(path), "--iters", "50", "--include-holdout"]))
    assert "대상 3건" in out


def test_cli_smoke_paired_and_single(tmp_path, capsys):
    a = [_rec(f"c{i}", set(), seed=f"s{i // 2}", category="x" if i < 4 else "y") for i in range(8)]
    b = [_rec(f"c{i}", {1}, seed=f"s{i // 2}", category="x" if i < 4 else "y") for i in range(7)]
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write(pa, a)
    _write(pb, b)
    code = st.main([str(pa), str(pb), "--iters", "100", "--labels", "기준,개선", "--by-category", "--metrics", "chunk_hit1,chunk_mrr"])
    out = capsys.readouterr().out
    assert code == 0
    assert "공통 케이스 7건" in out and "A 1건 / B 0건" in out
    assert "| 기준 | 개선 | 차이(B−A) |" in out and "부호검정 p" in out
    assert "+100.0%p" in out and "+1.000" in out and "7/0/0" in out
    assert "| x |" in out and "| y |" in out

    code = st.main([str(pa), "--iters", "100"])
    out = capsys.readouterr().out
    assert code == 0 and "평균" in out and "신뢰구간" in out


def test_cli_errors(tmp_path, capsys):
    path = tmp_path / "a.jsonl"
    _write(path, [_rec("c1", {1})])
    assert st.main([str(path), "--a-variant", "vector", "--b-variant", "hybrid"]) == 1
    err = capsys.readouterr().err
    assert "순위 목록" in err and "--dump-ranks" in err
    assert st.main([str(tmp_path / "none.jsonl")]) == 1
    assert "찾을 수 없습니다" in capsys.readouterr().err
    assert st.main([str(path), "--metrics", "bogus"]) == 1
    assert "알 수 없는 지표" in capsys.readouterr().err


def test_transformed_variant_uses_transformed_source(tmp_path):
    base = _rec("a", {3})
    transformed = _rec("a", {1})["retrieved"]
    records = [{**base, "transformed": transformed}]
    path = tmp_path / "a.jsonl"
    _write(path, records)

    eval_records, source = st._resolve_variant(records, "transformed", 15, 5, path)
    assert source == "transformed"
    assert st.case_scores(eval_records, "chunk_hit1", source=source) == {"a": 1.0}
    assert st.case_scores(records, "chunk_hit1") == {"a": 0.0}


def test_transformed_variant_errors_when_absent(tmp_path, capsys):
    path = tmp_path / "a.jsonl"
    _write(path, [_rec("a", {1})])
    with pytest.raises(st.StatsError, match="transformed"):
        st._resolve_variant([_rec("a", {1})], "transformed", 15, 5, path)
    assert st.main([str(path), "--a-variant", "transformed"]) == 1
    assert "transformed" in capsys.readouterr().err


# ---------------------------------------------------------------- 답변 평가 지표 (scores)


def _arec(cid, scores, seed=None, split="tune", category="single_doc"):
    rec = {"id": cid, "category": category, "split": split, "scores": scores}
    if seed:
        rec["seed_id"] = seed
    return rec


def test_case_scores_answer_metrics_bool_float_and_none():
    records = [
        _arec("a", {"all_facts": 1, "fact_recall": 0.5, "abstained": False, "has_unsupported_number": None}),
        _arec("b", {"all_facts": 0, "fact_recall": 1.0, "abstained": True, "has_unsupported_number": True}),
        {"id": "no-scores"},
    ]
    assert st.case_scores(records, "all_facts") == {"a": 1.0, "b": 0.0}
    assert st.case_scores(records, "fact_recall") == {"a": 0.5, "b": 1.0}
    assert st.case_scores(records, "abstained") == {"a": 0.0, "b": 1.0}
    # None인 케이스는 그 지표에서 제외
    assert st.case_scores(records, "has_unsupported_number") == {"b": 1.0}


def test_cli_answer_metrics_paired_excludes_none_in_either_file(tmp_path, capsys):
    a = [
        _arec("c1", {"all_facts": 0, "has_unsupported_number": False}, seed="s1"),
        _arec("c2", {"all_facts": 0, "has_unsupported_number": None}, seed="s2"),
        _arec("c3", {"all_facts": 1, "has_unsupported_number": False}, seed="s3"),
    ]
    b = [
        _arec("c1", {"all_facts": 1, "has_unsupported_number": False}, seed="s1"),
        _arec("c2", {"all_facts": 1, "has_unsupported_number": True}, seed="s2"),
        _arec("c3", {"all_facts": 1, "has_unsupported_number": False}, seed="s3"),
        _arec("c4", {"all_facts": 1, "has_unsupported_number": False}, seed="s4"),
    ]
    pa, pb = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write(pa, a)
    _write(pb, b)
    assert st.main([str(pa), str(pb), "--metrics", "all_facts,has_unsupported_number", "--iters", "200"]) == 0
    out = capsys.readouterr().out
    assert "공통 케이스 3건" in out and "한쪽에만 있는 케이스 A 0건 / B 1건" in out
    rows = {line.split("|")[2].strip(): line for line in out.splitlines() if line.startswith("| 전체")}
    # all_facts: 3건 공통, 두 건 개선
    assert "2/0/1" in rows["all_facts"]
    # has_unsupported_number: c2는 A가 None이라 쌍에서 빠져 2건만 비교, 차이 없음
    assert "0/0/2" in rows["has_unsupported_number"]


def test_cli_answer_metrics_single_file(tmp_path, capsys):
    path = tmp_path / "a.jsonl"
    _write(path, [_arec("c1", {"all_facts": 1}, seed="s1"), _arec("c2", {"all_facts": 0}, seed="s2")])
    assert st.main([str(path), "--metrics", "all_facts", "--iters", "100"]) == 0
    out = capsys.readouterr().out
    assert "all_facts" in out and "50.0%" in out


def test_cli_answer_metrics_reject_non_recorded_variant_and_mixing(tmp_path, capsys):
    path = tmp_path / "a.jsonl"
    _write(path, [_arec("c1", {"all_facts": 1})])
    assert st.main([str(path), "--metrics", "all_facts", "--a-variant", "reranked", "--b-variant", "recorded"]) == 1
    assert "recorded" in capsys.readouterr().err
    assert st.main([str(path), "--metrics", "all_facts", "--b-variant", "hybrid"]) == 1
    assert "recorded" in capsys.readouterr().err
    assert st.main([str(path), "--metrics", "all_facts,chunk_recall"]) == 1
    assert "같이 지정할 수 없습니다" in capsys.readouterr().err
    assert st.main([str(path), "--metrics", "bogus"]) == 1
    assert "알 수 없는 지표" in capsys.readouterr().err
