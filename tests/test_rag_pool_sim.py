"""
scripts/eval/rag_pool_sim.py 단위 테스트 (합성 순위 목록, 네트워크/DB 없음).

retriever._rrf_merge와의 동치, 접근 필터·재조회 규칙, 변형 목록, 구성 통계, 렌더링을 검증합니다.
"""

import random
import re
from pathlib import Path

import pytest

from app.core.rag import retriever
from app.core.rag.bm25_index import BM25SearchResult
from scripts.eval import rag_pool_sim as sim
from scripts.eval.rag_eval_metrics import compute_metrics


def _v(doc, idx, score=0.5, allowed=True, hits=()):
    return {
        "doc_key": doc,
        "chunk_index": idx,
        "allowed": allowed,
        "substring_hits": list(hits),
        "score": score,
    }


def _b(doc, idx, rank, allowed=True, hits=()):
    return {
        "doc_key": doc,
        "chunk_index": idx,
        "allowed": allowed,
        "substring_hits": list(hits),
        "rank": rank,
    }


def _pairs(items):
    return [(i["doc_key"], i["chunk_index"]) for i in items]


def _record(vector, bm25, *, restricted=False, rid="c1", retrieve_k=5, **extra):
    rec = {
        "id": rid,
        "category": "exact",
        "expected_doc_keys": ["d0"],
        "forbidden_doc_keys": [],
        "expected_substrings": [],
        "split": "tune",
        "substring_format": 2,
        "retrieve_k": retrieve_k,
        "acl_restricted": restricted,
        "vector_ranked": vector,
        "bm25_ranked": bm25,
        "retrieved": [],
    }
    rec.update(extra)
    return rec


def _random_lists(rng, universe, depth=60):
    pairs = [(f"d{i // 4}", i % 4) for i in range(universe)]
    vec_n = rng.randint(0, min(depth, universe))
    vec_pairs = rng.sample(pairs, vec_n)
    # 일부러 BM25와 겹치게 하고, 벡터 전용·BM25 전용 항목이 같은 순위에서 동점이 나게 만든다.
    bm_n = rng.randint(0, min(depth, universe))
    bm_pairs = rng.sample(pairs, bm_n)
    vector = [
        _v(d, i, score=1.0 - 0.01 * n, allowed=rng.random() > 0.25) for n, (d, i) in enumerate(vec_pairs)
    ]
    ranks = sorted(rng.sample(range(depth), bm_n))
    allowed_of = {(i["doc_key"], i["chunk_index"]): i["allowed"] for i in vector}
    bm25 = [
        _b(d, i, r, allowed=allowed_of.get((d, i), rng.random() > 0.25))
        for (d, i), r in zip(bm_pairs, ranks)
    ]
    return vector, bm25


def test_module_does_not_import_app():
    source = Path(sim.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+app\b", source, re.MULTILINE)


def test_local_constants_match_retriever():
    assert sim._OVERFETCH_FACTOR == retriever._OVERFETCH_FACTOR
    assert sim._OVERFETCH_MAX_FACTOR == retriever._OVERFETCH_MAX_FACTOR
    assert sim._ACL_MAX_REFETCH == retriever._ACL_MAX_REFETCH


def test_fuse_matches_rrf_merge_on_random_cases():
    rng = random.Random(1234)
    checked = 0
    for case in range(300):
        vector, bm25 = _random_lists(rng, universe=rng.randint(5, 80))
        pool = rng.choice([5, 10, 15, 20, 30, 45, 60])
        top_k = rng.choice([1, 3, 5, 10])
        ids = {}
        for item in vector + bm25:
            ids.setdefault((item["doc_key"], item["chunk_index"]), len(ids) + 1)
        by_id = {cid: key for key, cid in ids.items()}
        vec_in = [
            {"chunk_id": ids[(i["doc_key"], i["chunk_index"])], "score": i["score"]}
            for i in vector[:pool]
            if i["allowed"]
        ]
        bm_in = [
            BM25SearchResult(ids[(i["doc_key"], i["chunk_index"])], i["rank"])
            for i in bm25
            if i["rank"] < pool and i["allowed"]
        ]
        expected = [by_id[m["chunk_id"]] for m in retriever._rrf_merge(vec_in, bm_in, top_k)]
        actual = sim.fuse(vector, bm25, pool=pool, top_k=top_k)
        assert _pairs(actual) == expected, case
        assert [i["rank"] for i in actual] == list(range(1, len(actual) + 1))
        checked += 1
    assert checked >= 200


def test_fuse_ties_vector_first():
    # 벡터 전용 항목(순위 0)과 BM25 전용 항목(순위 0)은 점수가 같고 벡터가 먼저 들어간다.
    out = sim.fuse([_v("a", 0)], [_b("b", 0, 0)], pool=5, top_k=5)
    assert _pairs(out) == [("a", 0), ("b", 0)]
    assert [i["sources"] for i in out] == ["vector", "bm25"]
    assert out[1]["similarity"] == 0.0


def test_fuse_pool_cut_and_short_bm25():
    vector = [_v("a", n) for n in range(10)]
    bm25 = [_b("b", 0, 1), _b("b", 1, 7)]
    out = sim.fuse(vector, bm25, pool=3, top_k=10)
    assert set(_pairs(out)) == {("a", 0), ("a", 1), ("a", 2), ("b", 0)}
    out = sim.fuse(vector, bm25, pool=50, top_k=20)
    assert len(out) == 12


def test_fuse_access_filter_renumbers_vector_keeps_bm25_rank():
    # 벡터는 필터 후 다시 번호를 매긴다: A가 0위가 되어 BM25 0위 Y와 동점이고 벡터가 먼저
    out = sim.fuse([_v("bad", 0, allowed=False), _v("A", 0)], [_b("Y", 0, 0)], pool=5, top_k=5)
    assert _pairs(out) == [("A", 0), ("Y", 0)]
    # BM25는 원래 rank를 유지한다: Y는 rank 1(1/62)이라 A(벡터 1위 뒤)와 동점이고 A가 먼저
    out = sim.fuse(
        [_v("Z", 0), _v("A", 0)], [_b("bad", 0, 0, allowed=False), _b("Y", 0, 1)], pool=5, top_k=5
    )
    assert _pairs(out) == [("Z", 0), ("A", 0), ("Y", 0)]


def test_fuse_modes():
    vector = [_v("a", 0, score=0.9), _v("x", 0, allowed=False), _v("a", 1, score=0.7)]
    bm25 = [_b("b", 0, 0), _b("a", 1, 1), _b("c", 0, 5)]
    assert _pairs(sim.fuse(vector, bm25, pool=10, top_k=5, mode="vector")) == [("a", 0), ("a", 1)]
    assert _pairs(sim.fuse(vector, bm25, pool=10, top_k=1, mode="vector")) == [("a", 0)]
    out = sim.fuse(vector, bm25, pool=3, top_k=5, mode="bm25")
    assert _pairs(out) == [("b", 0), ("a", 1)]
    assert [i["sources"] for i in out] == ["bm25", "both"]
    with pytest.raises(ValueError):
        sim.fuse(vector, bm25, pool=3, top_k=5, mode="nope")


def test_fuse_item_shape():
    out = sim.fuse([_v("a", 2, score=0.8, hits=[0])], [], pool=5, top_k=5)
    assert out == [
        {
            "doc_key": "a",
            "similarity": 0.8,
            "rank": 1,
            "substring_hit": True,
            "substring_hits": [0],
            "chunk_index": 2,
            "sources": "vector",
        }
    ]


def _refetch_record(first_allowed, restricted=True):
    # top_k=2 -> 첫 풀 6, 재조회 풀 12
    vector = [_v("a", n, score=1.0 - 0.01 * n, allowed=(n >= 6 and first_allowed) or False) for n in range(12)]
    return _record(vector, [], restricted=restricted)


def test_simulate_current_refetches_when_short_and_page_full():
    out = sim.simulate_current(_refetch_record(True), 2)
    assert _pairs(out) == [("a", 6), ("a", 7)]


def test_simulate_current_no_refetch_when_not_restricted():
    out = sim.simulate_current(_refetch_record(True, restricted=False), 2)
    assert out == []


def test_simulate_current_no_refetch_when_page_not_full():
    # 풀 6보다 벡터가 짧고 BM25는 rank<6 항목이 4건뿐이라 페이지가 차지 않았다 -> 재조회하지 않는다.
    vector = [_v("a", n, allowed=False) for n in range(5)]
    bm25 = [_b("b", n, n, allowed=False) for n in range(4)] + [_b("late", 0, 8)]
    rec = _record(vector, bm25, restricted=True)
    assert sim.simulate_current(rec, 2) == []
    # 재조회했다면 rank 8 항목이 들어왔을 것이다
    assert _pairs(sim.fuse(vector, bm25, pool=12, top_k=2)) == [("late", 0)]


def test_simulate_current_no_refetch_when_enough():
    vector = [_v("a", n) for n in range(12)]
    rec = _record(vector, [], restricted=True)
    assert len(sim.simulate_current(rec, 2)) == 2
    assert _pairs(sim.simulate_current(rec, 2)) == _pairs(sim.fuse(vector, [], pool=6, top_k=2))


def _rrf_property_record():
    fillers = [_v("f", n) for n in range(1, 10)]
    commons = [_v("c", n) for n in range(5)]
    vector = [_v("V0", 0)] + fillers + commons  # 벡터 순위 0, 1..9, 10..14
    bm25 = [_b("c", n, rank) for n, rank in zip(range(5), (14, 13, 12, 11, 10))]
    return vector, bm25


@pytest.mark.parametrize("pool", [15, 30])
def test_rrf_common_chunks_beat_vector_only_top1(pool):
    vector, bm25 = _rrf_property_record()
    out = sim.fuse(vector, bm25, pool=pool, top_k=5, rrf_k=60)
    assert sum(1 for i in out if i["sources"] == "both") == 5
    assert ("V0", 0) not in _pairs(out)


def test_rrf_small_k_lets_vector_only_top1_in():
    vector, bm25 = _rrf_property_record()
    out = sim.fuse(vector, bm25, pool=15, top_k=5, rrf_k=10)
    assert ("V0", 0) in _pairs(out)


def test_union_candidates():
    vector = [_v("a", n) for n in range(30)]
    bm25 = [_b("b", 0, 0), _b("a", 12, 1), _b("b", 1, 40)]
    out = sim.union_candidates(_record(vector, bm25))
    pairs = _pairs(out)
    assert len(pairs) == 10 and len(set(pairs)) == 10
    assert [i["rank"] for i in out] == list(range(1, 11))
    base = _pairs(sim.fuse(vector, bm25, pool=15, top_k=5))
    assert pairs[:5] == base
    rest = [p for p in [("a", n) for n in range(30)] if p not in base][:5]
    assert pairs[5:] == rest


def test_union_skips_disallowed():
    vector = [_v("a", 0, allowed=False)] + [_v("a", n) for n in range(1, 20)]
    out = sim.union_candidates(_record(vector, []))
    assert ("a", 0) not in _pairs(out)


def test_variants_list():
    names = [v.name for v in sim.VARIANTS]
    assert names == [
        "current", "pool5", "pool10", "pool15", "pool20", "pool30", "pool45", "pool60",
        "vector_top5", "vector_top10", "bm25_top5", "bm25_top10",
        "cand10_current", "cand10_pool15", "cand10_pool60",
        "k10_pool15", "k10_pool30", "k20_pool15", "k20_pool30",
        "w0.5_pool15", "w0.5_pool30", "w0.7_pool15", "w0.7_pool30",
        "union10",
    ]  # fmt: skip
    assert len(names) == len(set(names)) == 24
    by = {v.name: v for v in sim.VARIANTS}
    assert (by["k10_pool15"].rrf_k, by["w0.7_pool30"].bm25_weight, by["cand10_pool60"].top_k) == (10, 0.7, 10)
    assert by["vector_top10"].kind == "vector" and by["bm25_top5"].kind == "bm25"
    assert by["current"].kind == "current" and by["cand10_current"].top_k == 10


def test_applicable():
    by = {v.name: v for v in sim.VARIANTS}
    assert sim.applicable(by["pool60"], 60) and not sim.applicable(by["pool60"], 59)
    assert sim.applicable(by["current"], 30) and not sim.applicable(by["current"], 29)
    assert sim.applicable(by["cand10_current"], 60) and not sim.applicable(by["cand10_current"], 30)
    assert sim.applicable(by["vector_top5"], 1)
    assert sim.applicable(by["union10"], 15) and not sim.applicable(by["union10"], 14)


def test_no_variant_outputs_disallowed_chunks():
    rng = random.Random(7)
    for _ in range(40):
        vector, bm25 = _random_lists(rng, universe=70)
        rec = _record(vector, bm25, restricted=True)
        disallowed = set(_pairs(vector + bm25)) - {
            (i["doc_key"], i["chunk_index"]) for i in vector + bm25 if i["allowed"]
        }
        for variant in sim.VARIANTS:
            if not sim.applicable(variant, 60):
                continue
            (copy,) = sim.apply_variant([rec], variant)
            assert not (set(_pairs(copy["retrieved"])) & disallowed), variant.name


def test_apply_variant_and_metrics():
    vector = [_v("d0", 0, hits=[0]), _v("d1", 0)]
    bm25 = [_b("d1", 0, 0), _b("d2", 0, 1)]
    rec = _record(vector, bm25, expected_substrings=["x"], reranked=[{"stale": True}])
    by = {v.name: v for v in sim.VARIANTS}
    (vec_copy,) = sim.apply_variant([rec], by["vector_top5"])
    (bm_copy,) = sim.apply_variant([rec], by["bm25_top5"])
    assert "reranked" not in vec_copy and "reranked" in rec
    assert rec["retrieved"] == []
    vec_m = compute_metrics([vec_copy], k=5)["overall"]
    bm_m = compute_metrics([bm_copy], k=5)["overall"]
    assert vec_m["chunk_recall_at_k"] == 1.0 and vec_m["chunk_hit_at_1"] == 1.0
    assert bm_m["chunk_recall_at_k"] == 0.0 and bm_m["recall_at_k"] == 0.0
    assert vec_m["recall_at_k"] == 1.0


def test_select_records():
    recs = [{"id": "a", "split": "tune"}, {"id": "b", "split": "holdout"}, {"id": "c"}, {"id": "d", "split": None}]
    assert [r["id"] for r in sim.select_records(recs)] == ["a", "c", "d"]
    assert [r["id"] for r in sim.select_records(recs, include_holdout=True)] == ["a", "b", "c", "d"]


def _consistent(record):
    out = sim.simulate_current(record, record["retrieve_k"])
    return {**record, "retrieved": out}


def test_consistency_flags_tampered_record():
    rng = random.Random(3)
    vector, bm25 = _random_lists(rng, universe=60)
    good = _consistent(_record(vector, bm25, rid="good"))
    bad = _consistent(_record(vector, bm25, rid="bad"))
    bad["retrieved"] = list(reversed(bad["retrieved"])) or [{"doc_key": "zz", "chunk_index": 9}]
    if bad["retrieved"] == good["retrieved"]:
        bad["retrieved"] = bad["retrieved"][:-1]
    assert sim.consistency([good, bad]) == ["bad"]
    assert sim.consistency([good]) == []


def test_composition_stats_membership_classes():
    def rec(rid, vector, bm25, subs=("x",)):
        return _record(vector, bm25, rid=rid, expected_substrings=list(subs), split="holdout" if rid == "vo" else "tune")

    records = [
        rec("same", [_v("A", 0, hits=[0])], [_b("A", 0, 0, hits=[0])]),
        rec("diff", [_v("A", 0, hits=[0])], [_b("B", 0, 0, hits=[0])]),
        rec("vo", [_v("F", 0), _v("G", 0, hits=[0])], [_b("F", 0, 0)]),
        rec("bo", [_v("A", 0)], [_b("B", 0, 0, hits=[0])]),
        rec("none", [_v("A", 0)], [_b("B", 0, 0)]),
        rec("nosub", [_v("A", 0, hits=[0])], [_b("A", 0, 0, hits=[0])], subs=()),
    ]
    stats = sim.composition_stats(records, 15, corpus_chunks=100)
    assert stats["answer_membership"] == {
        "both_same": 1, "both_different": 1, "vector_only": 1, "bm25_only": 1, "neither": 1
    }  # fmt: skip
    assert stats["vector_only_cases"] == [{"id": "vo", "split": "holdout", "vector_rank": 2, "final_rank": 2}]
    assert stats["pool"] == 15 and stats["n_cases"] == 6
    assert stats["pool_over_corpus"] == pytest.approx(0.15)
    # 공통 청크: same, vo(F), nosub가 1건씩, 나머지 0건 -> 평균 3/6, 중앙값 0.5
    assert stats["common_mean"] == pytest.approx(3 / 6)
    assert stats["common_median"] == 0.5
    assert stats["common_ratio_mean"] == pytest.approx((3 / 15) / 6)
    assert 0.0 < stats["top5_common_share"] < 1.0
    assert sim.composition_stats(records, 15)["pool_over_corpus"] is None


def test_composition_vector_only_outside_final():
    # 벡터 2건 + 풀 15: 최종 결과는 2*pool건까지 보므로 항상 안에 있어 final_rank가 채워진다
    rec = _record([_v("G", 0, hits=[0])], [], expected_substrings=["x"])
    case = sim.composition_stats([rec], 15)["vector_only_cases"][0]
    assert case["vector_rank"] == 1 and case["final_rank"] == 1


def _render_records():
    rng = random.Random(11)
    records = []
    for n in range(6):
        vector, bm25 = _random_lists(rng, universe=60)
        rec = _consistent(_record(vector, bm25, rid=f"r{n}", split="holdout" if n % 2 else "tune"))
        records.append(rec)
    return records


def test_render_smoke_and_mismatch_lines():
    records = _render_records()
    out = sim.render_pool_sim_markdown(records, depth=60, corpus_chunks=120)
    assert "일치 검사: 6건 중 불일치 0건" in out
    assert "대상: tune 3건" in out and "기록 깊이 60" in out and "코퍼스 청크 120" in out
    assert "| current |" in out and "| union10 |" in out and "건너뛴 변형" not in out
    assert "| 풀 | 풀/코퍼스 |" in out and "벡터에만 있는 정답 케이스 (풀 15)" in out
    assert "대상: 전체 6건 (holdout 포함)" in sim.render_pool_sim_markdown(records, depth=60, include_holdout=True)


def test_render_mismatch_hides_holdout_ids_and_skips_deep_variants():
    records = _render_records()
    # r1은 holdout, r0은 tune
    records[1]["retrieved"] = []
    records[0]["retrieved"] = [{"doc_key": "zz", "chunk_index": 9}]
    out = sim.render_pool_sim_markdown(records, depth=30)
    assert "일치 검사: 6건 중 불일치 2건" in out
    assert "불일치가 있으므로 이 캐시의 모의 수치는 쓰지 않는다." in out
    assert "r0" in out and "r1" not in out and "holdout 불일치 1건" in out
    skipped = next(line for line in out.splitlines() if line.startswith("건너뛴 변형:"))
    assert "pool45" in skipped and "pool60" in skipped and "cand10_current" in skipped
    assert "pool30" not in skipped


# ---------------------------------------------------------------------------
# hybrid_overfetch_factor 기록 (HYBRID_OVERFETCH_FACTOR)
# ---------------------------------------------------------------------------


def _factor_record(**extra):
    # 벡터 1위(a,0)는 BM25에 없고 (a,1)·(a,2)는 양쪽에 있다. top_k=2.
    # 풀 6이면 (a,1)·(a,2)가 앞서 (a,0)이 밀리고, 풀 2면 (a,0)이 두 번째로 남는다.
    vector = [_v("a", n, score=1.0 - 0.01 * n) for n in range(6)]
    bm25 = [_b("a", 1, 0), _b("a", 2, 1)] + [_b("b", n, n + 2) for n in range(4)]
    return _record(vector, bm25, retrieve_k=2, **extra)


def test_simulate_current_without_factor_field_is_unchanged():
    rec = _factor_record()
    assert _pairs(sim.simulate_current(rec, 2)) == [("a", 1), ("a", 2)]
    assert sim.simulate_current(rec, 2) == sim.simulate_current(
        _factor_record(hybrid_overfetch_factor=3), 2
    )


def test_simulate_current_honours_record_factor():
    rec = _factor_record(hybrid_overfetch_factor=1)
    assert _pairs(sim.simulate_current(rec, 2)) == [("a", 1), ("a", 0)]


def test_simulate_current_factor_one_refetch_doubles_to_two():
    # top_k=2, 배수 1: 첫 풀 2는 전부 불허라 비고, 재조회 풀 4에서 (a,2)·(a,3)이 채워진다
    vector = [_v("a", n, score=1.0 - 0.01 * n, allowed=n >= 2) for n in range(4)]
    rec = _record(vector, [], restricted=True, retrieve_k=2, hybrid_overfetch_factor=1)
    assert _pairs(sim.simulate_current(rec, 2)) == [("a", 2), ("a", 3)]


def test_consistency_reproduces_factor_one_record():
    rec = _factor_record(hybrid_overfetch_factor=1)
    rec["retrieved"] = sim.simulate_current(rec, 2)
    assert sim.consistency([rec]) == []
    # 배수 필드가 없으면 3으로 재현하므로 같은 기록과 어긋난다
    del rec["hybrid_overfetch_factor"]
    assert sim.consistency([rec]) == [rec["id"]]


def test_applicable_and_label_follow_record_factor():
    by = {v.name: v for v in sim.VARIANTS}
    assert sim.applicable(by["current"], 10, factor=1)
    assert not sim.applicable(by["current"], 9, factor=1)
    assert sim.applicable(by["current"], 30) and not sim.applicable(by["current"], 29)
    assert sim.record_factor([]) == 3
    assert sim.record_factor([_factor_record(), _factor_record(hybrid_overfetch_factor=1)]) == 3
    assert sim.record_factor([_factor_record(hybrid_overfetch_factor=1)]) == 1
    assert sim._pool_label(by["current"], 1) == "5(재조회 10)"
    assert sim._pool_label(by["current"]) == "15(재조회 30)"
