"""
RAG 후보 풀·병합 규칙 오프라인 모의 (순수 모듈).

`rag_eval.py --live --dump-ranks`가 레코드에 저장한 벡터·BM25 순위 목록(접근 제어 필터 이전)으로
풀 크기와 RRF 병합 규칙을 바꿔 가며 검색 결과를 다시 계산하고, 변형별 지표를 비교합니다.
표준 라이브러리와 scripts.eval.rag_eval_metrics만 import하며 app, 파일, DB, 네트워크에 접근하지 않습니다.

청크는 (doc_key, chunk_index) 쌍으로 식별합니다. 입력은 --dump-ranks로 저장한 레코드의 필드입니다.
- vector_ranked: [{doc_key, chunk_index, allowed, substring_hits, score}] (벡터 순서)
- bm25_ranked:   [{doc_key, chunk_index, allowed, substring_hits, rank}] (BM25 순서, rank는 0부터)
- acl_restricted, retrieve_k, retrieved(실제 검색 결과)

fuse의 hybrid 모드는 app/core/rag/retriever.py의 _rrf_merge와 같은 순서로 점수를 누적해 동점 처리까지
같게 만들며, simulate_current는 retriever.retrieve의 하이브리드 경로(풀 3배, 접근 제어 재조회 1회)를 재현합니다.
consistency가 그 재현이 기록된 retrieved와 일치하는지 검사합니다.
"""

import statistics
from dataclasses import dataclass

from scripts.eval.rag_eval_metrics import _fmt, compute_metrics

# app/core/rag/retriever.py의 _OVERFETCH_FACTOR / _OVERFETCH_MAX_FACTOR / _ACL_MAX_REFETCH 값의 사본입니다.
# 이 모듈은 app을 import하지 않으므로 따로 두며, tests/test_rag_pool_sim.py가 retriever 값과 같은지 비교합니다.
_OVERFETCH_FACTOR = 3
_OVERFETCH_MAX_FACTOR = 12
_ACL_MAX_REFETCH = 1

_TUNE_SPLITS = ("tune", None)
_COMPOSITION_POOLS = (15, 30, 60)
_VECTOR_ONLY_POOLS = (15, 30)


def _pair(item: dict) -> tuple[str, int]:
    return (item["doc_key"], item["chunk_index"])


def fuse(
    vector: list[dict],
    bm25: list[dict],
    *,
    pool: int,
    top_k: int,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    mode: str = "hybrid",
) -> list[dict]:
    """풀 크기로 자른 뒤 접근 허용 후보만 남겨 병합합니다. 반환 항목은 retrieved 항목과 같은 형태입니다.

    mode="hybrid"는 _rrf_merge와 같습니다. 벡터 순위는 필터 후 0부터 다시 매기고 BM25는 원래 rank를 유지하며,
    점수 내림차순 안정 정렬이라 동점이면 벡터 항목, BM25 전용 항목 순서(삽입 순서)를 따릅니다.
    mode="vector" / "bm25"는 해당 목록의 허용 항목을 순서대로 top_k건 반환합니다.
    similarity는 벡터 score이고 BM25 전용 청크는 0.0입니다. sources는 풀 안 후보 목록 소속(both/vector/bm25)입니다.
    """
    v = [i for i in vector[:pool] if i["allowed"]]
    b = [i for i in bm25 if i["rank"] < pool and i["allowed"]]
    v_pairs = {_pair(i) for i in v}
    b_pairs = {_pair(i) for i in b}

    info: dict[tuple[str, int], dict] = {}
    scores: dict[tuple[str, int], float] = {}
    sim: dict[tuple[str, int], float] = {}
    for item in v:
        info.setdefault(_pair(item), item)
    for item in b:
        info.setdefault(_pair(item), item)

    if mode == "hybrid":
        for rank, item in enumerate(v):
            key = _pair(item)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
            sim[key] = item["score"]
        for item in b:
            key = _pair(item)
            scores[key] = scores.get(key, 0.0) + bm25_weight * (1.0 / (rrf_k + item["rank"] + 1))
            sim.setdefault(key, 0.0)
        ordered = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)[:top_k]
    elif mode == "vector":
        sim = {_pair(i): i["score"] for i in v}
        ordered = [_pair(i) for i in v][:top_k]
    elif mode == "bm25":
        sim = {_pair(i): 0.0 for i in b}
        ordered = [_pair(i) for i in b][:top_k]
    else:
        raise ValueError(f"알 수 없는 mode: {mode}")

    return [
        _result_item(key, info[key], rank, sim[key], _sources(key, v_pairs, b_pairs))
        for rank, key in enumerate(ordered, start=1)
    ]


def _sources(key: tuple[str, int], v_pairs: set, b_pairs: set) -> str:
    if key in v_pairs and key in b_pairs:
        return "both"
    return "vector" if key in v_pairs else "bm25"


def _result_item(key: tuple[str, int], source_item: dict, rank: int, similarity: float, sources: str) -> dict:
    hits = list(source_item["substring_hits"])
    return {
        "doc_key": key[0],
        "similarity": similarity,
        "rank": rank,
        "substring_hit": bool(hits),
        "substring_hits": hits,
        "chunk_index": key[1],
        "sources": sources,
    }


def simulate_current(record: dict, top_k: int) -> list[dict]:
    """retriever.retrieve의 하이브리드 경로를 재현합니다.

    풀은 top_k x factor(레코드의 hybrid_overfetch_factor, 없으면 3)이고, 접근 제한이 있어 병합 결과가 top_k건 미만이며 첫 풀에서 후보 페이지가 가득 찼으면
    (접근 필터 이전 기준) 풀을 한 번 늘려 다시 병합합니다(retrieve의 재조회 루프와 같은 조건).
    """
    vector, bm25 = record["vector_ranked"], record["bm25_ranked"]
    factor = record.get("hybrid_overfetch_factor", _OVERFETCH_FACTOR)
    refetch_count = 0
    while True:
        pool = top_k * factor
        merged = fuse(vector, bm25, pool=pool, top_k=top_k)
        candidates_full = (
            len(vector[:pool]) >= pool or sum(1 for i in bm25 if i["rank"] < pool) >= pool
        )
        next_factor = min(factor * 2, _OVERFETCH_MAX_FACTOR)
        if not (
            record["acl_restricted"]
            and len(merged) < top_k
            and candidates_full
            and refetch_count < _ACL_MAX_REFETCH
            and next_factor > factor
        ):
            return merged
        refetch_count += 1
        factor = next_factor


def union_candidates(record: dict, *, base_pool: int = 15, base_k: int = 5, total: int = 10) -> list[dict]:
    """고정 풀 base_pool의 하이브리드 상위 base_k건 뒤에 같은 풀의 벡터 허용 항목을 순서대로 total건까지 채웁니다.

    채우는 항목도 vector[:base_pool] 안에서만 고릅니다(실제 검색이 가져오는 후보 범위와 같게 둡니다).
    """
    vector, bm25 = record["vector_ranked"], record["bm25_ranked"]
    items = fuse(vector, bm25, pool=base_pool, top_k=base_k)
    present = {(i["doc_key"], i["chunk_index"]) for i in items}
    b_pairs = {_pair(i) for i in bm25 if i["rank"] < base_pool and i["allowed"]}
    for item in vector[:base_pool]:
        if len(items) >= total:
            break
        key = _pair(item)
        if not item["allowed"] or key in present:
            continue
        present.add(key)
        sources = "both" if key in b_pairs else "vector"
        items.append(_result_item(key, item, len(items) + 1, item["score"], sources))
    return items[:total]


@dataclass(frozen=True)
class Variant:
    name: str
    group: str
    kind: str  # current | hybrid | vector | bm25 | union
    top_k: int
    pool: int | None = None  # None이면 기록된 전체 깊이(current는 top_k x 3 / x 6)
    rrf_k: int = 60
    bm25_weight: float = 1.0


def _hybrid(name: str, group: str, pool: int, top_k: int = 5, **kw) -> Variant:
    return Variant(name, group, "hybrid", top_k, pool, **kw)


VARIANTS: tuple[Variant, ...] = (
    Variant("current", "P", "current", 5),
    *(_hybrid(f"pool{p}", "P", p) for p in (5, 10, 15, 20, 30, 45, 60)),
    Variant("vector_top5", "V/B", "vector", 5),
    Variant("vector_top10", "V/B", "vector", 10),
    Variant("bm25_top5", "V/B", "bm25", 5),
    Variant("bm25_top10", "V/B", "bm25", 10),
    Variant("cand10_current", "C", "current", 10),
    _hybrid("cand10_pool15", "C", 15, 10),
    _hybrid("cand10_pool60", "C", 60, 10),
    _hybrid("k10_pool15", "K", 15, rrf_k=10),
    _hybrid("k10_pool30", "K", 30, rrf_k=10),
    _hybrid("k20_pool15", "K", 15, rrf_k=20),
    _hybrid("k20_pool30", "K", 30, rrf_k=20),
    _hybrid("w0.5_pool15", "W", 15, bm25_weight=0.5),
    _hybrid("w0.5_pool30", "W", 30, bm25_weight=0.5),
    _hybrid("w0.7_pool15", "W", 15, bm25_weight=0.7),
    _hybrid("w0.7_pool30", "W", 30, bm25_weight=0.7),
    Variant("union10", "U", "union", 10, pool=15),
)


def record_factor(records: list[dict]) -> int:
    """레코드들이 기록한 hybrid_overfetch_factor 중 가장 큰 값(기록이 없으면 3)."""
    return max((r.get("hybrid_overfetch_factor", _OVERFETCH_FACTOR) for r in records), default=_OVERFETCH_FACTOR)


def applicable(variant: Variant, depth: int, factor: int = _OVERFETCH_FACTOR) -> bool:
    """기록 깊이가 변형이 필요로 하는 풀 이상이면 True(current 계열은 top_k x factor x 2 이상, 기본 factor 3이면 x 6)."""
    if variant.kind == "current":
        return depth >= variant.top_k * min(factor * 2, _OVERFETCH_MAX_FACTOR)
    if variant.pool is None:
        return True
    return depth >= variant.pool


def record_depth(record: dict) -> int:
    """레코드에 기록된 순위 목록의 깊이(벡터 목록 길이와 BM25 최대 rank + 1 중 큰 값)."""
    bm25 = record["bm25_ranked"]
    return max(len(record["vector_ranked"]), max((i["rank"] for i in bm25), default=-1) + 1)


def _variant_items(record: dict, variant: Variant) -> list[dict]:
    vector, bm25 = record["vector_ranked"], record["bm25_ranked"]
    if variant.kind == "current":
        return simulate_current(record, variant.top_k)
    if variant.kind == "union":
        return union_candidates(record, base_pool=variant.pool or 15, total=variant.top_k)
    pool = variant.pool if variant.pool is not None else record_depth(record)
    return fuse(
        vector,
        bm25,
        pool=pool,
        top_k=variant.top_k,
        rrf_k=variant.rrf_k,
        bm25_weight=variant.bm25_weight,
        mode=variant.kind,
    )


def apply_variant(records: list[dict], variant: Variant) -> list[dict]:
    """retrieved를 변형의 결과로 바꾼 레코드 사본을 반환합니다(reranked는 제거해 지표가 retrieved를 쓰게 함)."""
    copies = []
    for record in records:
        items = _variant_items(record, variant)
        copy = {k: v for k, v in record.items() if k != "reranked"}
        copy["retrieved"] = items
        copy["top_similarity"] = max((i["similarity"] for i in items), default=0.0)
        copies.append(copy)
    return copies


def consistency(records: list[dict]) -> list[str]:
    """simulate_current 결과가 기록된 retrieved와 (doc_key, chunk_index) 순서까지 다른 레코드의 id."""
    mismatched = []
    for record in records:
        simulated = [_pair(i) for i in simulate_current(record, record["retrieve_k"])]
        if simulated != [_pair(i) for i in record["retrieved"]]:
            mismatched.append(record["id"])
    return mismatched


def _candidates(record: dict, pool: int) -> tuple[list[dict], list[dict]]:
    v = [i for i in record["vector_ranked"][:pool] if i["allowed"]]
    b = [i for i in record["bm25_ranked"] if i["rank"] < pool and i["allowed"]]
    return v, b


def _classify_answer(record: dict, pool: int) -> str:
    v, b = _candidates(record, pool)
    v_ans = {_pair(i) for i in v if i["substring_hits"]}
    b_ans = {_pair(i) for i in b if i["substring_hits"]}
    if v_ans and b_ans:
        return "both_same" if v_ans & b_ans else "both_different"
    if v_ans:
        return "vector_only"
    if b_ans:
        return "bm25_only"
    return "neither"


def composition_stats(records: list[dict], pool: int, corpus_chunks: int | None = None) -> dict:
    """풀 안(접근 필터 후) 벡터·BM25 후보의 겹침과 정답 청크의 소속 분포를 집계합니다."""
    commons = []
    shares = []
    membership = {"both_same": 0, "both_different": 0, "vector_only": 0, "bm25_only": 0, "neither": 0}
    vector_only_cases = []
    for record in records:
        v, b = _candidates(record, pool)
        commons.append(len({_pair(i) for i in v} & {_pair(i) for i in b}))
        top = fuse(record["vector_ranked"], record["bm25_ranked"], pool=pool, top_k=5)
        if top:
            shares.append(sum(1 for i in top if i["sources"] == "both") / len(top))
        if not record.get("expected_substrings"):
            continue
        cls = _classify_answer(record, pool)
        membership[cls] += 1
        if cls == "vector_only":
            vector_rank = next(r for r, i in enumerate(v, start=1) if i["substring_hits"])
            wide = fuse(record["vector_ranked"], record["bm25_ranked"], pool=pool, top_k=2 * pool)
            final_rank = next((i["rank"] for i in wide if i["substring_hits"]), None)
            vector_only_cases.append(
                {
                    "id": record["id"],
                    "split": record.get("split"),
                    "vector_rank": vector_rank,
                    "final_rank": final_rank,
                }
            )
    n = len(records)
    return {
        "pool": pool,
        "n_cases": n,
        "common_mean": sum(commons) / n if n else None,
        "common_median": statistics.median(commons) if commons else None,
        "common_ratio_mean": sum(c / pool for c in commons) / n if n else None,
        "top5_common_share": sum(shares) / len(shares) if shares else None,
        "pool_over_corpus": pool / corpus_chunks if corpus_chunks else None,
        "answer_membership": membership,
        "vector_only_cases": vector_only_cases,
    }


def select_records(records: list[dict], include_holdout: bool = False) -> list[dict]:
    """기본은 split이 tune이거나 없는 레코드만, include_holdout이면 전부 반환합니다."""
    if include_holdout:
        return list(records)
    return [r for r in records if r.get("split") in _TUNE_SPLITS]


def _pool_label(variant: Variant, factor: int = _OVERFETCH_FACTOR) -> str:
    if variant.kind == "current":
        return f"{variant.top_k * factor}(재조회 {variant.top_k * min(factor * 2, _OVERFETCH_MAX_FACTOR)})"
    if variant.kind == "union":
        return f"{variant.pool}+벡터"
    return "전체" if variant.pool is None else str(variant.pool)


def _is_tune(record_or_case: dict) -> bool:
    return record_or_case.get("split") in _TUNE_SPLITS


def render_pool_sim_markdown(
    records: list[dict],
    *,
    depth: int,
    corpus_chunks: int | None = None,
    include_holdout: bool = False,
) -> str:
    """일치 검사, 변형별 지표, 카테고리별 표, 풀 구성 표, 벡터에만 있는 정답 케이스를 markdown으로 렌더링합니다."""
    by_id = {r["id"]: r for r in records}
    mismatched = consistency(records)
    lines = [f"일치 검사: {len(records)}건 중 불일치 {len(mismatched)}건"]
    if mismatched:
        lines.append("불일치가 있으므로 이 캐시의 모의 수치는 쓰지 않는다.")
        shown = [i for i in mismatched if _is_tune(by_id[i])]
        hidden = len(mismatched) - len(shown)
        if shown:
            lines.append("불일치 id: " + ", ".join(shown))
        if hidden:
            lines.append(f"holdout 불일치 {hidden}건")

    selected = select_records(records, include_holdout)
    target = f"전체 {len(selected)}건 (holdout 포함)" if include_holdout else f"tune {len(selected)}건"
    lines += ["", f"대상: {target}", f"기록 깊이 {depth}"]
    if corpus_chunks is not None:
        lines.append(f"코퍼스 청크 {corpus_chunks}")

    factor = record_factor(records)
    ran = [v for v in VARIANTS if applicable(v, depth, factor)]
    skipped = [v.name for v in VARIANTS if not applicable(v, depth, factor)]
    metrics = {v.name: compute_metrics(apply_variant(selected, v), k=v.top_k) for v in ran}

    lines += [
        "",
        "| 변형 | 묶음 | 풀 | k | 문서 recall@k | 청크 recall@k | 청크 MRR | 청크 hit@1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for v in ran:
        o = metrics[v.name]["overall"]
        lines.append(
            f"| {v.name} | {v.group} | {_pool_label(v, factor)} | {v.top_k} | {_fmt(o['recall_at_k'])} "
            f"| {_fmt(o['chunk_recall_at_k'])} | {_fmt(o['chunk_mrr'], pct=False)} "
            f"| {_fmt(o['chunk_hit_at_1'])} |"
        )
    if skipped:
        lines.append("")
        lines.append("건너뛴 변형: " + ", ".join(skipped))

    if ran:
        categories = sorted(metrics[ran[0].name]["categories"])
        for title, key in (("카테고리별 청크 recall@k", "chunk_recall_at_k"), ("카테고리별 청크 hit@1", "chunk_hit_at_1")):
            lines += ["", title, "| 변형 | " + " | ".join(categories) + " |", "| --- |" + " --- |" * len(categories)]
            for v in ran:
                cells = []
                for c in categories:
                    agg = metrics[v.name]["categories"][c]
                    cells.append(_fmt(agg[key]) if agg["n_chunk_recall_scored"] else "-")
                lines.append(f"| {v.name} | " + " | ".join(cells) + " |")

    pools = [p for p in _COMPOSITION_POOLS if p <= depth]
    stats = {p: composition_stats(selected, p, corpus_chunks) for p in pools}
    if pools:
        lines += [
            "",
            "| 풀 | 풀/코퍼스 | 공통 청크 평균 | 중앙값 | 공통/풀 | 상위 5 중 공통 비율 "
            "| 정답: 같은 청크 양쪽 | 양쪽(다른 청크) | 벡터에만 | BM25에만 | 없음 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for p in pools:
            s = stats[p]
            m = s["answer_membership"]
            ratio = "-" if s["pool_over_corpus"] is None else _fmt(s["pool_over_corpus"])
            mean = "-" if s["common_mean"] is None else f"{s['common_mean']:.1f}"
            median = "-" if s["common_median"] is None else f"{s['common_median']:.1f}"
            lines.append(
                f"| {p} | {ratio} | {mean} | {median} | {_fmt(s['common_ratio_mean'])} "
                f"| {_fmt(s['top5_common_share'])} | {m['both_same']} | {m['both_different']} "
                f"| {m['vector_only']} | {m['bm25_only']} | {m['neither']} |"
            )

    for p in (p for p in _VECTOR_ONLY_POOLS if p in stats):
        cases = stats[p]["vector_only_cases"]
        shown = [c for c in cases if _is_tune(c)]
        hidden = len(cases) - len(shown)
        lines += ["", f"벡터에만 있는 정답 케이스 (풀 {p})"]
        if not cases:
            lines.append("없음")
        for c in shown:
            final = "밖" if c["final_rank"] is None else f"최종 {c['final_rank']}위"
            lines.append(f"{c['id']}: 벡터 {c['vector_rank']}위 → {final}")
        if hidden:
            lines.append(f"holdout {hidden}건")
    return "\n".join(lines)
