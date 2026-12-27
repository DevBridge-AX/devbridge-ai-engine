"""
RAG 검색 평가용 통계 도구: 같은 케이스로 잰 두 조건의 차이를 신뢰구간과 함께 비교합니다 (순수 모듈).

표준 라이브러리와 scripts.eval.rag_eval_metrics / scripts.eval.rag_pool_sim만 import하며
app, DB, 네트워크에 접근하지 않습니다. 입력은 rag_eval.py가 --out으로 저장한 jsonl 레코드입니다.

무엇을 하는가
- 케이스별 점수(청크/문서 recall, MRR, hit@1)를 뽑아 평균과 95% 신뢰구간(mean_ci)을 구합니다.
- 두 조건(A, B)을 같은 케이스에서 짝지어 차이(B-A)의 신뢰구간, 개선/악화/동일 건수,
  부호검정 p값(paired_diff)을 구합니다.
- --metrics에 답변 품질 지표(rag_answer_metrics.SCORE_KEYS: fact_recall, all_facts, abstained 등)를 주면
  rag_answer_eval.py가 저장한 레코드의 scores[이름]을 케이스별 점수로 씁니다(참/거짓은 1/0, None인 케이스는 그 지표에서 제외).
  이 지표는 recorded 변형으로만 계산하며 검색 지표와 함께 지정할 수 없습니다.
- 조건은 기록된 retrieved/reranked/transformed 외에 --dump-ranks 캐시의 vector_ranked / bm25_ranked로
  벡터 단독 / BM25 단독 / 하이브리드를 오프라인에서 다시 계산해 쓸 수 있습니다.
  같은 파일 하나에 서로 다른 변형을 지정해 비교할 수도 있습니다.

왜 seed 단위로 재표집하는가
같은 seed에서 파생된 paraphrase 케이스들은 같은 정답 문서와 비슷한 질문을 공유하므로 서로 독립이 아닙니다.
케이스 단위로 재표집하면 표본 수를 과대평가해 신뢰구간이 지나치게 좁아집니다. 그래서 seed_id(없으면 id)를
묶음(cluster)으로 보고, 묶음을 복원 추출한 뒤 그 묶음의 케이스를 모두 모아 평균을 냅니다(percentile 클러스터 부트스트랩).
부호검정 p값은 케이스 단위 건수라 독립을 가정하므로 참고용이며, 판단은 신뢰구간을 우선합니다.

사용 예
    python scripts/eval/rag_stats.py data/eval/rag-A.jsonl data/eval/rag-B.jsonl --labels 기준,개선
    python scripts/eval/rag_stats.py data/eval/rag-dump.jsonl --a-variant vector --b-variant hybrid --by-category
    python scripts/eval/rag_stats.py data/eval/rag-A.jsonl                      # 단일 파일: 지표별 평균과 신뢰구간
    python scripts/eval/rag_stats.py A.jsonl B.jsonl --metrics chunk_recall,doc_mrr --iters 5000 --seed 1
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

if __package__ in (None, ""):  # 파일 경로로 직접 실행할 때 레포 루트를 import 경로에 추가합니다.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.eval import rag_eval_metrics as m  # noqa: E402
from scripts.eval.rag_answer_metrics import SCORE_KEYS  # noqa: E402
from scripts.eval.rag_pool_sim import Variant, apply_variant, select_records  # noqa: E402

METRICS = ("chunk_recall", "chunk_mrr", "chunk_hit1", "doc_recall", "doc_mrr", "doc_hit1")
ANSWER_METRICS = SCORE_KEYS
_PCT_METRICS = ("chunk_recall", "chunk_hit1", "doc_recall", "doc_hit1", *ANSWER_METRICS)
VARIANT_CHOICES = ("recorded", "reranked", "transformed", "vector", "bm25", "hybrid")
_TIE_EPS = 1e-12


def _score_of(record: dict, metric: str, k: int) -> float | None:
    if metric == "chunk_recall":
        value = m.chunk_recall_at_k(record, k)
    elif metric == "chunk_mrr":
        value = m.chunk_mrr(record)
    elif metric == "chunk_hit1":
        value = m.chunk_hit_at_1(record)
    elif metric == "doc_recall":
        value = m.recall_at_k(record, k)
    elif metric == "doc_mrr":
        value = m.mrr(record)
    elif metric == "doc_hit1":
        value = m.hit_at_1(record)
    else:
        raise ValueError(f"알 수 없는 지표: {metric}")
    return None if value is None else float(value)


def _answer_score(record: dict, metric: str) -> float | None:
    """답변 평가 레코드의 scores[metric](bool은 1/0). scores가 없거나 값이 None이면 None."""
    value = (record.get("scores") or {}).get(metric)
    return None if value is None else float(value)


def case_scores(records: list[dict], metric: str, k: int = 5, source: str = "retrieved") -> dict[str, float]:
    """케이스 id별 점수. 해당 지표로 채점할 수 없는(None) 레코드는 제외합니다.

    source가 reranked이고 레코드에 reranked 키가 없으면 retrieved로 대체합니다.
    답변 지표(ANSWER_METRICS)는 레코드의 scores[metric]을 읽으며 source는 무시합니다.
    """
    if metric in ANSWER_METRICS:
        answer_scores = {}
        for record in records:
            value = _answer_score(record, metric)
            if value is not None:
                answer_scores[record["id"]] = value
        return answer_scores
    if metric not in METRICS:
        raise ValueError(f"알 수 없는 지표: {metric}")
    scores = {}
    for record in m._with_source(records, source):
        value = _score_of(record, metric, k)
        if value is not None:
            scores[record["id"]] = value
    return scores


def cluster_of(record: dict) -> str:
    """케이스가 속한 seed. seed_id가 있으면 그 값, 없으면 id."""
    seed = record.get("seed_id")
    return str(seed) if seed else str(record["id"])


def _percentile_ci(samples: list[float], level: float) -> tuple[float, float]:
    ordered = sorted(samples)
    alpha = (1.0 - level) / 2.0
    n = len(ordered)
    low = ordered[min(n - 1, max(0, int(math.floor(alpha * n))))]
    high = ordered[min(n - 1, max(0, int(math.ceil((1.0 - alpha) * n)) - 1))]
    return low, high


def _group(values: dict[str, float], clusters: dict[str, str]) -> list[tuple[float, int]]:
    """클러스터별 (값 합, 케이스 수)."""
    acc: dict[str, list[float]] = {}
    for case, value in values.items():
        slot = acc.setdefault(clusters.get(case, case), [0.0, 0])
        slot[0] += value
        slot[1] += 1
    return [(s, int(c)) for s, c in acc.values()]


def _bootstrap(groups: list[tuple[float, int]], iters: int, seed: int, level: float) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(groups)
    means = []
    for _ in range(iters):
        total = 0.0
        count = 0
        for _ in range(n):
            s, c = groups[rng.randrange(n)]
            total += s
            count += c
        means.append(total / count)
    return _percentile_ci(means, level)


def mean_ci(
    scores_by_case: dict[str, float],
    clusters: dict[str, str],
    iters: int = 10000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """평균과 percentile 클러스터 부트스트랩 신뢰구간. clusters는 case id -> seed(없으면 케이스 자신)."""
    n = len(scores_by_case)
    groups = _group(scores_by_case, clusters)
    if n == 0:
        return {"n_cases": 0, "n_clusters": 0, "mean": None, "ci_low": None, "ci_high": None}
    mean = sum(scores_by_case.values()) / n
    low, high = _bootstrap(groups, iters, seed, level)
    return {"n_cases": n, "n_clusters": len(groups), "mean": mean, "ci_low": low, "ci_high": high}


def sign_test_p(improved: int, regressed: int) -> float:
    """개선 대 악화 건수의 양측 정확 이항 부호검정 p값(동일 제외). 둘 다 0이면 1.0."""
    n = improved + regressed
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(improved, regressed) + 1))
    return min(1.0, 2.0 * tail / 2**n)


def paired_diff(
    a_scores: dict[str, float],
    b_scores: dict[str, float],
    clusters: dict[str, str],
    iters: int = 10000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """두 조건에 모두 있는 케이스의 차이(b - a) 평균, 신뢰구간, 개선/악화/동일 건수, 부호검정 p값."""
    shared = sorted(set(a_scores) & set(b_scores))
    diffs = {c: b_scores[c] - a_scores[c] for c in shared}
    improved = sum(1 for d in diffs.values() if d > _TIE_EPS)
    regressed = sum(1 for d in diffs.values() if d < -_TIE_EPS)
    result = {
        "n_cases": len(shared),
        "n_clusters": 0,
        "mean_a": None,
        "mean_b": None,
        "diff": None,
        "ci_low": None,
        "ci_high": None,
        "improved": improved,
        "regressed": regressed,
        "tied": len(shared) - improved - regressed,
        "sign_p": sign_test_p(improved, regressed),
    }
    if not shared:
        return result
    groups = _group(diffs, clusters)
    low, high = _bootstrap(groups, iters, seed, level)
    result.update(
        n_clusters=len(groups),
        mean_a=sum(a_scores[c] for c in shared) / len(shared),
        mean_b=sum(b_scores[c] for c in shared) / len(shared),
        diff=sum(diffs.values()) / len(shared),
        ci_low=low,
        ci_high=high,
    )
    return result


# ---------------------------------------------------------------- 렌더링


def _fmt_value(value: float | None, metric: str) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.1f}%" if metric in _PCT_METRICS else f"{value:.3f}"


def _fmt_diff(value: float | None, metric: str) -> str:
    if value is None:
        return "-"
    return f"{value * 100:+.1f}%p" if metric in _PCT_METRICS else f"{value:+.3f}"


def _fmt_p(p: float) -> str:
    return f"{p:.4f}"


def render_paired(rows: list[tuple[str, str, dict]], labels: tuple[str, str] = ("A", "B"), level: float = 0.95) -> str:
    """(구분, 지표, paired_diff 결과) 목록을 markdown 표로 렌더링합니다. 구분은 전체 또는 카테고리 이름입니다."""
    pct = f"{round(level * 100)}%"
    lines = [
        f"| 구분 | 지표 | n(seed) | {labels[0]} | {labels[1]} | 차이(B−A) | {pct} 신뢰구간 | 개선/악화/동일 | 부호검정 p |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group, metric, r in rows:
        if r["n_cases"] == 0:
            ci = "-"
        else:
            ci = f"[{_fmt_diff(r['ci_low'], metric)}, {_fmt_diff(r['ci_high'], metric)}]"
        lines.append(
            f"| {group} | {metric} | {r['n_cases']}({r['n_clusters']}) | {_fmt_value(r['mean_a'], metric)} "
            f"| {_fmt_value(r['mean_b'], metric)} | {_fmt_diff(r['diff'], metric)} | {ci} "
            f"| {r['improved']}/{r['regressed']}/{r['tied']} | {_fmt_p(r['sign_p'])} |"
        )
    return "\n".join(lines)


def render_single(rows: list[tuple[str, str, dict]], level: float = 0.95) -> str:
    """(구분, 지표, mean_ci 결과) 목록을 markdown 표로 렌더링합니다."""
    pct = f"{round(level * 100)}%"
    lines = [f"| 구분 | 지표 | n(seed) | 평균 | {pct} 신뢰구간 |", "| --- | --- | --- | --- | --- |"]
    for group, metric, r in rows:
        ci = "-" if r["n_cases"] == 0 else f"[{_fmt_value(r['ci_low'], metric)}, {_fmt_value(r['ci_high'], metric)}]"
        lines.append(f"| {group} | {metric} | {r['n_cases']}({r['n_clusters']}) | {_fmt_value(r['mean'], metric)} | {ci} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI


class StatsError(Exception):
    """사용자에게 한국어 메시지로 보여 줄 오류."""


def _load(path: Path) -> list[dict]:
    if not path.exists():
        raise StatsError(f"파일을 찾을 수 없습니다: {path}")
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not records:
        raise StatsError(f"읽을 수 있는 레코드가 없습니다: {path}")
    return records


def _resolve_variant(records: list[dict], variant: str, pool: int, top_k: int, path: Path) -> tuple[list[dict], str]:
    """변형에 맞는 (레코드, source)를 반환합니다."""
    if variant == "recorded":
        return records, "retrieved"
    if variant == "reranked":
        return records, "reranked"
    if variant == "transformed":
        if not any("transformed" in r for r in records):
            raise StatsError(
                f"{path}에 transformed 결과가 없어 'transformed' 변형을 계산할 수 없습니다. "
                "rag_eval.py --live --query-transform으로 다시 수집하세요."
            )
        return records, "transformed"
    if not all("vector_ranked" in r and "bm25_ranked" in r for r in records):
        raise StatsError(
            f"{path}에 순위 목록(vector_ranked/bm25_ranked)이 없어 '{variant}' 변형을 계산할 수 없습니다. "
            "rag_eval.py --live --dump-ranks로 다시 수집하세요."
        )
    return apply_variant(records, Variant(variant, "S", variant, top_k, pool)), "retrieved"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RAG 검색 평가 두 조건의 차이를 클러스터 부트스트랩 신뢰구간으로 비교합니다.")
    p.add_argument("a", type=Path, help="조건 A 결과 jsonl (단독 지정하면 지표별 평균 신뢰구간만 출력)")
    p.add_argument("b", type=Path, nargs="?", default=None, help="조건 B 결과 jsonl (생략하고 --b-variant만 주면 A 파일을 재사용)")
    p.add_argument("--a-variant", choices=VARIANT_CHOICES, default="recorded")
    p.add_argument("--b-variant", choices=VARIANT_CHOICES, default=None)
    p.add_argument("--pool", type=int, default=15, help="vector/bm25/hybrid 재계산의 후보 풀 크기 (기본 15)")
    p.add_argument("--top-k", type=int, default=5, help="재계산 결과 수이자 recall@k의 k (기본 5)")
    p.add_argument(
        "--metrics",
        default="chunk_recall,chunk_hit1,chunk_mrr",
        help=f"쉼표 구분 목록. 검색 지표: {','.join(METRICS)}. 답변 평가 파일은 {','.join(ANSWER_METRICS)}",
    )
    p.add_argument("--by-category", action="store_true", help="전체 외에 카테고리별 행도 출력")
    p.add_argument("--include-holdout", action="store_true", help="holdout 포함 (기본은 tune 또는 split 없음만)")
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--labels", default=None, help="A,B 표시 이름을 쉼표로 구분 (예: 벡터,하이브리드)")
    return p


def _run(args: argparse.Namespace) -> str:
    metrics = [x.strip() for x in args.metrics.split(",") if x.strip()]
    bad = [x for x in metrics if x not in METRICS and x not in ANSWER_METRICS]
    if bad or not metrics:
        raise StatsError(
            f"알 수 없는 지표: {', '.join(bad) or '(비어 있음)'}. 선택: {', '.join(METRICS)} / {', '.join(ANSWER_METRICS)}"
        )
    answer_requested = [x for x in metrics if x in ANSWER_METRICS]
    if answer_requested:
        if len(answer_requested) != len(metrics):
            raise StatsError("답변 지표와 검색 지표는 한 번에 같이 지정할 수 없습니다.")
        if args.a_variant != "recorded" or args.b_variant not in (None, "recorded"):
            raise StatsError("답변 지표는 recorded 변형으로만 계산할 수 있습니다(--a-variant/--b-variant 제거).")
    if args.iters < 1:
        raise StatsError("--iters는 1 이상이어야 합니다.")
    labels = ("A", "B")
    if args.labels:
        parts = [x.strip() for x in args.labels.split(",")]
        if len(parts) != 2 or not all(parts):
            raise StatsError("--labels는 'A이름,B이름' 형식이어야 합니다.")
        labels = (parts[0], parts[1])

    paired = args.b is not None or args.b_variant is not None
    raw_a = _load(args.a)
    recs_a = select_records(raw_a, args.include_holdout)
    if not recs_a:
        raise StatsError("대상 레코드가 없습니다(split 필터 후 0건). --include-holdout을 확인하세요.")
    eval_a, src_a = _resolve_variant(recs_a, args.a_variant, args.pool, args.top_k, args.a)
    by_id_a = {r["id"]: r for r in eval_a}
    clusters = {r["id"]: cluster_of(r) for r in recs_a}
    category = {r["id"]: r.get("category", "-") for r in recs_a}

    header = [f"A: {args.a} ({args.a_variant}), 대상 {len(recs_a)}건"]
    rows: list[tuple[str, str, dict]] = []

    if not paired:
        for metric in metrics:
            scores = case_scores(eval_a, metric, args.top_k, src_a)
            rows.append(("전체", metric, mean_ci(scores, clusters, args.iters, args.seed)))
            if args.by_category:
                for cat in sorted(set(category.values())):
                    sub = {c: v for c, v in scores.items() if category[c] == cat}
                    if sub:
                        rows.append((cat, metric, mean_ci(sub, clusters, args.iters, args.seed)))
        header.append(f"반복 {args.iters}회, seed {args.seed}, k={args.top_k}")
        return "\n".join(header) + "\n\n" + render_single(rows)

    path_b = args.b or args.a
    variant_b = args.b_variant or "recorded"
    recs_b = select_records(_load(path_b), args.include_holdout)
    eval_b, src_b = _resolve_variant(recs_b, variant_b, args.pool, args.top_k, path_b)
    by_id_b = {r["id"]: r for r in eval_b}
    shared = set(by_id_a) & set(by_id_b)
    if not shared:
        raise StatsError("두 입력에 공통 케이스가 없습니다.")
    for cid, rec in ((r["id"], r) for r in recs_b):
        clusters.setdefault(cid, cluster_of(rec))
        category.setdefault(cid, rec.get("category", "-"))
    only_a, only_b = len(by_id_a) - len(shared), len(by_id_b) - len(shared)
    header[0] = f"{labels[0]}: {args.a} ({args.a_variant}), 대상 {len(recs_a)}건"
    header.append(f"{labels[1]}: {path_b} ({variant_b}), 대상 {len(recs_b)}건")
    header.append(f"공통 케이스 {len(shared)}건, 한쪽에만 있는 케이스 A {only_a}건 / B {only_b}건 (제외)")
    header.append(f"반복 {args.iters}회, seed {args.seed}, k={args.top_k}")

    shared_a = [by_id_a[c] for c in sorted(shared)]
    shared_b = [by_id_b[c] for c in sorted(shared)]
    for metric in metrics:
        sa = case_scores(shared_a, metric, args.top_k, src_a)
        sb = case_scores(shared_b, metric, args.top_k, src_b)
        rows.append(("전체", metric, paired_diff(sa, sb, clusters, args.iters, args.seed)))
        if args.by_category:
            for cat in sorted({category[c] for c in shared}):
                ids = {c for c in shared if category[c] == cat}
                sub_a = {c: v for c, v in sa.items() if c in ids}
                sub_b = {c: v for c, v in sb.items() if c in ids}
                if set(sub_a) & set(sub_b):
                    rows.append((cat, metric, paired_diff(sub_a, sub_b, clusters, args.iters, args.seed)))
    return "\n".join(header) + "\n\n" + render_paired(rows, labels)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        print(_run(args))
    except StatsError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
