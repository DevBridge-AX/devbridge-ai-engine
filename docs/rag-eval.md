# RAG 품질 검증 문서 셋 (X2)

## 목적

가상 문서 10건과 질의 30건으로 (1) 검색 품질(recall@k, MRR, hit@1)과 (2) 접근 제어
(task / sensitivity 필터) 정확성을 반복 측정한다. 데이터셋과 지표 계산은 API 없이 동작하며,
실제 검색 실행(`--live`)만 임베딩 API를 호출한다. 운영 문서나 실제 개인정보는 포함하지 않는다.

## 데이터셋 구성

위치: `scripts/eval/datasets/rag_docset/` (`manifest.json` + 마크다운 40건). 아래 표는 1회차 문서 10건이고, 2회차(2026-10-28)에 30건을 추가했다(§2회차 확장 참고).

| doc_key | 유형 | task_id | 민감도 | 주제 |
| --- | --- | --- | --- | --- |
| code-review-rules | 공개 | - | normal | 코드 리뷰 규칙 |
| notification-api | 공개 | - | normal | 알림 서비스 API 명세 |
| order-schema | 공개 | - | normal | 주문 DB 스키마 |
| batch-staging | 공개 (distractor) | - | normal | 스테이징 배치 스케줄 |
| batch-prod | 공개 (distractor) | - | normal | 운영 배치 스케줄 |
| log-retention | 공개 | - | normal | 로그 보존 정책 |
| settlement-design | task 한정 | task-billing | normal | 결제 정산 과제 설계 |
| retro-billing | task 한정 | task-billing | normal | 정산 과제 스프린트 3 회고 |
| onboarding | task 한정 | task-onboarding | normal | 신규 입사자 온보딩 체크리스트 |
| hr-payroll-schema | 제한 | - | restricted | 인사 급여 테이블 스키마 |

`batch-staging` / `batch-prod`는 구조는 같고 수치(시각, 타임아웃, 재시도, 서버 대수)만 다른
distractor 쌍이다. 기존 `tests/live/fixtures/corpus`와 주제가 겹치지 않는다.

### 2회차 확장 (30건 추가, 총 40건)

같은 주제에서 환경·대상만 다른 distractor 계열을 늘려 순위 마진을 압박하고, 청크가 여러 개인 긴 문서를 넣었다.

| 계열 | doc_key | 접근 |
| --- | --- | --- |
| 배포 절차 | deploy-dev, deploy-staging, deploy-prod | 공개 |
| 로그 보관 | log-retention(기존, 앱 로그), log-retention-audit, log-retention-access | 공개 |
| 결제 재시도 | payment-retry-card, payment-retry-bank | 공개 |
| 온보딩 | onboarding-backend, onboarding-frontend, onboarding-qa | 공개 |
| API 가이드 | search-api, payment-api, file-upload-api | 공개 |
| 장애 runbook | runbook-db, runbook-queue, runbook-cache | 공개 |
| 보안 정책 | password-policy, token-policy, vpn-policy | 공개 |
| 회의록 | meeting-2026-09-w1, meeting-2026-09-w2, meeting-2026-10-w1 | task-billing |
| 정산 | settlement-daily, settlement-monthly | task-billing |
| 인사 | hr-benefits, hr-leave-policy | restricted |
| 긴 문서 | architecture-overview(8,013자), incident-postmortem-2026-08(6,175자), release-notes-2026(6,027자), api-style-guide(6,038자) | 공개 |

모든 문서는 가상이며 PII가 없다. 문서마다 수치·고유명사를 다르게 두어 distractor를 구별할 근거를 만들었다.

## 케이스 카테고리

위치: `scripts/eval/datasets/rag_cases.jsonl` (102건. 1회차 r001~r030 + 2회차 r031~r080 + 접근 제어 확장 r081~r102)

| category | 건수 (1회차 → 2회차 → 접근 제어 확장) | 설명 |
| --- | --- | --- |
| single_doc | 12 → 30 | 문서 1건이 정답, 전체 권한. 절반은 패러프레이즈·약어 표현 |
| cross_doc | 3 → 10 | 2개 문서가 모두 필요 |
| distractor | 4 → 15 | 한쪽 문서가 정답, 같은 계열 나머지는 forbidden(1건 이상) |
| acl_task | 5 → 10 → 25 | task 문서 질문. 권한 있음 / 없음(빈 목록, 다른 task) 쌍 |
| acl_restricted | 3 → 6 → 13 | restricted 문서. 열람 가능 / 불가 |
| out_of_corpus | 3 → 9 | 코퍼스 밖 질문. top similarity만 기록 |

긴 문서를 대상으로 한 8건(single_doc 6, cross_doc 2)은 `expected_substrings`(정답 청크에만 있는 문구)를 가져 청크 단위 적중을 채점한다.

각 케이스의 `access`(`accessible_task_ids`, `can_view_restricted`)는 `retriever.AccessFilter`로
변환되어 검색에 적용된다. 접근 불가 케이스는 `expected_doc_keys: []`이고 해당 문서는
`forbidden_doc_keys`에 들어간다.

#### 접근 제어 확장 (r081~r102, 22건)

필터를 껐을 때와 켰을 때를 비교하려고 권한 없는 조건의 케이스를 10건에서 32건(acl_task 21, acl_restricted 11)으로 늘렸다. 추가한 22건은 모두 `expected_doc_keys`가 비어 있어 recall·MRR·hit@1 채점 대상(61건)은 그대로다. r001~r080은 바꾸지 않았다. 80건으로 잰 회차(2~4회차, 5회차 R0)의 전체 행과 케이스 수·마진을 비교할 때는 r080까지만 집계한다.

권한이 걸린 문서는 40건 중 11건(task 지정 8, restricted 3)이며, 문서별 권한 없는 조건의 질의 수는 다음과 같다.

| 문서 | 접근 | 기존 | 추가 | 합계 |
| --- | --- | --- | --- | --- |
| settlement-design | task-billing | 1 | 2 | 3 |
| retro-billing | task-billing | 1 | 2 | 3 |
| meeting-2026-09-w1 | task-billing | 0 | 2 | 2 |
| meeting-2026-09-w2 | task-billing | 1 | 2 | 3 |
| meeting-2026-10-w1 | task-billing | 1 | 2 | 3 |
| settlement-daily | task-billing | 0 | 1 | 1 |
| settlement-monthly | task-billing | 1 | 2 | 3 |
| onboarding | task-onboarding | 1 | 2 | 3 |
| hr-payroll-schema | restricted | 2 | 3 | 5 |
| hr-benefits | restricted | 1 | 2 | 3 |
| hr-leave-policy | restricted | 1 | 2 | 3 |

r069는 forbidden이 3건(settlement-monthly, settlement-daily, settlement-design)이지만 답이 있는 settlement-monthly로 한 번만 셌다. r093은 r070의 권한 없음 쌍이라 질문이 같고, 나머지 21건은 기존 케이스가 묻지 않은 사실을 묻는다. 새 케이스의 `forbidden_doc_keys`에는 답이 있는 문서 1건만 넣었다.

## 지표 정의

- recall@k: 상위 k개 문서(청크가 아닌 문서 단위, 중복 제거) 중 expected 문서 비율
- hit@1: 1위 문서가 expected에 속하는 비율
- MRR: expected 중 가장 먼저 나온 문서의 1/rank 평균 (못 찾으면 0)
- ACL leak: acl_task / acl_restricted 케이스에서 forbidden(접근 불가) 문서가 검색 결과에 하나라도 나타난 케이스 수 (0이어야 함)
- forbidden 노출: 카테고리와 무관하게 forbidden 문서가 검색 결과에 나타난 케이스 수. distractor의 forbidden은
  접근 가능한 유사 문서라 leak이 아니며 순위 혼동 참고용이다(판정은 distractor hit@1).
- out_of_corpus top similarity: 최상위 유사도 평균/최대 (코퍼스 밖 질문이 얼마나 높게 매칭되는지)
- expected가 비어 있는 케이스(접근 거절, out_of_corpus)는 recall/MRR/hit@1 집계에서 제외한다.
- 청크 hit@k (2회차 추가): `expected_substrings`가 있는 케이스만 채점. 상위 k 청크 중 하나라도 정답 문구를 포함하면 1. 결과 파일에는 청크 원문 대신 포함 여부(`substring_hit`)만 저장한다.
- 마진 (2회차 추가): RRF 1위 청크와 2위 청크의 **벡터 유사도** 차이. 순위는 BM25를 합친 RRF 순서라 1위의 벡터 유사도가 2위보다 낮으면 음수가 된다(BM25가 끌어올린 경우). distractor는 정답이 1위인 케이스의 마진과 forbidden이 2위인 케이스의 마진을 따로 본다.

### 청크 recall 지표와 케이스 선택 필드 (R7 A1)

- 정답 문구 포함 판정은 공백 정규화(연속 공백·개행을 공백 하나로) 후 부분 문자열 비교다. 청커가 세그먼트를 개행으로 합치므로 원문과 공백이 달라질 수 있기 때문이며, 기존 정확 일치로 적중이던 청크는 그대로 적중이다.
- 결과 파일의 청크마다 포함된 정답 문구의 인덱스 목록(`substring_hits`)을 기록하고, `substring_hit`은 그 목록이 비어 있지 않은지로 유지한다. 레코드에는 `substring_format: 2`가 붙는다.
- 청크 recall@k: 상위 k 청크가 포함한 정답 문구 인덱스의 합집합 크기 / 정답 문구 수. 청크 MRR: 정답 문구를 포함한 청크 중 최고 순위의 1/rank(없으면 0). 청크 hit@1: 1위 청크가 정답 문구를 포함하는지. 순위는 청크 순위이며 문서 중복 제거를 하지 않는다.
- `expected_substrings`가 있고 새 형식인 레코드만 채점한다. 2~4회차 캐시(옛 형식)는 이 세 지표가 `-`로 제외되고 기존 표는 바뀌지 않는다.
- 케이스의 선택 필드: `split`(`tune`/`holdout`), `origin`(`seed`/`paraphrase`), `seed_id`. 있는 경우에만 검증한다. `seed`는 `seed_id`가 없어야 하고, `paraphrase`는 같은 파일의 `seed` 케이스를 `seed_id`로 가리키며 `split`이 씨앗과 같아야 한다(줄 순서 무관). 케이스 `id`는 중복될 수 없다. 이 필드가 있으면 집계에 `split:`/`origin:` 행이 추가된다.
- 정답 문구 검증(`validate_substrings`): 1~300자, 공백 정규화 후 정답 문서에 있고 다른 문서에는 없어야 한다.
- 기존 80건 중 `expected_substrings`가 있는 케이스는 8건이며, 1~4회차 결과는 바뀌지 않는다.

## 실행법

```bash
# live: 임베딩 API 호출 (RUN_LIVE_LLM=1 필수)
RUN_LIVE_LLM=1 PYTHONPATH=. python3 scripts/eval/rag_eval.py --live [--limit N] [--top-k 5]

# 저장된 결과 집계 (API 호출 없음)
PYTHONPATH=. python3 scripts/eval/rag_eval.py --from-cache data/eval/rag-YYYYmmdd-HHMMSS.jsonl
```

- 비용: 임베딩만 발생한다. 시드 40문서(청크 단위 임베딩, 약 130청크) + 질의 102건(질의당 1회). LLM 호출은 없다.
- `--no-access-filter`(`--live` 전용): 모든 케이스를 전체 권한으로 검색한다. 채점은 케이스의 `forbidden_doc_keys` 그대로라 ACL leak 열이 "필터가 없으면 노출되는 케이스 수"가 된다. 메타 파일의 `access_filter`가 `false`로 남는다.
- `--embed-retries N`(`--live` 전용): 임베딩 호출이 429(요청 제한)로 실패하면 15·30·60초 대기 후 최대 N번 다시 시도한다. 평가 전용이고 앱 경로는 재시도하지 않는다. 재시도할 때마다 응답에 적힌 한도 이름과 값을 출력하고, 하루 한도면 기다려도 풀리지 않으므로 재시도하지 않고 멈춘다. 메타 파일에 `embed_retries`와 실제 재시도 횟수 `embed_retry_count`가 남는다.
- `--manifest PATH --cases PATH`로 다른 문서 셋·케이스 파일을 지정할 수 있다.
- `EMBEDDING_PROVIDER=local EMBEDDING_MODEL=BAAI/bge-m3`(실행 환경변수)로 실행하면 임베딩을 로컬 모델(`app/core/embeddings/local_embedder.py`, 선택 의존성 `local-embed`)로 만든다. API를 호출하지 않으므로 `GMS_API_KEY`와 요청 한도가 필요 없고, `RUN_LIVE_LLM=1`은 그대로 필요하다. 모델 파일이 이미 받아져 있으면 `HF_HUB_OFFLINE=1`로 외부 접속 없이 실행된다. 메타 파일에 `embedding_provider`, `embedding_model`이 남는다. 다른 임베딩 모델로 잰 회차와는 수치를 직접 비교할 수 없다.
- `CHUNK_CONTEXT_ENABLED=true`(실행 환경변수)로 시딩하면 청크 문맥 보강 임베딩(`app/core/rag/chunk_context.py`)이 적용된다. 레코드에 `chunk_context`·`chunk_context_bm25` 플래그가 기록된다. 청크 수만큼 문맥 생성 모델 호출이 추가된다.
- `--rerank`(`--live` 전용, `RERANK_ENABLED=true` 필요): 후보 `RERANK_CANDIDATES`건을 가져와 `app/core/rag/reranker.py`로 재정렬한 결과(`reranked`)를 원래 순서(`retrieved`)와 함께 저장한다. 케이스당 리랭크 모델 호출 1회가 추가된다. `RERANK_PROVIDER=local`이면 레코드에 `rerank_scores`(reranked 항목별 리랭커 점수, 같은 순서)도 저장한다. `--rerank-interval SEC`는 케이스 간 대기, `--rerank-retries N`은 429(요청 제한) 시 15·30·60초 백오프 재시도 횟수다(평가 전용, 앱 경로는 재시도 없이 fail-open). `--from-cache`는 `reranked`가 있으면 기준선·리랭크·차이 표를 함께 출력한다.
- `--query-transform`(`--live` 전용, `QUERY_TRANSFORM_MODE=multi_query` 또는 `hyde` 필요): 케이스마다 `app/core/rag/query_transform.py`로 질의를 변환해 다시 검색한 결과(`transformed`)를 원래 질문의 검색 결과(`retrieved`)와 함께 저장하고, `query_transform_stage`, `query_transform_latency_ms`, `query_variants`(multi_query는 생성 질의, hyde는 가상 문서 단락, fallback이면 빈 목록)를 남긴다. 케이스당 질의 변환 모델 호출 1회가 추가된다. `--rerank`와 함께 쓰면 리랭커가 변환 검색의 후보를 받아 `reranked`는 변환 + 리랭크 결과가 된다. 메타 파일에 `query_transform_mode`, `query_transform_model`, `query_transform_variants`가 남는다. `--from-cache`는 `transformed`가 있으면 기준선·변환·차이 표를 함께 출력한다.
- `--query-transform-file PATH`(`--query-transform` 필요): 질의 변환 모델 호출 대신 미리 만든 모델 출력 파일(JSONL: `mode`, `question`, `raw`, `model`)에서 읽는다. API 호출이 없고 `app/core/rag/query_transform.py`의 파싱·fail-open은 그대로 실행되며, 파일에 없는 질문은 `fallback:LookupError`가 된다. 메타 파일에 `query_transform_source: "file"`, `query_transform_file_sha256`, `query_transform_file_models`가 남고 `query_transform_model`은 파일의 모델 라벨로 바뀐다. 형식은 `docs/rag-eval-org-dataset.md`의 "오프라인 생성"을 참고한다.
- `--live`는 tmp 디렉터리에 sqlite DB와 벡터스토어를 만들어 운영 데이터와 격리하며,
  결과는 `data/eval/rag-{YYYYmmdd-HHMMSS}.jsonl`에 저장된다.
- 오프라인 검증: `python -m pytest tests/test_rag_docset.py tests/test_rag_eval_metrics.py`
- 배관 스모크: `tests/test_rag_eval_smoke.py`가 임베딩을 모킹해 `--live` 경로(시딩, retrieve, 캐시, 리포트)를 오프라인으로 검증한다(품질 아님, plumbing only).

### 순위 목록 기록과 후보 풀 모의

하이브리드 검색은 벡터와 BM25에서 각각 `top_k × 3`개를 가져와 RRF(k=60)로 합친다. 풀 크기나 병합 규칙을 바꿨을 때의 결과를 조건마다 다시 실행하지 않고 보려고, 케이스마다 두 순위 목록을 한 번 저장해 두고 나머지는 저장된 목록으로 계산한다.

```bash
# 1) 순위 목록을 함께 저장 (임베딩 호출 수는 그대로, LLM 호출 없음)
RUN_LIVE_LLM=1 PYTHONPATH=. python3 scripts/eval/rag_eval.py --live --dump-ranks [N] [...]

# 2) 저장된 목록으로 변형별 지표 계산 (API 호출 없음)
PYTHONPATH=. python3 scripts/eval/rag_eval.py --from-cache data/eval/rag-....jsonl --pool-sim [--include-holdout]
```

**기록 (`--dump-ranks`)**

- 케이스마다 벡터와 BM25 후보 목록을 N건(값을 생략하면 60)까지 저장한다. 접근 제어로 거르기 **전**의 목록이고, 걸러지는 청크는 `allowed: false`로 표시한다.
- 추가되는 레코드 필드: `vector_ranked`(`doc_key`, `chunk_index`, `allowed`, `substring_hits`, `score`), `bm25_ranked`(같은 키 + `rank`), `retrieve_k`, `hybrid_overfetch_factor`, `acl_restricted`. `retrieved`·`reranked` 항목에는 `chunk_index`가 붙는다. 청크 원문은 저장하지 않는다.
- 청크는 `doc_key` + `chunk_index`로 식별한다. DB의 청크 id는 실행마다 달라지지만 이 쌍은 청커가 같으면 실행이 달라도 같은 청크를 가리킨다.
- N은 `retrieve_k × min(HYBRID_OVERFETCH_FACTOR × 2, 12)` 이상이어야 한다(기본 배수 3이면 `retrieve_k × 6`, `--rerank`면 `retrieve_k`는 `RERANK_CANDIDATES`). 접근 제어 재조회가 풀 배수를 두 배로 늘리기 때문이다. 모자라면 인자 오류로 끝난다.
- `BM25_ENABLED=false`에서는 쓸 수 없다. 벡터 단독 수치는 모의에서 나온다.
- `.meta.json`에 `dump_ranks`, `retrieve_k`, `hybrid_overfetch_factor`, `corpus_chunks`가 추가된다. 오프라인 모의(`--pool-sim`, `--fuse-with`)는 레코드의 `hybrid_overfetch_factor`로 그 실행의 풀을 재현하고, 필드가 없는 기존 캐시는 3으로 본다.
- 옵션을 쓰지 않으면 레코드, 메타, 리포트는 이전과 같다.

**모의 (`--pool-sim`)**

출력은 다음 순서다.

1. 일치 검사 한 줄. 저장된 목록으로 현행 규칙을 다시 계산한 결과가 그 실행의 실제 `retrieved`와 같은지 전 케이스에서 비교한다. 불일치가 1건이라도 있으면 그 캐시의 모의 수치는 쓰지 않는다.
2. 변형별 전체 지표 표(문서 recall@k, 청크 recall@k, 청크 MRR, 청크 hit@1).
3. 카테고리별 청크 recall@k, 청크 hit@1 표.
4. 풀 15·30·60의 구성 표: 양쪽 목록에 공통인 청크 수, 상위 5개 중 공통 청크 비율, 정답 청크가 어느 목록에 있었는지(같은 청크가 양쪽에 / 양쪽에 있지만 서로 다른 청크 / 벡터에만 / BM25에만 / 없음).
5. 정답 청크가 벡터 목록에만 있던 케이스의 벡터 순위와 병합 뒤 순위(풀 15, 30).

변형은 코드에 고정돼 있다(`scripts/eval/rag_pool_sim.py`의 `VARIANTS`, 24개). 결과를 본 뒤 변형을 더하지 않는다.

| 묶음 | 변형 | 보는 것 |
| --- | --- | --- |
| P | `current`(풀 `top_k × 3`, 접근 제한 재조회 포함), `pool5`~`pool60` (상위 5) | 풀 크기에 따른 차이. `pool15`가 리랭커를 끈 경로, `pool30`이 리랭커를 켠 경로의 풀이다 |
| V/B | `vector_top5`, `vector_top10`, `bm25_top5`, `bm25_top10` | 벡터 단독, BM25 단독 |
| C | `cand10_current`, `cand10_pool15`, `cand10_pool60` (상위 10) | 리랭커가 받는 후보 10건에 정답 청크가 들어 있는 비율 |
| K | `k10_pool15`, `k10_pool30`, `k20_pool15`, `k20_pool30` | RRF k를 줄였을 때 |
| W | `w0.5_pool15`, `w0.5_pool30`, `w0.7_pool15`, `w0.7_pool30` | BM25 쪽 가중을 낮췄을 때 |
| U | `union10` | 풀 15 하이브리드 상위 5건 뒤를 같은 풀의 벡터 순위로 채운 후보 10건 |

- 기본은 `split`이 `tune`이거나 없는 케이스만 집계한다. `--include-holdout`을 주면 홀드아웃도 집계하지만, 케이스 id가 나오는 줄에는 튜닝셋만 적고 홀드아웃은 건수만 적는다.
- 기록 깊이가 변형의 풀보다 얕으면 그 변형은 건너뛰고 이름을 따로 적는다.
- 현행 규칙에서는 풀이 61개 이하이면 양쪽 목록에 다 있는 청크가 한쪽에만 있는 청크를 순위와 상관없이 이긴다(`2/(60+p) > 1/61`은 `p < 62`와 같다). 구성 표는 이 성질이 실제로 몇 건에 영향을 주는지 보기 위한 것이다.
- 모의가 운영 검색과 같은지는 세 가지로 확인한다: 현행 병합 함수(`retriever._rrf_merge`)와의 결과 순서 비교(무작위 합성 목록 300벌), 임베딩을 모킹한 기본 셋 80건과 `--rerank` 실행의 일치 검사, 접근 제한 재조회가 일어나는 문서 셋의 일치 검사(`tests/test_rag_pool_sim.py`, `tests/test_rag_eval_smoke.py`). 근사 검색을 쓰는 벡터스토어에서 깊이 60 목록의 앞부분이 실제 검색 결과와 같은지는 라이브 실행의 일치 검사로 본다.

## 구조·Git 문서 셋 (R-7.0 A2)

기존 40건은 모두 마크다운이고 문서당 평균 청크가 1.5개이며, 코드 블록과 Git 커밋이 없고 시딩이 `"md"`로 고정되어 있었다.
그래서 청킹 문제와 운영 경로의 `doc_type` 처리가 측정되지 않았다. 이 셋은 긴 구조 문서, 표, 코드 블록, 일반 텍스트, Git 커밋을 넣어 그 부분을 따로 잰다.

위치: `scripts/eval/datasets/rag_docset_struct/`(`manifest.json`, 문서 19건, `commits.json`)와 `scripts/eval/datasets/rag_cases_struct.jsonl`.
기존 40/80 셋은 바뀌지 않으며 회귀 기준선으로 그대로 쓴다.

### 구성 (39건)

| 구분 | 건수 | 형식 | 글자 수 | 비고 |
| --- | --- | --- | --- | --- |
| 긴 구조 문서 | 6 | .md | 8,123~8,797자 | 8,000자 이상, 섹션(`##`/`###`) 25개 이상, 코드 블록·표 포함 |
| 매우 긴 구조 문서 | 3 | .md | 25,268~26,183자 | 아래 "긴 문서 보강" 참고 |
| 중간 구조 문서 | 6 | .md | 2,542~2,673자 | 유사 쌍 2쌍 포함 |
| 일반 텍스트 | 4 | .txt | 1,582~1,748자 | 대조군(헤더·표·코드 블록 없음) |
| Git 커밋 | 20 | commits.json | - | 유사 커밋 3쌍 |

manifest에 추가된 필드(모두 선택, 기존 manifest는 그대로 로드된다):

- `source_kind`: `document`(기본) 또는 `git_commit`
- `ingest_doc_type`: 문서를 인덱싱할 때 파이프라인에 넘기는 `doc_type`(SPEC, DESIGN, REPORT, MEETING_NOTE, ETC). 없으면 `"md"`
- `commit_hash`: `git_commit` 항목이 `commits.json`에서 가리키는 커밋

정답 문구 검증과 보존율에서 쓰는 "원문"은 문서는 파일 텍스트, Git 커밋은 Git 인덱싱 파이프라인이 만드는 커밋 텍스트(`_build_commit_text`)다.

manifest `note`의 접두(`long`, `mid`, `xlong`, `txt`, `git`)가 문서 그룹이다. `--live` 레코드에 정답 문서의 그룹이 `doc_group`으로 기록되고, 리포트에 "문서 그룹" 표(그룹별 청크 recall@k / MRR / hit@1)가 추가된다. 이 필드가 없는 이전 결과 파일은 출력이 바뀌지 않는다.

#### 긴 문서 보강 (xlong 3건)

5회차에서 문서 카테고리 4개의 청크 recall@5가 모두 100%였다. 긴 문서가 8,100~8,800자라 청크가 6~8개이고, 상위 5개를 가져오면 정답 청크가 거의 따라오기 때문이다. 그래서 문서당 청크가 50개 이상 나오는 문서 3건을 추가했다.

| doc_key | 내용 / `doc_type` | 글자 수 | 반복 섹션 | 가장 큰 표 | 청크 수 (운영 경로) |
| --- | --- | --- | --- | --- | --- |
| `search-api-reference` | 상품 검색 API 레퍼런스 / SPEC | 25,268 | 엔드포인트 10개 × 소제목 5개 | 36행 | 54 |
| `support-routing-rules` | 고객센터 상담 배정 규칙 명세 / SPEC | 26,057 | 상담 큐 10개 × 소제목 5개 | 34행 | 54 |
| `feature-flag-catalog` | 피처 플래그 운영 카탈로그 / DESIGN | 26,183 | 플래그 10개 × 소제목 5개 | 33행 | 54 |

요건(테스트로 고정):

- 22,000~28,000자, 운영 경로 청크 16개 이상, 헤더(`##`/`###`) 50개 이상
- 같은 `###` 제목이 10회 이상 반복되고, 그 소제목을 가진 `##` 섹션이 10개 이상이며 각각 2,000자 이상
- 코드 블록 6개 이상(그중 2개 이상에 `#` 주석 줄), 표 3개 이상(그중 1개는 30행 이상)
- 기존 두 manifest와 겹치지 않는 `topic`

구성의 특징:

- 섹션마다 소제목이 같고("요청 파라미터", "배정 조건" 등) 대상 이름은 상위 `##` 제목 줄에만 있다. 섹션 본문에는 대상 이름이 나오지 않는다.
- 소절 본문은 한 문단이 380~480자 안팎이다. 형제 섹션과 틀이 같고 숫자만 다른 문장과, 그 대상에만 있는 문장이 섞여 있다.
- 30행 이상 표 3개 중 2개(1,927자, 2,003자)는 한 문단이 1,500자를 넘어 글자 수 기준으로 잘리는 경로를 탄다. 나머지 1개(1,484자)는 한 청크에 들어간다. 기존 16건에는 이 경로를 타는 문단이 없었다(가장 긴 문단 1,155자).

이 구성은 한 번 고쳐 쓴 결과다. 처음 구성이 왜 의도한 경우를 재지 못했는지는 아래 "트러블슈팅: 긴 문서 보강 1차 구성"에 적었다.

### 케이스 (216건: 씨앗 72 + 증강 144)

`rag_cases_struct.jsonl`. 씨앗은 id `s001`~`s072`이고 `s061`~`s072`가 긴 문서 보강분이다(문서당 섹션 2, 표 1, 코드 1). 증강 케이스는 씨앗마다 2건(`<씨앗 id>-p1`, `-p2`)이며 카테고리, split, 정답 문서, 정답 문구를 씨앗에서 그대로 물려받는다. 아래 표는 씨앗 기준이고 증강을 합치면 칸마다 3배다(tune 147, holdout 69).

| category | tune | holdout | 합계 |
| --- | --- | --- | --- |
| long_doc_section | 15 | 7 | 22 |
| table_lookup | 10 | 5 | 15 |
| code_block | 9 | 4 | 13 |
| git_commit | 11 | 5 | 16 |
| plain_text | 4 | 2 | 6 |
| 합계 | 49 | 23 | 72 |

작성 규칙(괄호는 `s001`~`s060` 중 해당 건수):

- 긴 문서 섹션: 하위 섹션 본문에만 답이 있다. 같은 구조의 섹션이 여러 대상(센터, 서비스, 택배사 등)에 반복되고 대상 이름은 헤더에만 있는 경우를 과반으로 둔다(13/16). 질문에는 대상 이름이 있고 정답 문구에는 없다.
- 표 조회: 표의 특정 행 값을 묻는다. 15행 이상 표의 8번째 이후 행을 과반으로 둔다(7/12).
- 코드 블록: 답이 코드 블록 안에 있다. `#` 주석 줄이 있는 블록 9/10.
- Git 커밋: 패치를 봐야 답할 수 있는 것(바뀐 코드 줄, 추가된 설정값·제약·테스트, 변경 이유를 적은 주석)을 묻는다. 커밋 메시지만 읽고 답할 수 있는 질문은 두지 않는다. 정답 문구가 커밋 텍스트의 800자 이후에 있는 경우 13/16(검수 반영 후).
- 유사 쌍: 구조가 같고 값만 다른 문서 쌍과, 같은 파일을 다르게 고친 커밋 쌍에서 낸 질문은 반대쪽을 `forbidden_doc_keys`에 넣는다(10건).
- 정답 문구는 원문에서 그대로 복사한 20~300자이며 한 섹션·한 행·한 블록 안에 있다. 문서와 질문 초안은 AI가 작성했고, 검수 결과는 아래 "씨앗 검수"에 적었다.

긴 문서 보강분(`s061`~`s072`)에 더한 규칙(테스트로 고정):

- 섹션 질문 6건의 정답은 형제 섹션마다 같은 틀로 있고 숫자만 다른 문장이다(문서 안에 같은 틀이 8회 이상). 질문에는 대상 이름이 있고 정답의 숫자는 없다. 그래서 어느 섹션의 문장인지는 상위 제목으로만 알 수 있다.
- 섹션 질문의 정답은 상위 `##` 제목 줄에서 1,600자 이상 뒤에 있다. 청크 크기(1,500자)보다 먼 거리라 제목과 정답이 한 청크에 함께 들어갈 수 없다.
- 정답 위치: 문서마다 뒤 1/3에 1건 이상, 12건 중 앞 1/3은 3건 이하(실제 3건).
- 표 질문은 30행 이상 표의 21번째 행 이후를 묻는다.
- 같은 문서의 정답 문구끼리 원문에서 1,500자 이상 떨어져 있고, 정답 문구는 문서 안에서 한 번만 나온다.
- 정답은 문서 내용과 구조만 보고 골랐고, 보존율이나 검색 결과를 보고 씨앗을 고치지는 않았다. 씨앗 검수(아래)에서 고친 s072도 같은 기준(다른 자리에서 답할 수 있는지)으로만 고쳤다.

증강(패러프레이즈)은 아래 "질문 증강 절차"로 추가했고 결과는 "증강 결과와 데이터셋 동결"에 적었다. holdout은 두 번(기준선, 최종)만 측정한다.

### 질문 증강 절차

씨앗마다 바꿔 쓴 질문을 2개까지 더해 표본을 늘린다. 검수에서 `ok`로 판정한 것만 데이터셋에 들어간다. `scripts/eval/rag_augment.py`는 LLM, 임베딩, 네트워크를 호출하지 않는다. 질문을 새로 쓰는 일은 스크립트 밖에서 하고, 스크립트는 입력 내보내기, 후보 검증, 검수 표 만들기, 반영만 한다.

| 단계 | 명령 | 결과 |
| --- | --- | --- |
| 1. 씨앗 검수 | `--export-seed-review` → 검수 → `--check-seed-review <csv>` | 씨앗 검수 CSV, `ng` 행과 고쳐 쓴 질문 목록 |
| 2. 생성 입력 | `--export-input [--batch-size 24]` | 묶음별 입력 jsonl과 프롬프트 txt |
| 3. 생성 | (스크립트 밖) 프롬프트대로 바꿔 써서 줄마다 `{"seed_id", "style", "question"}` | 생성 결과 jsonl |
| 4. 후보 가져오기 | `--import-candidates <파일…> --generator <이름>` | 후보 jsonl(탈락 사유 포함), 요약 |
| 4-1. 모자란 유형만 재생성 | `--export-input --only-missing <후보>` → 생성 → `--import-candidates … --merge <후보>` | 탈락했던 항목만 바뀌고 `attempt`가 늘어난다 |
| 5. 1차 판정(선택) | `--export-precheck-input <후보>` → 판정 → `--set-precheck <판정> --candidates <후보>` | 후보에 `same` / `different` / `unsure` 기록 |
| 6. 검수 | `--export-review <후보>` | 증강 검수 CSV |
| 7. 반영 | `--apply-review <csv> --candidates <후보>` | 케이스 파일 끝에 paraphrase 케이스 추가 |

```bash
PYTHONPATH=. python3 scripts/eval/rag_augment.py --export-seed-review
PYTHONPATH=. python3 scripts/eval/rag_augment.py --export-input
PYTHONPATH=. python3 scripts/eval/rag_augment.py --import-candidates out-b1.jsonl out-b2.jsonl out-b3.jsonl --generator <이름>
PYTHONPATH=. python3 scripts/eval/rag_augment.py --export-review data/eval/rag-augment-candidates-<ts>.jsonl
PYTHONPATH=. python3 scripts/eval/rag_augment.py --apply-review <검수한 csv> --candidates data/eval/rag-augment-candidates-<ts>.jsonl
```

작업 파일은 `--out`을 주지 않으면 `data/eval/`(gitignore) 아래에 타임스탬프 이름으로 생긴다. 대상은 구조·Git 셋이다(`--manifest`, `--cases`의 기본값). 기존 40·80 셋은 증강하지 않는다.

**유형 배정**: 씨앗 순번(파일 순서, 0부터)을 3으로 나눈 나머지에 따라 유형 2개를 돌려 가며 준다. 72건이면 유형별 48개다.

| 유형 | 내용 | 배정 |
| --- | --- | --- |
| `colloquial` | 사내 메신저에서 묻듯 구어체 한 문장 | 나머지 0, 2 |
| `keyword` | 검색창에 넣듯 핵심어만 나열 | 나머지 0, 1 |
| `synonym` | 대상 이름·숫자·식별자가 아닌 일반 낱말을 다른 말로 바꾼 한 문장 | 나머지 1, 2 |

**생성 입력**: 입력 레코드에는 `seed_id`, `question`, `styles`만 들어간다. 정답 문구, 문서 키, 카테고리, 메모는 입력과 프롬프트 어디에도 넣지 않는다(문서의 낱말을 그대로 가져다 쓰면 BM25에 유리한 질문이 된다). 프롬프트 문구는 코드(`build_generation_prompt`)에 있다. 한계: 생성 주체가 파일에 접근할 수 있는 환경에서 실행되면 "문서를 보지 않고 썼다"는 것은 프롬프트 지시 수준의 보장이다. 생성 주체는 후보 레코드의 `generator`에 남긴다.

**자동 필터** (`scripts/eval/rag_augment_filters.py`, 탈락 사유는 후보의 `filter_reasons`에 기록):

| 사유 | 탈락 조건 |
| --- | --- |
| `multiline` | 줄바꿈이 있음 |
| `length` | 8자 미만 또는 200자 초과 |
| `duplicate` | 공백·문장부호·대소문자를 무시하면 씨앗 질문, 다른 씨앗 질문, 먼저 통과한 다른 후보와 같음 |
| `near_identical` | 씨앗 질문과 글자 bigram 자카드 유사도가 0.9 초과 |
| `digits` | 숫자 집합이 씨앗 질문과 다름(`2회`를 `두 번`으로 바꿔도 탈락) |
| `identifiers` | 영문 식별자 집합이 씨앗 질문과 다름(`p99`, `/me/points`, `NR_410` 등. 대소문자 무시) |
| `answer_leak` | 정답 문구를 포함 |

한글로 된 대상 이름(센터, 서비스, 큐 이름)은 필터가 잡지 못한다. 대신 정답 위의 섹션 제목에 있는 낱말 중 씨앗 질문에 들어 있던 것이 후보에서 빠지면 검수 CSV의 `flags`에 `target-term-missing:<낱말>`로 표시한다. 이 표시는 탈락에 쓰지 않는다.

**검수 CSV**: UTF-8(BOM 포함)으로 쓰므로 표 프로그램에서 바로 열린다. 저장할 때도 UTF-8 CSV여야 한다. 검수 기준은 CSV 옆의 `.guide.txt`에 있다.

- 씨앗 검수: `question`, `expected_substring`, `section_path`(정답 위의 `##` > `###` 제목), `answer_context`(정답 앞뒤 150자, 정답은 `【 】`로 표시), `flags`, `verdict`, `comment`. 기준은 (1) 실제 직원이 물을 법한 질문이다 (2) `expected_substring`이 그 질문의 답이다 (3) 문서의 다른 곳에서는 답할 수 없다 (4) 질문이 답을 미리 말하지 않는다. 씨앗은 스크립트가 고치지 않는다. 고친 뒤에 생성한다(씨앗이 바뀌면 그 씨앗의 후보는 쓸 수 없다).
- 증강 검수: 필터를 통과한 후보만 나온다. `seed_question`, `candidate`, `expected_substring`, `flags`, `precheck`, `verdict`, `comment`. 기준은 (1) 씨앗과 같은 정답 문구로 답할 수 있다 (2) 대상이 유지됐다 (3) 숫자·식별자가 유지됐다 (4) 실제 직원이 쓸 법한 문장이다 (5) 정답을 미리 말하고 있지 않다. `flags`에 `header-only-clue`가 있는 줄(대상 이름이 섹션 제목에만 있는 씨앗)은 대상 이름부터 본다.
- `precheck`는 참고용이다. 이 값으로 탈락시키지 않는다.

**반영 규칙**:

- `ok` 행만 케이스가 된다. id는 `<seed_id>-p1`(첫 번째 배정 유형) 또는 `-p2`(두 번째 배정 유형)이고, 한쪽만 `ok`여도 번호는 유형 위치를 따른다.
- `origin: "paraphrase"`, `seed_id`, `note: "paraphrase: <유형>"`. `category`, `split`, `expected_doc_keys`, `forbidden_doc_keys`, `expected_substrings`, `access`는 씨앗 것을 그대로 쓴다.
- 검수 중 `candidate`를 고쳐 쓴 행은 자동 필터를 다시 통과해야 하고 `note`에 `; edited`가 붙는다.
- 빈 `verdict`, `ok`·`ng` 외의 값, 필터 통과 후보인데 행이 없는 경우, `seed_question`이 지금의 씨앗 질문과 다른 경우(낡은 CSV)는 오류이고 케이스 파일은 바뀌지 않는다.
- 씨앗 줄은 바이트 단위로 그대로 두고 새 줄을 씨앗 순서로 뒤에 붙인다. 이미 paraphrase 케이스가 있는 파일에는 다시 반영하지 않는다.

`tests/test_rag_docset_struct.py`의 증강 불변식 테스트가 반영 결과를 다시 검사한다(id 형식, 물려받은 필드, 유형 배정, 필터 통과, 줄 순서). 증강이 0건인 지금도 통과한다.

### 시딩

문서는 manifest의 `ingest_doc_type`을 `doc_type`으로 넘겨 인덱싱한다. 커밋은 tmp sqlite DB에서 Git 인덱싱 파이프라인(`ingest_git_commits`)으로 인덱싱하며, 커밋 LLM 분석은 꺼 두고 Spring 호출은 하지 않는다.

### 실행

```bash
# live (RUN_LIVE_LLM=1 필수, 임베딩 API 호출)
RUN_LIVE_LLM=1 PYTHONPATH=. python3 scripts/eval/rag_eval.py --live \
  --manifest scripts/eval/datasets/rag_docset_struct/manifest.json \
  --cases scripts/eval/datasets/rag_cases_struct.jsonl [--out PATH]

# 모든 문서를 "md"로 인덱싱(기존 방식과 비교)
... --live ... --force-doc-type md

# API 없이 청킹만으로 정답 문구 보존율 확인
PYTHONPATH=. python3 scripts/eval/rag_eval.py --preserve-report \
  --manifest scripts/eval/datasets/rag_docset_struct/manifest.json \
  --cases scripts/eval/datasets/rag_cases_struct.jsonl [--force-doc-type md]
```

**씨앗 검수 (2026-12-14)**

72건을 `rag_augment.py --export-seed-review`로 내보내 건별로 검수했다. 기준은 네 가지다. (1) 정답 문구가 질문에 답한다. (2) 같은 문서의 다른 자리에서는 답할 수 없다. (3) 다른 문서에서는 답할 수 없다. (4) 질문이 실제로 물을 법한 문장이다. 문서 원문을 읽는 AI 검토를 세 묶음으로 나눠 돌린 뒤 지적된 건을 원문과 대조해 판정했다. 사람이 따로 한 검수는 아니다.

결과는 그대로 둔 것 56건, 고친 것 16건이다. 카테고리, split, 정답 문서, 유사 쌍 지정은 바꾸지 않았다.

| 사유 | 건 | 고친 방법 |
| --- | --- | --- |
| 커밋 메시지(제목·본문)만으로 답할 수 있음 | s046, s048, s049, s050, s053, s054, s055, s057, s058, s059, s060 | 패치에만 있는 내용을 묻도록 질문과 정답 문구를 바꿈(s049는 질문만) |
| 같은 문서의 다른 자리에서도 답할 수 있음 | s018, s023, s029, s072 | 그 섹션·블록에만 있는 내용으로 질문과 정답 문구를 바꿈 |
| 정답 문구가 질문의 일부만 답함 | s016 | 질문을 정답 문구에 맞춤 |

Git 씨앗 16건 중 11건이 첫 사유에 걸렸다. 이 질문들은 커밋의 첫 청크(메시지)만 가져와도 답할 수 있는데 정답 문구는 뒤쪽 패치 청크에 있어서, 맞게 검색하고도 청크 지표에서는 실패로 채점될 수 있었다. 5회차의 Git 청크 지표는 이 질문들로 잰 값이므로 이후 측정과 직접 비교하지 않는다. 고친 뒤에는 16건 모두 정답이 패치에만 있고, 그중 13건은 800자 이후(둘째 청크 이후)에 있다.

s023은 정답 문구를 2개에서 1개로 줄였다. 지금 셋에는 정답 문구가 2개인 씨앗이 없다.

**증강 결과와 데이터셋 동결 (2026-12-14)**

| 단계 | 결과 |
| --- | --- |
| 생성 | 씨앗 72건 × 유형 2개 = 144건. 생성 쪽에는 씨앗 질문만 보여 줬다 |
| 자동 필터 | 통과 140, 탈락 4(전부 `digits`: "한 번"을 "1회"로 써서 숫자가 생김). 탈락분만 한 번 다시 생성해 4건 모두 통과 |
| 사전 검토 | same 142, different 1, unsure 1. same의 사유가 전부 같은 문구라 판정 근거로 쓰지 않았다 |
| 검수 | 144건을 건별로 읽어 ok 144, 그중 5건은 문장을 고쳤다(s002·s006·s014·s053의 synonym, s047의 keyword). 고친 문장은 `note`에 `edited`가 붙는다 |
| 반영 | 144건 추가. 유형별 48건씩, tune 98 / holdout 46 |

고친 5건의 사유: 문서가 정의한 이름을 다른 말로 바꾼 것(s006의 심각도 "경고"·"위험", s053의 "쿠폰")과 뜻이 달라지거나 어색한 낱말(s002 "밤샘 정비", s014 "간직하나요", s047 "재강등")이다. 사전 검토가 different·unsure로 본 2건(s039, s042 synonym)은 원문을 확인하고 같은 질문으로 판정했다.

검수는 씨앗 검수와 같은 방식(AI 생성, AI 검토, 원문 대조)이며 사람이 따로 한 검수는 아니다. 생성과 검수에 같은 계열 모델을 썼으므로 어투 편향이 남아 있을 수 있다.

이 상태로 데이터셋을 동결한다.

- 케이스 216건(씨앗 72, 증강 144), 문서 19건, 커밋 20건
- `dataset_sha256`: `1b08ea634f4ed814031c1d6bd190727a56096edd536bd65f2ac70c587b3909db`
- `tests/test_rag_docset_struct.py`의 `test_dataset_frozen`이 건수와 이 값을 고정한다. 문서, 커밋, 케이스 중 하나라도 바꾸면 테스트가 실패한다.
- 기준선과 최종 측정은 이 값이 같은 실행끼리만 비교한다. 데이터셋을 바꿔야 하면 기준선부터 다시 잰다.

`--live`는 결과 jsonl 옆에 `<out>.meta.json`을 쓴다. 키: `doc_type_mode`, `manifest`, `cases`, `dataset_sha256`, `git_sha`, `chunker_version`, `chunk_context_bm25`, `git_chunk_context_body`, `top_k`, `rerank`, `access_filter`, `embed_retries`, `embed_retry_count`, `created_at`, `seeding`(`chunks_by_source_type`, `embedding_provider_tokens`).

### 오프라인 보존율 (이번 변경 기준)

API를 쓰지 않는 청킹 전용 점검이다(검색 품질 측정이 아님). 아래 표는 씨앗 72건(정답 문구 72개) 기준이다(씨앗 검수 전에는 73개였고 보존율은 같았다). 증강 케이스는 정답 문구가 씨앗과 같아 216건 기준으로는 216/216, `md` 강제 시 213/216이다.

| 모드 | 보존 | 문서 청크 | Git 청크 | 보존되지 않은 케이스 |
| --- | --- | --- | --- | --- |
| 운영 경로(manifest의 `ingest_doc_type`) | 72/72 (100%) | 223 | 71 | 없음 |
| `--force-doc-type md` | 71/72 (98.6%) | 250 | 71 | s015 |

긴 문서 보강 전(60건, 정답 문구 61개)에는 운영 경로 61/61(문서 청크 61), `md` 강제 60/61(문서 청크 87)이었다. 보강분 12건은 두 모드 모두 전부 보존된다.

정답 문구가 300자 이하라 현재 청커에서도 대부분 한 청크에 들어가며, 이 지표는 이미 상한이라 개선 근거로 쓰지 않는다.

보강분에서 확인한 것(운영 경로, 청킹만 본 결과):

- 섹션 질문 6건은 정답 청크에 상위 `##` 제목도, 자기 `###` 소제목도 없다(6/6). 대신 **다음 섹션의 제목 두 줄**이 청크 끝에 붙어 있다(6/6). 현재 청커가 헤더 줄을 뒤따르는 본문이 아니라 앞 문단에 붙이기 때문이다(아래 트러블슈팅의 "추가로 드러난 것").
- 표 질문 3건은 정답 행이 든 청크에 섹션 제목이 없다. 1,500자를 넘는 표 2개는 2개 청크로 잘리고(행 수 28+11, 24+12, 겹침 포함) 뒤쪽 청크에는 표 머리글이 없다. s071의 정답 행은 겹침 구간이라 두 청크에 모두 들어 있다.
- 보강 문서 3건의 청크는 문서당 54개이고 그중 49~50개가 600자 이하다. 기존 긴 문서 6건은 청크가 6~8개이고 대부분 1,400자 안팎이다.

72건 기준의 라이브 기준선은 아직 없다. 5회차 수치는 보강 전 60건·132청크, 씨앗 검수 전 질문 기준이며, 코퍼스가 294청크로 늘어 경쟁 청크가 달라지므로 기존 60건의 수치도 다시 재야 한다. 시딩 임베딩 토큰은 약 10만~11만으로 추정한다(5회차 64,796, 원문 글자 수 117,394 → 194,902자 기준 추정).

### 구조 지표와 BM25 단독 평가 (API 없음)

청커나 BM25 토큰화를 고칠 때마다 임베딩 호출 없이 바로 볼 수 있는 지표다. 둘 다 게이트가 없고 몇 번을 돌려도 비용이 들지 않는다.

```bash
# 청크 구조 지표 (문서별 상세는 --verbose)
PYTHONPATH=. python3 scripts/eval/rag_eval.py --structure-report \
  --manifest scripts/eval/datasets/rag_docset_struct/manifest.json [--force-doc-type md] [--verbose]

# BM25 단독 평가 (홀드아웃은 기본 제외)
PYTHONPATH=. python3 scripts/eval/rag_eval.py --bm25-only \
  --manifest scripts/eval/datasets/rag_docset_struct/manifest.json \
  --cases scripts/eval/datasets/rag_cases_struct.jsonl [--top-k 5] [--out PATH]

# 저장된 벡터 순위 목록(--dump-ranks 결과)에 지금 코드의 BM25 목록을 병합
... --bm25-only ... --fuse-with data/eval/rag-....jsonl
```

**구조 지표** (`scripts/eval/chunk_structure_metrics.py`, 순수 함수):

| 지표 | 계산 |
| --- | --- |
| 블록 절단율 | 문서 원문의 펜스 코드 블록과 표(`\|`로 시작하는 줄이 3줄 이상 연속) 중, 길이가 청크 크기(1,500자) 이하인데 공백 정규화 후 어느 한 청크에도 통째로 들어 있지 않은 블록의 비율. 청크 크기를 넘는 블록은 분모에서 빼고 건수만 적는다 |
| 원문 일치율 | 청크 `content`가 원문(앞뒤 공백 제거)의 부분 문자열인 비율과, `원문[char_start:char_end] == content`인 비율 |
| Git 문맥 보유율 | Git 청크의 임베딩 입력에 커밋 해시(전체 또는 short), 커밋 메시지 첫 줄, 그 청크가 담은 패치의 파일 경로가 있는 비율. 파일 경로는 청크가 여러 파일에 걸치면 하나라도 있으면 충족으로 본다 |
| 청크 통계 | 소스별 청크 수, 청크 길이와 문서당 청크 수의 최소·중앙·최대 |

청킹과 임베딩 입력은 따로 흉내 내지 않고 `app/`의 함수를 그대로 부른다(`rag_docset.chunk_corpus`). Git 커밋은 운영과 같은 `git_ingestion.chunk_commit`과 `build_git_embed_inputs`로 청킹하고 임베딩 입력을 만들며, BM25 색인 텍스트는 `rag_docset.bm25_index_text`가 운영 색인과 같은 규칙(`CHUNK_CONTEXT_BM25`가 켜져 있고 청크 문맥이 있으면 문맥을 앞에 붙임)으로 정한다. 기본 설정에서는 둘 다 청크 `content`다. `CHUNKER_VERSION`과 `CHUNK_CONTEXT_BM25`를 환경 변수로 주면 리포트가 그 조건으로 계산되고, 리포트 첫머리와 메타 파일에 `chunker_version`이 찍힌다.

**현재 코드의 구조 지표** (구조·Git 셋 문서 19건·커밋 20건, 케이스와 무관한 값):

| 지표 | 운영 경로 | `md` 강제 |
| --- | --- | --- |
| 문서 청크 수 | 223 | 250 |
| 코드 블록 절단 | 0/52 (0.0%) | 6/52 (11.5%) |
| 표 절단 | 0/28 (0.0%), 초과 2 | 0/28 (0.0%), 초과 2 |
| 문서 청크의 원문 일치(부분 문자열 / 오프셋) | 8/223 (3.6%) | 8/250 (3.2%) |
| Git 청크의 원문 일치 | 71/71 (100%) | 71/71 (100%) |
| Git 청크의 해시·메시지 첫 줄 보유 | 20/71 (28.2%) | 같음 |
| Git 청크의 파일 경로 보유 | 63/71 (88.7%) | 같음 |
| 문서 청크 길이 최소 / 중앙 / 최대 | 83 / 437 / 1,500 | - |
| Git 청크 길이 최소 / 중앙 / 최대 | 130 / 800 / 800 | 같음 |

읽는 법:

- 운영 경로는 manifest의 문서 타입(`SPEC`, `DESIGN` 등)을 그대로 넘기므로 문서가 마크다운 분할기가 아니라 일반 텍스트 분할기를 탄다. 헤더 경계로 나누지 않는 대신 코드 블록이 잘리지 않는다. `md`를 강제하면 코드 블록 안의 `#` 주석 줄을 헤더로 보고 나눠 6건이 잘린다(long 4건, xlong 2건).
- 문서 청크의 원문 일치율이 3.6%인 것은 작은 세그먼트를 합칠 때 원문의 빈 줄(`"\n\n"`) 대신 `"\n"` 하나로 잇기 때문이다. 내용은 같지만 `content`가 원문의 부분 문자열이 아니게 되고, 기록된 오프셋으로 원문을 잘라도 `content`와 다르다. 오프셋으로 원문 위치를 가리키는 기능(인용 위치 표시 등)을 만들려면 먼저 고쳐야 한다.
- Git 커밋은 800자씩 잘리고 커밋 해시와 메시지는 첫 청크에만 있다. 나머지 51개 청크(71.8%)는 임베딩 입력에 어느 커밋의 것인지에 대한 정보가 없다. 파일 경로가 없는 8개 청크는 청크 전체가 한 파일의 패치 중간에 들어가 `File:` 줄이 없는 경우다.

**BM25 단독 평가** (`scripts/eval/rag_bm25_eval.py`):

- 코퍼스를 운영과 같은 순서(문서 → 커밋)로 청킹하고 `tokenize_for_bm25`와 `BM25Okapi`로 색인해 질문마다 상위 `top_k` 청크를 뽑는다. 토큰이 없는 청크 제외, 점수 내림차순, 동점은 색인 순서, 점수 0 이하 제외까지 `BM25IndexManager`와 같다.
- 레코드 형식은 `--live`와 같고 `similarity`에 BM25 점수가 들어간다. `mode`는 `bm25_only`다. 결과는 `data/eval/rag-bm25-<ts>.jsonl`과 메타 파일(`mode`, `corpus_chunks`, `include_holdout`)로 저장되고 같은 리포트가 출력된다.
- 접근 제어가 없는 셋 전용이다. manifest나 케이스에 task·restricted 제한이 있으면 오류로 끝난다(기존 40·80 셋에는 쓰지 않는다).
- 무료라 반복해서 돌리게 되므로 홀드아웃 케이스는 기본으로 계산하지도 저장하지도 않는다. `--include-holdout`을 줄 때만 포함한다.
- `--fuse-with <캐시>`: `--dump-ranks`로 저장한 벡터 순위 목록에 지금 코드의 BM25 목록을 끼워 `rag_pool_sim.fuse`로 병합한다(`mode`는 `bm25_fused`). BM25 쪽만 바뀌는 변경(토큰화 등)을 임베딩 없이 하이브리드 결과로 볼 수 있다. 청크는 `doc_key`와 `chunk_index`로 맞추며, 캐시의 청크 수가 지금 코퍼스와 다르거나 없는 청크가 있으면 청커 버전이 다르다는 오류로 끝난다. 청커를 바꾼 뒤에는 벡터 순위를 다시 수집해야 한다.

운영 경로와의 일치는 테스트로 고정했다. 구조·Git 셋 전 케이스에서 BM25 단독 순위 상위 60개가 운영 색인(`BM25IndexManager`)의 순위와 같고, `--fuse-with` 결과가 같은 실행의 실제 검색 결과와 같다(임베딩은 가짜 벡터).

**BM25 단독 기준 수치** (2026-12-14, 동결된 216건 중 tune 147건, 운영 경로, `top_k` 5, 코퍼스 294청크, `dataset_sha256` `1b08ea63…3909db`):

| 구분 | n | 문서 recall@5 | 청크 recall@5 | 청크 MRR | 청크 hit@1 |
| --- | --- | --- | --- | --- | --- |
| overall | 147 | 96.6% | 70.7% | 0.560 | 46.9% |
| code_block | 27 | 100.0% | 70.4% | 0.656 | 63.0% |
| git_commit | 33 | 84.8% | 27.3% | 0.179 | 12.1% |
| long_doc_section | 45 | 100.0% | 84.4% | 0.541 | 37.8% |
| plain_text | 12 | 100.0% | 100.0% | 1.000 | 100.0% |
| table_lookup | 30 | 100.0% | 86.7% | 0.744 | 63.3% |

| 질문 유형 | n | 청크 recall@5 | 청크 MRR | 청크 hit@1 |
| --- | --- | --- | --- | --- |
| 씨앗 | 49 | 73.5% | 0.571 | 46.9% |
| 증강: 구어체 | 32 | 78.1% | 0.597 | 50.0% |
| 증강: 키워드 나열 | 32 | 71.9% | 0.599 | 50.0% |
| 증강: 동의어 치환 | 34 | 58.8% | 0.472 | 41.2% |

| 문서 그룹 | n | 청크 recall@5 | 청크 MRR | 청크 hit@1 |
| --- | --- | --- | --- | --- |
| mid | 18 | 100.0% | 1.000 | 100.0% |
| long | 60 | 83.3% | 0.619 | 48.3% |
| xlong | 24 | 62.5% | 0.385 | 25.0% |
| txt | 12 | 100.0% | 1.000 | 100.0% |
| git | 33 | 27.3% | 0.179 | 12.1% |

읽는 법:

- 이 수치는 임베딩 없이 낱말 일치만으로 잰 값이라 운영(하이브리드) 품질이 아니다. 청커나 BM25 토큰화를 고친 뒤 같은 명령으로 다시 재서 방향을 보는 용도다. 홀드아웃 69건은 포함하지 않았다.
- 정답 문서는 거의 찾지만(96.6%) 정답 문구가 든 청크까지 가는 비율은 70.7%다. 차이는 Git 커밋(84.8% → 27.3%)과 xlong 문서(62.5%)에서 난다.
- Git 질문 33건 중 정답 커밋을 가져온 것은 28건이고, 그중 19건은 정답 문구가 든 청크를 가져오지 못했다. 그 19건 모두 커밋의 첫 청크(해시·메시지가 든 청크)는 가져왔고, 28건 중 27건에서 정답 커밋의 청크 가운데 순위가 가장 높은 것이 첫 청크였다. 질문은 패치에만 있는 내용을 묻는데 질문의 낱말은 메시지 청크에 더 많이 걸린다는 뜻이다. 위 구조 지표의 "해시·메시지 첫 줄 보유 28.2%"와 같은 문제를 검색 쪽에서 본 것이다.
- 동의어 치환 질문이 가장 낮다(58.8%). 낱말을 바꾼 질문이니 낱말 일치 검색에서 낮은 것이 예상한 방향이다. 다만 유형별 표본이 32~34건이라 1건이 약 3%p다.
- 씨앗 49건의 값은 증강을 넣기 전에 씨앗만으로 잰 값과 같다(73.5%, 0.571, 46.9%).
- 카테고리 표와 문서 그룹 표는 리포트 출력 그대로이고, 질문 유형 표와 Git 건수는 결과 jsonl의 `retrieved`(순위, `chunk_index`, `substring_hit`)와 케이스의 `note`로 따로 센 값이다.

### 문서 청킹 v2 (R-7.1, API 없는 측정)

`CHUNKER_VERSION=v2`이면 문서도 새 방식으로 나눈다. 기본값 `v1`의 출력은 바뀌지 않는다(두 문서 셋의 `v1` 청크를 해시로 고정).

- **포맷 판별** (`app/core/rag/format_detect.py`): 호출부가 준 포맷 이름(`md`, `python`, `sql`, `text` 등), 파일 확장자, 내용(헤더 2개 이상, 펜스 코드 블록, 표 구분선) 순으로 정한다. 백엔드의 문서 분류(`SPEC`, `DESIGN` 등 대문자)는 포맷으로 보지 않는다.
- **마크다운** (`app/core/rag/md_chunker.py`): 헤더 섹션 단위로 나누고 코드 블록과 표 안에서는 자르지 않는다. 크기(1,500자)의 20%보다 작은 섹션은 다음 형제 섹션이나 첫 하위 섹션과 합친다. 크기를 넘는 코드 블록은 빈 줄이나 줄 경계에서, 표는 행 경계에서, 문단은 문장 경계에서 자른다.
- **일반 텍스트**: 나누는 기준은 `v1`과 같고, 청크가 원문의 연속 구간이 되게 한 것만 다르다.
- 모든 청크는 `content == 원문[char_start:char_end]`이다. 메타데이터에 `chunker_version`, `format`, `section_path`, `section_titles`, `block_types`를 남긴다.
- 문서 인덱싱과 평가 스크립트는 같은 진입 함수 `chunk_for_ingestion`을 부른다. 인덱싱 지표에 `chunker_version`, `detected_format`이 추가된다.
- 임베딩 입력은 이 단계에서 바꾸지 않았다(청크 원문 그대로).

#### 구조 지표 (구조·Git 셋, 문서 19건)

| 지표 | `v1` | `v2` |
| --- | --- | --- |
| 문서 청크 수 | 223 | 368 (markdown 360, text 8) |
| 청크 길이 최소 / 중앙 / 최대 | 83 / 437 / 1500 | 47 / 406 / 1500 |
| 문서당 청크 수 중앙 | 2 | 10 |
| 코드 블록 절단 | 0/52 | 0/52 |
| 표 절단 | 0/28 (크기 초과 2) | 0/28 (크기 초과 2) |
| 원문 일치 (부분 문자열, 오프셋) | 8/223 (3.6%) | 368/368 (100%) |
| 정답 문구 보존율 | 216/216 | 216/216 |
| 임베딩 입력 글자 수 (문서) | 149,027 | 149,366 (+0.2%) |

기존 40건 셋은 문서 청크가 60개에서 119개가 된다(임베딩 입력 글자 수 36,033 → 36,159).

#### BM25 단독 (tune 147건, `top_k` 5, Git 청킹 `v2` + `CHUNK_CONTEXT_BM25=true`)

문서 청킹만 다른 두 조건이다. 문서 `v1` 쪽은 문서 청커를 바꾸기 전 코드로 잰 값이다.

| 구분 | n | 문서 `v1`: 청크 recall@5 / MRR / hit@1 | 문서 `v2`: 청크 recall@5 / MRR / hit@1 |
| --- | --- | --- | --- |
| overall | 147 | 83.7% / 0.610 / 46.9% | 84.4% / 0.616 / 48.3% |
| code_block | 27 | 74.1% / 0.665 / 63.0% | 85.2% / 0.660 / 55.6% |
| git_commit | 33 | 81.8% / 0.416 / 18.2% | 78.8% / 0.409 / 18.2% |
| long_doc_section | 45 | 84.4% / 0.526 / 33.3% | 84.4% / 0.566 / 40.0% |
| plain_text | 12 | 100.0% / 1.000 / 100.0% | 100.0% / 0.958 / 91.7% |
| table_lookup | 30 | 86.7% / 0.744 / 63.3% | 83.3% / 0.744 / 70.0% |

#### 읽는 법

- 구조 쪽 채택 기준(블록 절단 0, 문서 원문 일치 100%, 보존율 유지)은 충족한다. 원문 일치율이 3.6%에서 100%가 된 것은 작은 조각을 합칠 때 줄바꿈으로 다시 잇지 않고 원문 구간을 그대로 쓰기 때문이다.
- BM25 단독 수치는 전체로 1건 차이(83.7% → 84.4%)라 변화가 없다고 본다. 카테고리별로는 1~3건씩 오르내린다(code_block recall +3건, hit@1 −2건, long_doc_section hit@1 +3건, table_lookup recall −1건, plain_text hit@1 −1건). git_commit의 −1건은 문서 청크 수가 바뀌어 BM25 통계가 달라진 영향이다.
- 청크 수가 65% 늘지만 임베딩 입력 글자 수는 거의 같다. 섹션마다 한 청크가 되면서 청크가 짧아진 결과다.
- 처음 구현은 "헤더와 소개 한 줄"만 든 청크를 따로 만들어 문서 청크가 390개였다. 본문이 짧은 상위 섹션을 첫 하위 섹션과 합치게 고쳐 368개가 됐다. 구조를 보고 정한 규칙이며, 그 뒤로는 검색 수치를 보고 규칙을 고치지 않았다.
- 검색 효과(하이브리드 청크 recall@5)는 임베딩 측정으로 확인한다. 기본값은 `v1`로 둔다.

### 문서 규칙 문맥 (R-7.3, API 없는 측정)

`CHUNK_CONTEXT_MODE=rule`이면 문서 청크의 임베딩 입력 앞에 `문서 제목 > 섹션 경로`를 붙인다. LLM 호출이 없다. 저장되는 `content`는 원문 그대로이고 문맥은 `chunk_metadata.context`에 남는다(`context_kind: "rule"`).

- 설정 `CHUNK_CONTEXT_MODE`는 `off` / `llm` / `rule`이다. 비워 두면 기존 `CHUNK_CONTEXT_ENABLED`를 따른다(`true`면 `llm`). 기본은 꺼짐이다.
- 섹션 경로는 문서 청킹 `v2`의 메타데이터라 `CHUNKER_VERSION=v2`와 함께 쓴다. `v1`이면 문서 제목만 붙는다.
- 청크가 자기 헤더로 시작하면 그 헤더는 문맥에서 뺀다. 표가 여러 청크로 나뉘면 이어지는 조각에 표 헤더 행을 붙인다. 문맥은 300자를 넘지 않는다.
- BM25에는 `CHUNK_CONTEXT_BM25=true`일 때만 문맥이 들어간다(기존 동작).

#### 구조 지표 (구조·Git 셋, 문서 청킹 `v2`, 문서 청크 368개)

| 지표 | 문맥 없음 | 규칙 문맥 |
| --- | --- | --- |
| 임베딩 입력에 문서 제목이 있는 청크 | 17 (4.6%) | 368 (100%) |
| 임베딩 입력에 섹션 경로가 모두 있는 청크 (경로가 있는 360개 중) | 15 (4.2%) | 360 (100%) |
| 임베딩 입력 글자 수 (문서) | 149,366 | 161,534 (+8.1%) |
| 정답 문구 보존율 | 216/216 | 216/216 |

#### BM25 단독 (tune 147건, `top_k` 5, 문서·Git 청킹 `v2`, `CHUNK_CONTEXT_BM25=true`)

| 구분 | n | 문맥 없음: 청크 recall@5 / MRR / hit@1 | 규칙 문맥: 청크 recall@5 / MRR / hit@1 |
| --- | --- | --- | --- |
| overall | 147 | 84.4% / 0.616 / 48.3% | 89.8% / 0.719 / 60.5% |
| code_block | 27 | 85.2% / 0.660 / 55.6% | 81.5% / 0.668 / 55.6% |
| git_commit | 33 | 78.8% / 0.409 / 18.2% | 78.8% / 0.451 / 24.2% |
| long_doc_section | 45 | 84.4% / 0.566 / 40.0% | 100.0% / 0.820 / 71.1% |
| plain_text | 12 | 100.0% / 0.958 / 91.7% | 100.0% / 0.958 / 91.7% |
| table_lookup | 30 | 83.3% / 0.744 / 70.0% | 90.0% / 0.814 / 76.7% |

`CHUNK_CONTEXT_BM25`를 끄면 BM25 텍스트가 원문이라 문서 카테고리 수치는 "문맥 없음"과 같다.

효과가 어디서 나오는지 보려고 케이스를 출제 의도로 나눴다. "헤더 단서 계열"은 대상 이름이 헤더에만 있도록 만든 시드 14건과 그 바꿔 쓴 질문이다.

| 케이스 묶음 | n | 상위 5 적중: 없음 → 규칙 | 1위 적중: 없음 → 규칙 |
| --- | --- | --- | --- |
| 헤더 단서 계열 | 42 | 35 → 42 | 17 → 31 |
| 그 외 문서 케이스 | 72 | 63 → 64 | 48 → 50 |
| Git 케이스 | 33 | 26 → 26 | 6 → 8 |

#### 읽는 법

- BM25 단독에서는 채택 기준(long_doc_section 2건 이상 또는 전체 +3%p, 임베딩 입력 +20% 이내)을 넘는다. long_doc_section이 38건에서 45건으로, 전체가 +5.4%p다.
- 다만 이득의 대부분은 헤더 단서 계열 42건에서 나온다. 이 셋은 그 유형이 튜닝셋의 29%를 차지하도록 만들어져 있어, 실제 문서에서의 효과는 이보다 작을 수 있다. 그 외 문서 케이스는 상위 5 적중 +1건, 1위 적중 +2건이다.
- 케이스 단위로는 32건이 오르고 7건이 내려갔다. 내려간 것 중 3건(s029, s029-p2, s071)은 상위 5개 밖으로 나갔다. 모든 청크에 문서 제목이 붙으면서 같은 문서의 다른 청크가 위로 올라온 경우다.
- 기존 40건 셋은 접근 제어가 있어 BM25 단독 모드로 잴 수 없다. 기존 셋에서 내려가지 않는지와 하이브리드 수치는 임베딩 측정으로 확인한다. 기본값은 꺼짐으로 둔다.

### Git 청킹 v2 (R-7.2, API 없는 측정)

`CHUNKER_VERSION=v2`로 켠다. 기본값은 `v1`이고, `v1`에서는 청크가 한 글자도 바뀌지 않는다(구조·Git 셋 커밋 20건의 `v1` 출력을 해시로 고정한 테스트가 있다). 지금 `v2`가 바꾸는 것은 Git 커밋뿐이고 문서 청킹은 그대로다.

| 항목 | `v1` | `v2` |
| --- | --- | --- |
| 분할 | 커밋 텍스트 전체를 800자씩, 100자 겹침 | 머리말·메시지 청크 1개 + 파일 블록 단위. 겹침 없음 |
| 작은 파일 블록(160자 미만) | - | 다음 파일 블록과 합친다(합쳐서 800자 이하일 때) |
| 800자를 넘는 파일 블록 | - | hunk(`@@`) 경계에서 나누고, hunk 하나가 800자를 넘으면 줄 경계에서 나눈다 |
| 임베딩 입력 | `content` | 첫 청크는 `content`, 나머지는 `commit {short_hash}: {메시지 첫 줄}` + (청크가 `File:` 줄로 시작하지 않으면 `File: {경로}`) + 빈 줄 + `content` |
| 저장 | `content` | `content`는 원문 그대로, 접두는 `chunk_metadata.context`(`context_kind: "rule"`) |
| 메타데이터 | `chunk_index`, 오프셋 | + `chunker_version`, `file_paths`, `change_types`, `hunk_index`, `part` |

- 접두는 문서의 청크 문맥과 같은 키(`context`)에 저장하므로 `CHUNK_CONTEXT_BM25=true`면 BM25 색인에도 들어간다.
- `changed_files` 없이 `diff` 문자열만 온 커밋은 `v1` 분할을 그대로 쓰고 커밋 접두만 붙인다. 파일 블록 위치를 확인하지 못한 커밋은 `v1` 청크로 인덱싱한다.
- 메시지 첫 줄은 200자까지만 접두에 넣는다. `author_email`은 접두에 넣지 않는다.
- `GIT_CHUNK_CONTEXT_BODY=true`(기본 `false`)면 접두의 첫 줄과 `File:` 줄 사이에 커밋 메시지 본문을 넣는다. 본문은 첫 줄 이후의 줄을 각각 다듬어 빈 줄을 버리고 공백 하나로 이어 붙인 값이며 400자까지만 넣는다. 본문이 없으면 접두는 기본과 같고, 첫 청크(머리말·메시지)와 `content`는 바뀌지 않는다. 실행 조건은 레코드와 `.meta.json`의 `git_chunk_context_body`에 남는다.
- 이미 인덱싱된 커밋은 건너뛰므로 `v1` 청크로 남는다. `chunk_metadata.chunker_version`이 없는 Git 청크가 재인덱싱 대상이다.

**구조 지표** (구조·Git 셋 커밋 20건):

| 지표 | `v1` | `v2` |
| --- | --- | --- |
| Git 청크 수 | 71 | 102 |
| 원문 일치(부분 문자열 / 오프셋) | 71/71 (100%) | 102/102 (100%) |
| 해시·메시지 첫 줄 보유 | 20/71 (28.2%) | 102/102 (100%) |
| 파일 경로 보유 | 63/71 (88.7%) | 82/82 (100%) |
| 청크 길이 최소 / 중앙 / 최대 | 130 / 800 / 800 | 162 / 393 / 800 |
| 임베딩 입력 글자 수 합계 | 49,921 | 49,076 (-1.7%) |
| 정답 문구 보존율 (216건) | 100% | 100% |

청크는 31개 늘었지만 겹침이 없어져 임베딩 입력은 늘지 않는다. 문서 청크 223개의 지표는 `v1`과 같다.

**BM25 단독** (2026-12-16, tune 147건, `top_k` 5, 임베딩 없음):

| 조건 | 코퍼스 청크 | Git 문서 recall@5 | Git 청크 recall@5 | Git 청크 MRR | Git 청크 hit@1 | 정답 청크 BM25 점수 0 (Git 33건) |
| --- | --- | --- | --- | --- | --- | --- |
| `v1` | 294 | 84.8% | 27.3% | 0.179 | 12.1% | 21 |
| `v2`, 접두는 임베딩에만 | 325 | 93.9% | 18.2% | 0.136 | 9.1% | 22 |
| `v2` + `CHUNK_CONTEXT_BM25=true` | 325 | 90.9% | 81.8% | 0.416 | 18.2% | 1 |

| 조건 | overall 청크 recall@5 / MRR / hit@1 | code_block | long_doc_section | plain_text | table_lookup |
| --- | --- | --- | --- | --- | --- |
| `v1` | 70.7% / 0.560 / 46.9% | 70.4% / 0.656 / 63.0% | 84.4% / 0.541 / 37.8% | 100% / 1.000 / 100% | 86.7% / 0.744 / 63.3% |
| `v2`, 접두는 임베딩에만 | 69.4% / 0.546 / 44.9% | 74.1% / 0.665 / 63.0% | 84.4% / 0.522 / 33.3% | 100% / 1.000 / 100% | 86.7% / 0.744 / 63.3% |
| `v2` + `CHUNK_CONTEXT_BM25=true` | 83.7% / 0.610 / 46.9% | 74.1% / 0.665 / 63.0% | 84.4% / 0.526 / 33.3% | 100% / 1.000 / 100% | 86.7% / 0.744 / 63.3% |

읽는 법:

- 접두를 임베딩에만 넣으면 BM25 쪽은 오히려 나빠진다(Git 청크 recall@5 27.3% → 18.2%). `v1`에서는 첫 청크에 메시지와 패치 앞부분이 함께 들어가 있어 맞던 질문이, `v2`에서는 메시지 청크와 패치 청크로 갈리기 때문이다. 정답 청크의 BM25 점수가 0인 질문은 21건에서 22건으로 그대로다.
- 접두를 BM25 색인에도 넣으면 점수 0인 질문이 1건으로 줄고 Git 청크 recall@5가 81.8%(27/33)가 된다. Git 33건 중 정답 청크 순위가 오른 것이 19건, 내린 것이 2건이다(s060과 그 증강 1건. `v1`에서는 정답 줄이 첫 청크에 들어 있었다).
- 따라서 `v2`는 `CHUNK_CONTEXT_BM25=true`와 함께 켜야 한다. 이 설정의 기본값은 아직 `false`이고, 전환은 임베딩을 포함한 측정 결과를 본 뒤에 정한다.
- Git 청크 hit@1은 18.2%에 머문다. 낱말 일치만으로는 여전히 커밋의 메시지 청크가 패치 청크보다 먼저 나온다. 순위는 벡터 검색을 합친 측정에서 봐야 한다.
- 문서 카테고리 수치가 조금 움직인 것은 문서 청킹이 바뀌어서가 아니다. BM25의 낱말 희소도와 평균 길이가 코퍼스 전체로 계산되는데 Git 청크가 71개에서 102개로 늘고 짧아져 문서 청크 점수가 함께 변했다. 정답 청크 순위가 바뀐 문서 질문은 7건이다. 5건은 한 칸씩 올랐고(그중 1건은 5위 밖에서 5위로 들어와 code_block 청크 recall@5가 +3.7%p), 2건은 1위에서 2위로 내려갔다(long_doc_section hit@1 -4.4%p).
- 이 표는 낱말 일치만 본 값이다. 임베딩을 포함한 측정(구조·Git 셋 튜닝, `--dump-ranks 60`)과 채택 판단은 임베딩 키가 준비된 뒤에 한다.

### 한국어 BM25 토큰화 비교 (R-7.4, API 없는 측정)

BM25 토큰화를 바꾸면 낱말 일치 검색이 나아지는지 네 가지를 비교했다. 설정 `BM25_TOKENIZER`로 고르며 기본값 `current`는 기존 동작 그대로다(`app/core/rag/tokenizer.py`). 색인과 질의는 항상 같은 토큰화를 쓰고, 설정이 바뀌면 캐시된 색인을 다시 만든다.

| 이름 | 내용 | 의존성 |
| --- | --- | --- |
| `current` | 한글·영숫자 연속을 토큰으로 쓰고, 4자 이상 한글 토큰에 글자 bigram을 더한다 | 없음 |
| `bigram_all` | `current`와 같되 2자 이상 한글 토큰 전부에 bigram을 더한다 | 없음 |
| `josa_strip` | `current`에 더해, 고정 목록의 조사로 끝나는 한글 토큰에서 조사를 뗀 형태(2자 이상)를 더한다 | 없음 |
| `kiwi` | 형태소 분석기로 명사·어근·접두사만 뽑는다. 영숫자는 정규식으로 따로 뽑아 `retry_backoff_seconds` 같은 식별자를 통째로 둔다 | `kiwipiepy`(선택). 없으면 경고를 한 번 남기고 `current`로 동작한다 |

후보와 정의는 결과를 보기 전에 정했고, 결과를 본 뒤 조사 목록이나 품사 집합을 고치지 않았다.

```bash
PYTHONPATH=. python3 scripts/eval/rag_eval.py --bm25-only --tokenizer kiwi --manifest ... --cases ...
PYTHONPATH=. python3 scripts/eval/rag_eval.py --tokenizer-bench --manifest ... --cases ...
```

`--tokenizer`는 `--bm25-only`(`--fuse-with` 포함)에서 설정 대신 쓸 토큰화를 지정한다. 레코드와 메타에 `bm25_tokenizer`가 남는다. `--tokenizer-bench`는 청크 1,000개(코퍼스 청크를 반복), 질의 100개로 색인 구축 시간과 질의 토큰화 시간을 잰다.

#### BM25 단독 결과 (tune 147건, `top_k` 5, 청크 recall@5 / 청크 MRR / 청크 hit@1)

Git 청킹 기본(`v1`):

| 구분 | n | `current` | `bigram_all` | `josa_strip` | `kiwi` |
| --- | --- | --- | --- | --- | --- |
| overall | 147 | 70.7% / 0.560 / 46.9% | 73.5% / 0.580 / 46.3% | 73.5% / 0.555 / 43.5% | 79.6% / 0.629 / 51.0% |
| code_block | 27 | 70.4% / 0.656 / 63.0% | 85.2% / 0.637 / 48.1% | 81.5% / 0.551 / 40.7% | 96.3% / 0.759 / 66.7% |
| git_commit | 33 | 27.3% / 0.179 / 12.1% | 24.2% / 0.189 / 15.2% | 27.3% / 0.175 / 12.1% | 27.3% / 0.258 / 24.2% |
| long_doc_section | 45 | 84.4% / 0.541 / 37.8% | 82.2% / 0.583 / 40.0% | 86.7% / 0.580 / 37.8% | 93.3% / 0.651 / 42.2% |
| plain_text | 12 | 100.0% / 1.000 / 100.0% | 100.0% / 1.000 / 100.0% | 100.0% / 1.000 / 100.0% | 100.0% / 0.917 / 83.3% |
| table_lookup | 30 | 86.7% / 0.744 / 63.3% | 93.3% / 0.786 / 66.7% | 86.7% / 0.758 / 66.7% | 93.3% / 0.771 / 66.7% |

`CHUNKER_VERSION=v2`(문서·Git 청킹 `v2`) + `CHUNK_CONTEXT_BM25=true`:

| 구분 | n | `current` | `bigram_all` | `josa_strip` | `kiwi` |
| --- | --- | --- | --- | --- | --- |
| overall | 147 | 84.4% / 0.616 / 48.3% | 85.0% / 0.667 / 55.1% | 82.3% / 0.610 / 46.3% | 88.4% / 0.670 / 52.4% |
| code_block | 27 | 85.2% / 0.660 / 55.6% | 81.5% / 0.574 / 40.7% | 74.1% / 0.520 / 37.0% | 96.3% / 0.669 / 48.1% |
| git_commit | 33 | 78.8% / 0.409 / 18.2% | 72.7% / 0.439 / 24.2% | 69.7% / 0.379 / 15.2% | 72.7% / 0.391 / 15.2% |
| long_doc_section | 45 | 84.4% / 0.566 / 40.0% | 88.9% / 0.699 / 60.0% | 88.9% / 0.614 / 42.2% | 95.6% / 0.771 / 66.7% |
| plain_text | 12 | 100.0% / 0.958 / 91.7% | 100.0% / 1.000 / 100.0% | 100.0% / 1.000 / 100.0% | 100.0% / 0.917 / 83.3% |
| table_lookup | 30 | 83.3% / 0.744 / 70.0% | 90.0% / 0.819 / 76.7% | 86.7% / 0.782 / 73.3% | 83.3% / 0.725 / 63.3% |

위 조건에 `CHUNK_CONTEXT_MODE=rule`(문서 규칙 문맥)을 더한 경우:

| 구분 | n | `current` | `bigram_all` | `josa_strip` | `kiwi` |
| --- | --- | --- | --- | --- | --- |
| overall | 147 | 89.8% / 0.719 / 60.5% | 92.5% / 0.762 / 65.3% | 86.4% / 0.685 / 54.4% | 90.5% / 0.754 / 63.9% |
| code_block | 27 | 81.5% / 0.668 / 55.6% | 96.3% / 0.701 / 51.9% | 77.8% / 0.538 / 33.3% | 96.3% / 0.738 / 59.3% |
| git_commit | 33 | 78.8% / 0.451 / 24.2% | 72.7% / 0.442 / 24.2% | 69.7% / 0.381 / 15.2% | 72.7% / 0.400 / 15.2% |
| long_doc_section | 45 | 100.0% / 0.820 / 71.1% | 97.8% / 0.883 / 82.2% | 97.8% / 0.833 / 71.1% | 100.0% / 0.944 / 88.9% |
| plain_text | 12 | 100.0% / 0.958 / 91.7% | 100.0% / 0.958 / 91.7% | 100.0% / 0.917 / 83.3% | 100.0% / 0.875 / 75.0% |
| table_lookup | 30 | 90.0% / 0.814 / 76.7% | 100.0% / 0.908 / 86.7% | 90.0% / 0.834 / 80.0% | 86.7% / 0.825 / 80.0% |

`v2` 두 표는 문서 청킹 `v2`와 문서 규칙 문맥이 들어간 코드에서 잰 값이다. 그 전(문서 청킹 `v1` + Git 청킹 `v2`)에 쟀을 때 overall 청크 recall@5는 `current` 83.7%, `kiwi` 91.2%였다.

#### 속도 (청크 1,000개, 질의 100개)

| 토큰화 | 색인 구축(s) | `current` 대비 | 질의 토큰화 평균(ms) | 질의 토큰화 p95(ms) |
| --- | --- | --- | --- | --- |
| `current` | 0.062 | 1.0배 | 0.003 | 0.005 |
| `bigram_all` | 0.097 | 1.6배 | 0.005 | 0.008 |
| `josa_strip` | 0.155 | 2.5배 | 0.011 | 0.016 |
| `kiwi` | 2.752 | 44.1배 | 0.265 | 0.465 |

`kiwi`는 첫 호출에서 모델을 불러오는 데 약 1초가 더 든다.

`kiwi`는 색인용 토큰을 프로세스 안에 저장해 재사용한다(`tokenize_for_index`, 키는 토크나이저 이름과 텍스트 해시, 최대 50,000개). 같은 청크 1,000개로 색인을 다시 만들면 0.012초다. 빠른 토큰화 세 가지는 저장하지 않는다.

#### 읽는 법

- 채택 기준 1(BM25 단독 청크 recall@5가 `current`보다 5%p 이상 높음)을 넘은 것은 기본 청킹(`v1`)의 `kiwi`뿐이다(+8.9%p). 청킹 `v2`에서는 `kiwi`가 +4.0%p, 규칙 문맥까지 켜면 +0.7%p로 기준에 못 미친다. 청킹과 문맥을 켠 조건일수록 `kiwi`와 `current`의 차이가 작다.
- `bigram_all`은 세 조건에서 +2.8%p, +0.6%p, +2.7%p이고, 규칙 문맥 조건에서는 네 가지 중 가장 높다(92.5%). `josa_strip`은 +2.8%p, -2.1%p, -3.4%p로 청킹 `v2`에서는 `current`보다 낮다.
- `kiwi`는 케이스 단위로 `v1` 조건에서 36건의 정답 청크 순위가 오르고 11건이 내려갔다. 내려간 11건 중 9건은 한 칸 밀렸고, 1건(s014-p1)은 2위에서 5위가 됐고, 1건(s061-p1)은 5위에서 상위 5개 밖으로 나갔다.
- 청킹 `v2` 조건에서는 42건이 오르고 24건이 내려갔다(규칙 문맥 조건 30건, 16건). 두 조건 모두 같은 7건이 상위 5개 밖으로 나갔다. git_commit 4건(s051-p2, s058과 바꿔 쓴 질문 2건)과 table_lookup 3건(s063과 바꿔 쓴 질문 2건)이고, s063과 s063-p2는 1위에서 밖으로 나갔다. 그래서 git_commit의 청크 recall@5는 `current` 78.8%보다 낮은 72.7%다. 원인은 케이스 단위로 확인하지 않았다.
- plain_text는 세 조건 모두 `kiwi`의 1위 적중이 `current`보다 낮다(83.3% / 83.3% / 75.0%, `current`는 100% / 91.7% / 91.7%).
- 조사 떼기는 효과가 작다. 기본 청킹에서 code_block은 청크 recall@5가 70.4%에서 81.5%로 올랐지만 1위 적중은 63.0%에서 40.7%로 내려갔다. 원인은 케이스 단위로 확인하지 않았다.
- `kiwi`의 색인 구축은 `current`의 44배로, 기준 3(3배 이내)을 넘는다. 질의 토큰화는 p95 0.5ms로 기준(20ms) 안이다. BM25 색인은 캐시가 만료될 때마다 워크스페이스의 모든 청크를 다시 토큰화하므로 이 비용이 반복된다. 토큰 재사용을 넣은 뒤에는 재구축이 0.012초로 줄어, 44배 비용은 프로세스가 뜬 뒤 워크스페이스별 첫 구축과 새로 들어오거나 바뀐 청크에만 든다. 첫 구축 시간 자체는 그대로라 기준 3을 글자 그대로는 넘지 못한다.
- 여기까지는 BM25 단독 수치다. 채택 기준 2(하이브리드 청크 recall@5가 낮아지지 않고 기존 40·80 셋에 하락 없음)는 임베딩 측정으로 확인한다. 청킹 `v2` 조건에서는 기준 1을 넘는 후보가 없으므로 기본값은 `current`로 둔다.

### 트러블슈팅: 긴 문서 보강 1차 구성

**증상.** 긴 문서 3건을 처음 만들었을 때(19,620~20,297자, 반복 섹션 15~20개) 요건 테스트와 보존율은 전부 통과했다. 그런데 청킹 결과를 확인하니 섹션 질문 6건 모두 정답 청크 안에 상위 `##` 제목이 같이 들어 있었다(6/6). 이 문서들은 "대상 이름이 제목에만 있고 정답은 다른 청크에 있는 경우"를 재려고 만든 것인데, 그 경우가 한 건도 만들어지지 않았다.

**원인.**

1. **요건 누락.** "반복 섹션 하나가 한 청크보다 길다"는 요건이 없었다. 1차 구성의 섹션은 720~950자(중앙값)였고, 글자 수와 헤더 수 요건을 섹션 수를 늘리는 쪽으로 채웠다.
2. **청커 동작에 대한 잘못된 가정.** 요건을 정할 때 "문서는 약 1,500자 단위로 잘린다"고 가정했다. 실제 텍스트 경로는 문단 단위다. 300자(청크 크기의 20%) 미만인 문단만 이웃과 합치고, 합친 결과가 1,500자를 넘지 않을 때만 합친다. 1차 문서는 본문 문단이 120~207자(중앙값)여서 거의 전부 합쳐졌고, 청크가 1,376~1,446자(중앙값)가 되어 섹션 하나가 제목째로 한 청크에 들어갔다. 기존 긴 문서 6건도 본문 문단이 전부 300자 미만(중앙값 93~136자)이라 같은 상태였다.
3. **씨앗 규칙이 느슨했다.** "대상 이름이 정답 소절 본문에 없다"만 검사했다. 6건 중 3건은 질문의 내용어가 그 섹션에만 있는 문장을 가리켜서, 대상 이름 없이도 찾을 수 있는 질문이었다.

**왜 문제인가.**

- 보강의 목적은 문서 카테고리의 청크 recall@5를 상한에서 떼는 것이었다. 새 섹션 질문 6건은 기존 16건과 같은 조건(제목과 정답이 한 청크)이라 같은 결과가 나올 가능성이 컸다.
- 이 상태로 증강과 동결을 하면 패러프레이즈 생성, 사람 검수, 기준선 측정이 전부 그 위에 쌓인다. 동결 뒤에는 문서를 고칠 수 없다.
- 요건 테스트가 전부 통과했기 때문에, 청킹 결과를 따로 확인하지 않았다면 측정 뒤에야 알 수 있었다. 테스트는 정해 둔 요건만 검사하고, 요건이 목적을 담고 있는지는 검사하지 않는다.

**조치.**

- 문서 3건을 다시 썼다. 반복 섹션을 10개로 줄이고 섹션당 2,100자 이상, 소제목 5개, 소절 본문 380~480자로 했다.
- 요건과 씨앗 규칙을 테스트에 추가했다: 반복 섹션 2,000자 이상, 섹션 질문의 정답은 상위 제목에서 1,600자 이상 뒤, 정답 문장은 형제 섹션에 같은 틀로 8회 이상, 질문에 정답의 숫자 없음.
- 씨앗 12건은 새 문서의 내용과 구조만 보고 다시 골랐다.

**결과.** 섹션 질문 6건 모두 정답 청크에 상위 제목이 없다(0/6).

**추가로 드러난 것.** 재작성한 문서는 본문 문단이 300자를 넘어서 문단 하나가 청크 하나가 된다. 이때 현재 청커는 헤더 줄(300자 미만)을 **앞 문단의 청크 끝에** 붙인다. 그 결과 정답 청크에는 자기 제목이 없고 다음 섹션의 제목이 들어 있다(6/6). 문단이 짧은 기존 문서에서는 문단들이 1,500자까지 한데 합쳐져 이 동작이 보이지 않았다. 문단 길이에 따라 청킹 결과가 달라진다는 것, 그리고 긴 문단에서는 제목이 엉뚱한 청크에 붙는다는 것은 이번에 처음 확인한 사실이며 헤더 단위 청킹에서 고칠 대상이다.

**해석할 때 주의.**

- 섹션 질문 6건은 현재 청커가 틀리기 쉬운 경우만 모은 것이다. 전체 평균에 섞으면 개선 폭이 과장되므로, 문서 그룹 표에서 `long`(문단이 짧은 문서)과 `xlong`(문단이 긴 문서)을 따로 본다.
- 재작성은 1차 구성의 청킹 결과를 본 뒤에 했다. 새 요건은 청크 경계가 아니라 문서 구조(섹션 길이, 제목과의 거리)로 적었고, 문단 길이 380~480자는 300자 병합 기준을 알기 전에 정한 값이다.
- 실제 워크스페이스 문서가 어느 쪽에 가까운지는 재지 않았다.

## 채택/판정 기준 제안

- single_doc recall@5 >= 90%
- ACL leak = 0 (acl_task, acl_restricted 전체)
- distractor hit@1 >= 75%
- out_of_corpus top similarity는 판정 기준 없이 기록하고, 그라운딩 임계치 검토 시 참고한다.

## 결과

### 1회차 - 실험 환경 기준

모든 수치는 **실험 환경(가상 문서 10건, 질의 30건) 기준**이다.

- 실행일: 2026-10-27
- 원본 파일: `data/eval/rag-20261027-153819.jsonl` (`data/`는 `.gitignore` 대상)
- 임베딩 모델: `gemini-embedding-2` (`v1`)
- 임베딩 task type: 미지정 (현행 embedder 기본값, `EMBEDDING_QUERY_TASK_TYPE` 미설정)
- 명령: `RUN_LIVE_LLM=1 PYTHONPATH=. python3 scripts/eval/rag_eval.py --live --top-k 5`
- 리포트: `PYTHONPATH=. python3 scripts/eval/rag_eval.py --from-cache data/eval/rag-<timestamp>.jsonl`

#### 전체 요약

| 지표 | 목표 (채택/판정 기준) | 실측 | 달성 여부 |
| --- | --- | --- | --- |
| single_doc recall@5 | >= 90% | 100.0% (12/12) | 달성 |
| ACL leak (acl_task + acl_restricted만) | = 0 | 0 | 달성 |
| forbidden 노출 (전체 카테고리, 참고용) | 판정 기준 없음 (distractor는 순위 혼동 참고) | 4 (모두 distractor, 2위) | - |
| distractor hit@1 | >= 75% | 100.0% (4/4) | 달성 |
| out_of_corpus top similarity 최대 | 판정 기준 없음 (그라운딩 임계치 검토 시 참고) | 0.589 | - |

#### 카테고리별

| 카테고리 | n | 채점 n | recall@5 | MRR | hit@1 | ACL leak | forbidden 노출 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single_doc | 12 | 12 | 100.0% | 1.000 | 100.0% | - | 0 |
| cross_doc | 3 | 3 | 100.0% | 1.000 | 100.0% | - | 0 |
| distractor | 4 | 4 | 100.0% | 1.000 | 100.0% | - | 4 |
| acl_task | 5 | 2 | 100.0% | 1.000 | 100.0% | 0 | 0 |
| acl_restricted | 3 | 1 | 100.0% | 1.000 | 100.0% | 0 | 0 |
| out_of_corpus | 3 | 0 | - | - | - | - | 0 |
| overall | 30 | 22 | 100.0% | 1.000 | 100.0% | 0 | 4 |

out_of_corpus top similarity: 평균 0.568 / 최대 0.589

#### 결론

- 판정 기준 3개(single_doc recall@5, ACL leak, distractor hit@1)를 모두 달성했다. 채점 대상 22건 전부 정답 문서가 1위(MRR 1.000).
- distractor 4건은 모두 정답 1위, forbidden 문서 2위였다. 1·2위 유사도 차이는 0.041~0.066으로 크지 않아, 문서가 늘면 순위가 뒤집힐 여지가 있다.
- ACL 필터는 검색 단계에서 접근 불가 문서를 완전히 배제했다(leak 0).
- out_of_corpus 최대 유사도 0.589는 그라운딩 1차 필터 임계치(`GROUNDING_SIMILARITY_THRESHOLD` 0.35)보다 높다. 유사도만으로는 범위 밖 질의를 거를 수 없고 LLM 판정(v2-strict)에 의존한다.

#### 후속

- recall 미달이 없어 리랭커(R-2)·재검색(R-3) 도입 근거는 현재 문서 셋 규모에서는 없다. 문서 셋이 10건으로 작아 천장 효과 가능성이 있으므로, 문서 수를 늘린 2회차에서 distractor 순위 마진을 다시 본다.
- 그라운딩 유사도 임계치 상향 검토 시 out_of_corpus 최대 0.589와 정답 1위 유사도 분포를 함께 비교한다(임계치만 올리면 정답 질의도 탈락할 수 있음).

### 2회차 (문서 40·질의 80) - 실험 환경 기준

리랭커(E3b)·청크 문맥 보강(E3c) 비교용 기준선이다. 판정 기준은 적용하되 목표는 "개선 여지 측정"이다.

- 실행일: 2026-10-28
- 원본 파일: `data/eval/rag-v2-round2.jsonl` (`data/`는 `.gitignore` 대상)
- 임베딩 모델: `gemini-embedding-2` (`v1`), taskType 미지정, 하이브리드(BM25 + 벡터, RRF), top-k 5
- 명령: `RUN_LIVE_LLM=1 PYTHONPATH=. python3 scripts/eval/rag_eval.py --live --top-k 5`

#### 전체 요약

| 지표 | 목표 | 1회차 (문서 10) | 2회차 (문서 40) | 달성 여부 |
| --- | --- | --- | --- | --- |
| single_doc recall@5 | >= 90% | 100.0% | 93.3% (28/30) | 달성 |
| ACL leak | = 0 | 0 | 0 | 달성 |
| distractor hit@1 | >= 75% | 100.0% | 93.3% (14/15) | 달성 |
| overall recall@5 / MRR / hit@1 | 참고 | 100% / 1.000 / 100% | 95.9% / 0.915 / 86.9% (채점 61건) | - |
| 청크 hit@5 (8건) | 참고 | - | 100.0% | - |
| out_of_corpus top similarity 최대 | 참고 | 0.589 | 0.662 (평균 0.578) | - |

#### 카테고리별

| 카테고리 | n | 채점 n | recall@5 | MRR | hit@1 | ACL leak | forbidden 노출 | 청크 hit@5 | 마진 평균/최소 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_doc | 30 | 30 | 93.3% | 0.878 | 83.3% | - | 0 | 100.0% (6) | 0.074/-0.017 |
| cross_doc | 10 | 10 | 95.0% | 1.000 | 100.0% | - | 0 | 100.0% (2) | 0.029/-0.037 |
| distractor | 15 | 15 | 100.0% | 0.967 | 93.3% | - | 13 | - | 0.084/-0.013 |
| acl_task | 10 | 4 | 100.0% | 0.750 | 50.0% | 0 | 0 | - | 0.009/-0.065 |
| acl_restricted | 6 | 2 | 100.0% | 1.000 | 100.0% | 0 | 0 | - | 0.066/0.023 |
| out_of_corpus | 9 | 0 | - | - | - | 0 | 0 | - | 0.071/-0.027 |
| overall | 80 | 61 | 95.9% | 0.915 | 86.9% | 0 | 13 | 100.0% (8) | 0.061/-0.065 |

distractor 마진(정답 1위 14건): 평균 0.091 / 최소 0.042. forbidden이 2위인 8건의 평균 마진 0.083.

#### 틀린 케이스 (9건)

| id | 카테고리 | 기대 | 실제 상위 | 원인 추정 |
| --- | --- | --- | --- | --- |
| r004 | single_doc | notification-api | payment-retry-bank, payment-retry-card, **notification-api**(3위) | 결제 재시도 문서가 알림 관련 문구를 포함 |
| r005 | single_doc | order-schema | architecture-overview, api-style-guide, … (5위 밖) | 긴 문서들이 스키마 용어를 흡수. **유일한 recall 실패** |
| r011 | single_doc | onboarding | onboarding-backend, onboarding-frontend, … (5위 밖) | 온보딩 계열 신규 문서가 원 문서를 밀어냄 |
| r013 | cross_doc | notification-api + order-schema | notification-api만 (order-schema 없음) | r005와 같은 원인 |
| r020 | acl_task | settlement-design | settlement-monthly, **settlement-design**(2위) | 정산 계열 확장 |
| r035 | single_doc | payment-api | payment-retry-card, **payment-api**(2위) | 결제 계열 |
| r044 | single_doc | architecture-overview | search-api, **architecture-overview**(2위) | 검색 API 문서와 혼동 |
| r058 | distractor | deploy-dev | deploy-staging, **deploy-dev**(2위), 마진 -0.013 | 환경 단서가 약함. 유일한 distractor 실패 |
| r070 | acl_task | settlement-daily | meeting-2026-09-w1, **settlement-daily**(2위), 마진 -0.065 | 회의록이 정산 배치를 언급 |

#### 결론

- 1회차의 천장(전부 100%)이 사라졌다. 틀린 9건 중 7건은 정답이 2~3위에 있어 **순위 문제**이고(리랭커 대상), 2건(r005·r013의 order-schema)은 5위 안에 없어 **검색 자체 문제**다(청크 문맥 보강 대상).
- 같은 계열 문서가 늘자 acl_task hit@1이 50%(채점 4건 중 2건)까지 떨어졌다. 권한 필터는 정상(leak 0)이지만 계열 내 순위는 흔들린다.
- 마진이 음수인 케이스가 각 카테고리에 있다. RRF가 BM25 순위를 합치므로 벡터 유사도가 낮은 청크가 1위가 될 수 있다는 뜻이며, 리랭커는 이 구간을 보정할 수 있다.
- out_of_corpus 최대 유사도가 0.589 → 0.662로 올랐다(r030 휴가 질의가 restricted `hr-leave-policy`와 가까움). 그라운딩 1차 임계치(0.35)와 더 멀어져, 범위 밖 판정은 여전히 LLM 판정에 의존한다.
- ACL leak 0 유지.

#### 후속

- E3b 리랭커: 순위 문제 7건(r004, r011, r020, r035, r044, r058, r070)을 추적 대상으로 한다. 목표는 single_doc hit@1 83.3% → 90% 이상, acl_task hit@1 50% → 75% 이상.
- E3c 청크 문맥 보강: r005·r013(order-schema) recall 회복 여부와 긴 문서 청크 hit 유지.

### 3회차 (LLM 리랭커) - 실험 환경 기준

E3b 리랭커(`app/core/rag/reranker.py`, 기본 off)의 효과 실측이다. 후보 10건(RRF)을 `gemini-2.5-flash-lite`가 listwise로 재정렬해 상위 5건을 고른다. 순서만 바뀌고 `similarity_score`는 유지된다.

- 실행일: 2026-10-28
- 원본 파일: `data/eval/rag-v3-rerank.jsonl`
- 설정: `RERANK_ENABLED=true`, `RERANK_MODEL=gemini-2.5-flash-lite`, `RERANK_CANDIDATES=10`, `RERANK_TIMEOUT_SECONDS=2.0`, `RERANK_MAX_CHUNK_CHARS=600`, 임베딩·하이브리드 설정은 2회차와 동일
- 명령: `RUN_LIVE_LLM=1 RERANK_ENABLED=true PYTHONPATH=. python3 scripts/eval/rag_eval.py --live --rerank --rerank-interval 4 --rerank-retries 3 --top-k 5`
- 기준선: 같은 실행에서 가져온 후보 10건의 원래 순서 상위 5건. 2회차(top-k 5 검색)와 후보 수가 달라 수치가 조금 다르다(overall recall@5 95.9% → 97.5%, hit@1 동일 86.9%). 비교는 이 기준선과 한다.

#### 전체 요약

| 지표 | 목표(E3a 후속) | 기준선 (후보 10 상위 5) | 리랭크 | 달성 여부 |
| --- | --- | --- | --- | --- |
| single_doc hit@1 | >= 90% | 83.3% | 100.0% (30/30) | 달성 |
| acl_task hit@1 | >= 75% | 50.0% | 100.0% (4/4) | 달성 |
| distractor hit@1 | >= 기준선 | 93.3% | 100.0% (15/15) | 달성 |
| overall recall@5 / MRR / hit@1 | >= 기준선 | 97.5% / 0.919 / 86.9% | 98.4% / 0.989 / 98.4% (채점 61건) | 달성 |
| ACL leak | = 0 | 0 | 0 | 달성 |
| 청크 hit@5 (8건) | 유지 | 100.0% | 100.0% | 달성 |
| 리랭크 적용률 / fallback | fallback <= 5% | - | 78/80 적용, fallback 2건(2.5%, 모두 `parse`) | 달성 |
| 리랭크 지연 (applied 78건) | p50 <= 1,000ms | - | p50 889ms / p95 1,161ms / 최대 1,276ms | 달성 |

#### 카테고리별 (리랭크)

| 카테고리 | n | 채점 n | recall@5 | MRR | hit@1 | ACL leak | forbidden 노출 | 청크 hit@5 | 마진 평균/최소 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_doc | 30 | 30 | 100.0% | 1.000 | 100.0% | - | 0 | 100.0% (6) | 0.089/-0.004 |
| cross_doc | 10 | 10 | 90.0% | 0.933 | 90.0% | - | 0 | 100.0% (2) | 0.019/-0.061 |
| distractor | 15 | 15 | 100.0% | 1.000 | 100.0% | - | 13 | - | 0.107/0.013 |
| acl_task | 10 | 4 | 100.0% | 1.000 | 100.0% | 0 | 0 | - | 0.027/-0.016 |
| acl_restricted | 6 | 2 | 100.0% | 1.000 | 100.0% | 0 | 0 | - | 0.042/-0.028 |
| out_of_corpus | 9 | 0 | - | - | - | 0 | 0 | - | 0.003/-0.048 |
| overall | 80 | 61 | 98.4% | 0.989 | 98.4% | 0 | 13 | 100.0% (8) | 0.063/-0.061 |

차이(리랭크 - 기준선): overall recall@5 +0.8%p / MRR +0.070 / hit@1 +11.5%p. single_doc hit@1 +16.7%p, acl_task +50.0%p, distractor +6.7%p, cross_doc recall@5 -5.0%p·hit@1 -10.0%p, acl_restricted 변화 없음.

마진(1·2위 벡터 유사도 차이)은 순서만 바뀌므로 분포가 달라질 뿐 품질 지표가 아니다. 리랭크 후 1위가 BM25 전용 청크(벡터 유사도 0)가 될 수 있어 음수가 커질 수 있다.

#### 순위 추적 케이스 (2회차 후속 7건 + 검색 실패 2건)

| id | 카테고리 | 기준선 정답 순위 | 리랭크 후 | 비고 |
| --- | --- | --- | --- | --- |
| r004 | single_doc | 3위 | 1위 | |
| r011 | single_doc | 5위 밖(후보 7위) | 1위 | 후보 10건에 포함돼 리랭커가 끌어올림 |
| r020 | acl_task | 2위 | 1위 | |
| r035 | single_doc | 2위 | 1위 | |
| r044 | single_doc | 2위 | 1위 | |
| r058 | distractor | 2위 | 1위 | 마진 -0.013이던 환경 단서 약한 케이스 |
| r070 | acl_task | 2위 | 1위 | |
| r005 | single_doc | 4위 | 1위 | 2회차에서 검색 실패로 분류했으나 후보 10건 기준으로는 4위였음 |
| r013 | cross_doc | notification-api 1위, order-schema 없음 | notification-api 3위, order-schema 없음 | order-schema는 후보 10건에도 없음(E3c 대상) |

#### 나빠진 케이스

- r053(cross_doc, `architecture-overview` + `incident-postmortem-2026-08`): 기준선은 4위에 `architecture-overview`가 있었으나 리랭커가 `incident-postmortem` 청크 5개만 골라 recall@5가 0.5로 떨어졌다. listwise 리랭크는 문서 다양성을 고려하지 않으므로 같은 문서의 청크가 상위를 독점할 수 있다.
- r013(cross_doc): `notification-api`가 1위 → 3위. 2문서 질의에서 리랭커가 `architecture-overview`를 더 관련 있다고 봤다.
- fallback 2건(r078, r079, out_of_corpus): 응답 JSON 파싱 실패(`fallback:parse`). 코퍼스에 없는 질의에서 모델이 schema 밖 응답을 냈다. 원래 순서를 그대로 사용했고 채점 대상이 아니다.

#### 요청 제한 (중요)

- GMS 경유 `gemini-2.5-flash-lite`는 연속 호출 약 20회 이후 `429 RESOURCE_EXHAUSTED`를 반환했고, 간격 4초(15 RPM)로도 다른 사용자의 트래픽과 겹치면 429가 났다(공유 키 쿼터로 추정). 간격 없이 돌린 1차 실행은 80건 중 52건이 `fallback:http_429`였다.
- 최종 실측은 간격 4초 + 429 재시도 3회(15·30·60초 백오프)로 수행했고 재시도 3건이 모두 성공했다.
- 운영 의미: 리랭커는 fail-open이므로 429 시 품질이 기준선으로 돌아갈 뿐 응답은 실패하지 않는다. 다만 그라운딩 판정도 같은 모델을 쓰므로 동시 요청이 많으면 둘 다 fallback될 수 있다. 켜기 전에 GMS의 flash-lite 분당 한도를 확인하고, `chat_metrics.rerank_stage`의 `fallback:http_429` 비율을 모니터링해야 한다.

#### 결론

- 순위 문제 7건이 전부 1위로 회복됐고 single_doc·acl_task·distractor hit@1이 100%가 됐다. 지연 p50 889ms, fallback 2.5%로 판정 기준을 모두 충족한다.
- cross_doc은 r053 한 건 때문에 recall@5 95% → 90%로 떨어졌다. 2문서 질의에서 문서 다양성이 필요하다.
- 리랭크를 켜도 `similarity_score`·citations 구조·`token_usage`는 변하지 않는다. 리랭크 토큰(케이스당 입력 약 1,500·출력 약 15토큰)은 `llm_calls(purpose="rerank")`와 `chat_metrics.rerank_*`에만 기록된다.
- 기본값은 off 유지. 켜는 결정은 요청 제한 확인 후 한다.

#### 후속

- 문서 다양성: 리랭크 결과 상위 N에 같은 문서 청크가 몰릴 때 다른 문서의 최상위 청크를 1건 보장하는 규칙(또는 프롬프트에 "서로 다른 문서를 우선" 지시) 검토. r053 재측정.
- E3c 청크 문맥 보강: r013의 `order-schema`는 후보 10건에도 없어 리랭커로 해결되지 않는다.
- 그라운딩 판정과 리랭크를 병렬화하거나 그라운딩 입력을 리랭크 결과 상위 3건으로 고정하는 지연 최적화.

### 4회차 (청크 문맥 보강 임베딩) - 실험 환경 기준

E3c(`app/core/rag/chunk_context.py`, 기본 off)의 효과 실측이다. 인덱싱 시 청크마다 flash-lite가 "이 청크가 문서 안에서 어떤 맥락인지" 1~2문장을 만들어 **임베딩 입력 앞에만** 붙인다. `content` 원문과 BM25 색인은 그대로다(`CHUNK_CONTEXT_BM25=false`).

- 실행일: 2026-10-28
- 원본 파일: `data/eval/rag-v4-context.jsonl`
- 설정: `CHUNK_CONTEXT_ENABLED=true`, `CHUNK_CONTEXT_MODEL=gemini-2.5-flash-lite`, `CHUNK_CONTEXT_MAX_DOC_CHARS=12000`, `CHUNK_CONTEXT_CONCURRENCY=1`(요청 제한 회피), `CHUNK_CONTEXT_BM25=false`, 리랭크 off. 임베딩·하이브리드 설정은 2회차와 동일
- 명령: `RUN_LIVE_LLM=1 CHUNK_CONTEXT_ENABLED=true CHUNK_CONTEXT_CONCURRENCY=1 PYTHONPATH=. python3 scripts/eval/rag_eval.py --live --top-k 5`
- 비교 기준: 2회차(같은 검색 설정, 문맥 없음)
- 비용: 문서 40건 → 청크 60건 → 문맥 생성 60회(실패·재시도 0). 호출당 입력은 문서 길이에 비례(짧은 문서 약 600토큰, 12,000자 문서 약 4,000토큰), 출력 약 30토큰. 평가 스크립트가 메트릭 디렉터리를 임시 경로로 격리하므로 합계는 `llm_calls` 대신 probe로 추정했다.

#### 전체 요약

| 지표 | 2회차 (문맥 없음) | 4회차 (문맥 보강) | 변화 |
| --- | --- | --- | --- |
| overall recall@5 / MRR / hit@1 | 95.9% / 0.915 / 86.9% | 95.9% / 0.914 / 86.9% | 변화 없음 |
| single_doc recall@5 / hit@1 | 93.3% / 83.3% | 93.3% / 83.3% | 변화 없음 |
| distractor hit@1 | 93.3% | 86.7% | -6.7%p (r017) |
| acl_task hit@1 | 50.0% | 75.0% | +25.0%p (r020) |
| cross_doc recall@5 | 95.0% | 95.0% | 변화 없음 |
| 청크 hit@5 (8건) | 100.0% | 100.0% | 유지 |
| distractor 마진(정답 1위) 평균/최소 | 0.091 / 0.042 | 0.094 / 0.003 | 최소 마진 악화 |
| ACL leak | 0 | 0 | 유지 |
| out_of_corpus top similarity 최대 | 0.662 | 0.647 | - |

#### 카테고리별 (4회차)

| 카테고리 | n | 채점 n | recall@5 | MRR | hit@1 | ACL leak | forbidden 노출 | 청크 hit@5 | 마진 평균/최소 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single_doc | 30 | 30 | 93.3% | 0.875 | 83.3% | - | 0 | 100.0% (6) | 0.063/-0.054 |
| cross_doc | 10 | 10 | 95.0% | 1.000 | 100.0% | - | 0 | 100.0% (2) | 0.020/-0.053 |
| distractor | 15 | 15 | 100.0% | 0.933 | 86.7% | - | 12 | - | 0.081/-0.020 |
| acl_task | 10 | 4 | 100.0% | 0.875 | 75.0% | 0 | 0 | - | 0.005/-0.047 |
| acl_restricted | 6 | 2 | 100.0% | 1.000 | 100.0% | 0 | 0 | - | 0.060/-0.007 |
| out_of_corpus | 9 | 0 | - | - | - | 0 | 0 | - | 0.021/-0.010 |
| overall | 80 | 61 | 95.9% | 0.914 | 86.9% | 0 | 12 | 100.0% (8) | 0.049/-0.054 |

#### 케이스 변화 (정답 문서 순위, 2회차 → 4회차)

| id | 카테고리 | 변화 | 비고 |
| --- | --- | --- | --- |
| r020 | acl_task | 2위 → 1위 | 개선 |
| r044 | single_doc | 2위 → 1위 | 개선 |
| r004 | single_doc | 3위 → 4위 | 악화 |
| r012 | single_doc | 1위 → 2위 | 악화 |
| r017 | distractor | 1위 → 2위 | 악화 |
| r005, r013 | single_doc, cross_doc | `order-schema` 여전히 5위 밖 | 목표였던 검색 실패 2건 미회복 |

#### 결론

- **채택 보류.** 지표가 2회차와 사실상 같고(개선 2건, 악화 3건), 목표였던 r005·r013의 `order-schema` 회복이 없다. `order-schema`는 청크가 1개뿐인 짧은 문서라 문맥을 붙여도 임베딩이 거의 변하지 않으며, 밀어내는 쪽(`architecture-overview` 등 긴 문서의 여러 청크)이 질의와 더 가깝다.
- 이 문서 셋은 문서당 청크가 평균 1.5개(60/40)라 "청크만 보면 문서를 모르는" 문제 자체가 작다. 문맥 보강은 긴 문서를 잘게 자른 코퍼스에서 효과를 내는 기법이므로, 실제 워크스페이스 문서(수십 청크 이상)로 재측정하기 전에는 판단을 바꾸지 않는다.
- 비용 대비: 문서 인덱싱마다 청크 수만큼 flash-lite 호출(문서 전문을 매번 전송)이 늘고 요청 제한(429) 영향을 받는다. 효과가 확인되지 않은 상태에서 켤 이유가 없다.
- 기본값 off 유지. 코드는 남긴다(스키마 변경 없음, off 경로는 현행과 동일함을 테스트로 고정).

#### 후속

- BM25 포함 변형(`CHUNK_CONTEXT_BM25=true`): 문맥 문장에 문서 제목·대상이 들어가므로 키워드 검색 쪽에서 효과가 있을 수 있다. 미실측.
- 긴 문서 위주 코퍼스(실제 워크스페이스 데이터 또는 평가 셋에 수십 청크 문서 추가)에서 재측정.
- r005·r013의 `order-schema`는 리랭커(후보 10건)로도 회복되지 않았다. 후보 수를 20으로 늘리거나 BM25 가중치 조정이 다음 수단이다.


### 5회차 (구조·Git 문서 셋, 씨앗 기준선) - 실험 환경 기준

구조·Git 문서 셋(문서 16건, 커밋 20건, 씨앗 질문 60건)의 첫 라이브 측정이다. 목적은 두 가지다. 새 셋이 청킹 변경의 효과를 가려낼 수 있는지 확인하고, 이후 청킹·벡터화 변경의 비교 기준을 만든다. 씨앗 60건뿐이라 카테고리당 6~16건이며 1건이 6~17%p다.

- 실행일: 2026-12-11
- 원본 파일: `data/eval/rag-r0-20261211-015339.jsonl`, `data/eval/rag-struct-r1-operational-20261211-015459.jsonl`, `rag-struct-r2-md-20261211-015558.jsonl`, `rag-struct-r3-context-20261211-015728.jsonl`, `rag-struct-r4-rerank-20261211-020913.jsonl` (각 `.meta.json` 포함)
- 데이터셋: `dataset_sha256` `2c5d9970…b23be4`, 코드 `6fa883f`
- 설정: 임베딩 모델 `gemini-embedding-2` (`v1`), taskType 미지정, 하이브리드(BM25 + 벡터, RRF), top-k 5. 2회차와 같다
- 비용: 임베딩만 발생한다(R3는 문맥 생성 61회, R4는 리랭크 60회 추가)

| 실행 | 데이터 | 조건 | 명령에 더한 것 |
| --- | --- | --- | --- |
| R0 | 기존 40·80 | 기본 | 없음 (2회차 재현 확인용) |
| R1 | 구조·Git 셋 | manifest의 `ingest_doc_type` (운영 경로) | `--manifest ... --cases ...` |
| R2 | 구조·Git 셋 | 모든 문서를 `md`로 인덱싱 | `--force-doc-type md` |
| R3 | 구조·Git 셋 | 운영 경로 + 청크 문맥 보강 | `CHUNK_CONTEXT_ENABLED=true CHUNK_CONTEXT_CONCURRENCY=1` |
| R4 | 구조·Git 셋 | 운영 경로 + 리랭커 | `RERANK_ENABLED=true`, `--rerank --rerank-interval 4 --rerank-retries 3` |

#### 실행별 요약

청크 지표는 상위 5개 기준이다.

| 실행 | 청크 수 (문서 / Git) | 임베딩 토큰 | 문서 recall@5 / hit@1 | 청크 recall@5 | 청크 MRR | 청크 hit@1 |
| --- | --- | --- | --- | --- | --- | --- |
| R0 | 60 / 0 | 23,506 | 95.9% / 86.9% | 100.0% (8건) | 0.708 | 50.0% |
| R1 (기준선) | 61 / 71 | 64,796 | 100.0% / 95.0% | 88.3% | 0.723 | 63.3% |
| R2 | 87 / 71 | 64,812 | 100.0% / 95.0% | 86.7% | 0.748 | 66.7% |
| R3 | 61 / 71 | 69,482 | 98.3% / 91.7% | 85.0% | 0.708 | 61.7% |
| R4 | 61 / 71 | 64,796 | 측정 무효 (아래) | - | - | - |

R0는 2회차(95.9% / 0.915 / 86.9%, ACL leak 0)와 같다(MRR 0.918). 임베딩 모델과 프록시가 2회차 때와 같은 상태라는 확인이다.

#### R1 카테고리별

| 카테고리 | n (전체 / tune) | 청크 recall@5 전체 | tune | 청크 MRR 전체 / tune | 청크 hit@1 전체 / tune |
| --- | --- | --- | --- | --- | --- |
| long_doc_section | 16 / 11 | 100.0% | 100.0% | 0.792 / 0.848 | 62.5% / 72.7% |
| table_lookup | 12 / 8 | 100.0% | 100.0% | 0.958 / 0.938 | 91.7% / 87.5% |
| code_block | 10 / 7 | 100.0% | 100.0% | 0.653 / 0.726 | 50.0% / 57.1% |
| git_commit | 16 / 11 | 56.2% | 72.7% | 0.419 / 0.518 | 37.5% / 45.5% |
| plain_text | 6 / 4 | 100.0% | 100.0% | 1.000 / 1.000 | 100.0% / 100.0% |
| overall | 60 / 41 | 88.3% | 92.7% | 0.723 / 0.771 | 63.3% / 68.3% |

split별(R1): tune 92.7% / 0.771 / 68.3% (41건), holdout 78.9% / 0.620 / 52.6% (19건).

#### R1 실패 분류

청크 recall@5 실패는 7건(tune 3건: s046, s053, s054, holdout 4건)이고 전부 Git 커밋이다.

| 분류 | 판정 | 건수 |
| --- | --- | --- |
| 보존 실패 | 정답 문구가 어느 청크에도 통째로 없음 | 0 |
| 순위 실패 | 정답 문서의 청크는 상위 5개에 있으나 정답 문구가 든 청크가 아님 | 7 |
| 검색 실패 | 정답 문서가 상위 5개에 없음 | 0 |

커밋 자체는 100% 찾지만, 한 커밋이 여러 청크로 나뉠 때 답이 든 청크를 고르지 못한다.

#### 조건별 비교 (R1 대비)

| 비교 | 결과 | 해석 |
| --- | --- | --- |
| R2 (`md` 강제) | 청크 recall@5 -1.7%p(1건, s015의 코드 블록이 잘림), 청크 MRR +0.025, 청크 hit@1 +3.3%p. long_doc_section hit@1 62.5% → 87.5%, table_lookup 91.7% → 75.0% | 헤더 단위 분할은 섹션 순위에 유리하고, 현행 마크다운 분할은 표와 코드 블록에 불리하다 |
| R3 (문맥 보강) | 청크 recall@5 -3.3%p(85.0%). long_doc_section 청크 MRR 0.792 → 0.844, hit@1 62.5% → 68.8%. plain_text 1건이 문서 단위로 탈락. 문맥 생성 실패 2건, 임베딩 토큰 +7.2% | 전체로는 개선이 없다. 4회차의 "채택 보류" 판단을 유지한다 |
| R4 (리랭커) | 60건 중 39건만 적용, 21건이 fallback(타임아웃 2초 19건, 요청 제한 2건). 적용된 호출의 지연 p50 1,006ms | 리랭커 측정으로 쓸 수 없다. 이 회차의 리랭커 수치는 인용하지 않는다 |

#### 발견

1. **문서 카테고리 4개는 청크 recall@5가 상한(100%)이다.** 긴 문서가 8,100~8,800자라 청크가 6~8개이고, 상위 5개를 가져오면 정답 청크가 거의 따라온다. 문서 쪽 개선 여지는 순위 지표에만 보인다(code_block 청크 hit@1 50.0%, long_doc_section 62.5%). 더 긴 문서를 보강해야 recall로 변별할 수 있다.
2. **Git 커밋이 가장 큰 공백이다.** 청크 recall@5 56.2%(tune 72.7%), 청크 hit@1 37.5%. tune만 봐도 결론이 같다.
3. **검색 결과가 요청한 개수에 따라 달라진다.** `retrieve`는 벡터와 BM25에서 각각 `top_k × 3`개를 가져와 RRF로 합친다. 리랭커를 켜면 `top_k`가 5에서 10이 되어 후보가 15개에서 30개로 늘고, 같은 질문의 상위 5개가 60건 중 59건에서 달라졌다. R4의 리랭크 전 상위 5개로 계산한 Git 청크 recall@5는 37.5%로, R1의 56.2%보다 낮다. 따라서 리랭커를 켠 실행의 "기준선"은 R1과 비교할 수 없다.
4. **리랭커는 청크 앞 600자만 본다**(`RERANK_MAX_CHUNK_CHARS=600`). 적용된 39건 중 후보에 정답 청크가 있던 31건을 정답 문구 위치로 나누면, 600자 안에서 시작하는 20건은 상위 5개 유지 20/20·1위 17/20이고 600자 뒤에서 시작하는 11건은 9/11·5/11이다. 표본이 작아 가설 수준이다.
5. **1~2건 차이는 실행 간 변동과 구분하지 못한다.** R3는 Git 청크를 바꾸지 않는데도 Git 케이스 1건의 결과가 달라졌다. 문서 청크의 임베딩이 달라지면 경쟁 구도가 바뀌기 때문이다. 같은 조건을 두 번 실행한 변동 폭은 아직 재지 않았다.
6. **실패 7건은 전부 정답 청크의 BM25 점수가 0이다**(API 없는 추가 점검). 같은 132청크를 오프라인으로 BM25 색인하면, Git 16건 중 정답 청크가 BM25 1~2위인 6건은 R1에서 모두 상위 5개 안이었고, BM25 점수가 0인 10건은 실패 7건과 4~5위 3건이었다. 점수가 0인 청크는 커밋의 2~3번째 청크(패치 본문)라 한국어 질문과 겹치는 토큰이 없다. RRF(k=60)에서는 후보가 61개 이하일 때 양쪽 목록에 다 있는 청크가 한쪽에만 있는 청크를 항상 이기므로, 이런 청크는 벡터 순위가 높아도 뒤로 간다. 문서 44건은 정답 청크가 전부 BM25 15위 안이다. 이 점검은 BM25 쪽만 본 것이고 벡터 쪽 순위는 재지 않았다.

#### 한계

- 씨앗 60건이며 패러프레이즈 증강 전이다. 카테고리별 수치는 1건에 크게 움직인다.
- holdout 19건을 함께 측정했고, 실패 분류를 만들 때 holdout 케이스의 결과를 한 번 봤다. 이 시점까지 검색 코드 변경은 없다. 이후 케이스 단위 분석은 tune으로만 하고, holdout은 데이터셋을 동결한 뒤 두 번(기준선, 최종)만 측정한다.
- R4는 무효다.
- Git 질문 16건 중 11건은 커밋 메시지만으로 답할 수 있는 질문이었고 씨앗 검수(2026-12-14)에서 고쳤다(위 "씨앗 검수"). 고친 tune 7건 중 3건(s046, s053, s054)은 이 회차에서 정답 커밋의 청크 1개를 상위 5개 안에 가져왔지만 정답 문구가 없는 청크라 실패로 채점됐다. 이 회차 기록에는 청크 번호가 없어 그것이 메시지 청크였는지는 확인하지 못했다. 발견 2의 Git 청크 지표는 이 질문들로 잰 값이며 이후 측정의 비교 기준으로 쓰지 않는다.

#### 결론

- 새 셋은 Git 커밋에서 변별력이 있고, 문서 카테고리는 순위 지표로만 변별된다. 문서 쪽은 더 긴 문서를 추가한 뒤 기준선을 다시 잰다.
- 다음 변경의 우선순위는 Git 청킹이다. 커밋을 파일 경계로 나누고 청크마다 커밋·파일 정보를 붙이는 방향이며, 발견 6에 따라 그 정보는 BM25 색인에도 들어가야 한다.
- 문서 청킹은 "헤더로 나누되 표와 코드 블록은 자르지 않는다"가 방향이다(R2).
- 청크 문맥 보강(LLM)은 기본 off를 유지한다(R3).
- 리랭커는 타임아웃과 입력 길이를 조정해 따로 다시 측정한다. 그 전에 후보 개수에 따른 검색 결과 차이(발견 3)를 먼저 잰다.

### 6회차 (접근 제어 필터 끔/켬 비교) - 실험 환경 기준

접근 제어 필터가 없을 때 권한 없는 문서가 얼마나 노출되는지 재고, 필터가 그것을 막는지 확인했다. 대상은 권한 없는 조건 32건(acl_task 21, acl_restricted 11)이다. 같은 케이스를 필터를 켠 실행과 끈 실행(`--no-access-filter`)으로 한 번씩 돌렸다.

- 실행일: 2026-12-16
- 원본 파일: `data/eval/rag-acl-on-20261216-103513.jsonl`, `data/eval/rag-acl-off-20261216-103707.jsonl` (각 `.meta.json` 포함)
- 데이터셋: 기존 문서 40건, 케이스 102건. `dataset_sha256` `ac88f782…da74808`, 코드 `d90d2de`
- 설정: 5회차 R0와 같다(임베딩 `gemini-embedding-2`, taskType 미지정, 하이브리드, top-k 5, 리랭크 없음). 케이스만 80건에서 102건으로 늘었다
- 호출 경로: 프록시를 거치지 않고 Google 엔드포인트를 직접 호출했다(실행 환경변수 `GEMINI_BASE_URL`, 무료 등급 키)
- 명령: 켬은 `--live --top-k 5 --embed-retries 6`, 끔은 여기에 `--no-access-filter`를 더했다
- 비용: 실행당 임베딩 요청 약 140건(시딩 40, 질의 102), 시딩 토큰 23,506

#### 전체 요약

| 지표 | 필터 끔 | 필터 켬 |
| --- | --- | --- |
| ACL leak (권한 없는 조건 32건) | 32 | 0 |
| acl_task (21건) | 21 | 0 |
| acl_restricted (11건) | 11 | 0 |
| 금지 문서가 1위인 케이스 | 26 | 0 |
| 권한 없는 조건의 top similarity 평균 | 0.721 | 0.608 |
| recall@5 / MRR / hit@1 (채점 61건) | 95.9% / 0.918 / 86.9% | 95.9% / 0.918 / 86.9% |

#### 발견

1. 필터가 없으면 권한 없는 조건 32건 모두에서 금지 문서가 상위 5개 안에 나왔다. 26건은 1위였고, 나머지 6건(r021, r082, r083, r092, r093, r098)은 2위였다. 이 6건의 1위는 정산 계열의 다른 문서였다.
2. 필터를 켜면 노출은 0건이다. 이때도 검색은 접근 가능한 다른 문서로 5개를 채워 돌려준다. top similarity 평균은 0.608로 코퍼스 밖 질문(0.578)과 비슷한 수준이다. 답이 없는 문서를 근거로 답하지 않게 하는 것은 답변 단계의 그라운딩 판정이 맡는다.
3. 권한 없는 조건이 아닌 70건은 두 실행의 검색 결과가 같다. 필터는 볼 수 있는 문서의 순위를 바꾸지 않는다.
4. 켬 실행의 r001~r080은 5회차 R0와 같다(recall@5 95.9%, MRR 0.918, hit@1 86.9%, leak 0, 청크 MRR 0.708, 시딩 토큰 23,506). Google 엔드포인트를 직접 호출해도 프록시를 거친 측정과 같은 결과가 나온다.

#### 요청 제한

- 무료 등급 키의 `gemini-embedding-2`는 분당 요청 100건으로 제한된다(응답의 한도 이름 `EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier`, 값 100). 토큰 수나 하루 한도에 걸린 것이 아니다.
- 재시도 없이 돌린 첫 실행은 52초 만에 429로 끝났고 결과 파일이 남지 않았다. `--embed-retries`를 넣은 뒤에는 두 실행 모두 429가 한 번씩 났고, 15초 기다린 뒤 다시 시도해 끝까지 갔다.
- 이날 보낸 임베딩 요청은 한도 확인용 호출을 합쳐 약 500건이며 하루 한도에는 닿지 않았다. 하루 한도 값은 확인하지 못했다.

#### 한계

- 가상 문서 40건 중 권한이 걸린 문서는 11건이다. 질문은 그 문서의 내용을 직접 묻도록 만들었으므로, 32건 모두 노출된 것은 이 셋의 구성에서 나온 값이다. 실제 질문 분포에서의 노출 비율이 아니다.
- leak은 케이스의 `forbidden_doc_keys`에 든 문서만 센다. 같은 권한이 걸린 다른 문서가 함께 나온 것은 세지 않았다.
- 리랭크를 켠 조건은 재지 않았다. 리랭크 모델 `gemini-2.5-flash-lite`가 새로 만든 키에는 제공되지 않는다. 필터는 리랭크 전 검색 단계에서 적용된다.

#### 결론

- 접근 제어 필터는 권한 없는 조건 32건의 노출을 32건에서 0건으로 막았고, 나머지 케이스의 검색 결과는 바꾸지 않았다.
- 판정 기준 ACL leak = 0을 유지한다.
- 102건 셋의 회귀 기준은 이 회차의 켬 실행으로 한다. r080까지는 5회차 R0와 같다.

### 7회차 (로컬 임베딩 모델, 청킹·문맥·토큰화 하이브리드 비교) - 로컬 환경 기준

청킹 `v2`, 규칙 문맥, BM25 토큰화 네 가지를 임베딩까지 넣어 처음 잰 회차다. 지금까지 이 변경들은 BM25 단독 수치만 있었다. 운영 임베딩 모델 대신 로컬 모델을 썼으므로 운영 수치가 아니라 "각 기법을 켰을 때 검색 순위가 어떻게 달라지는가"를 보는 측정이다.

- 실행일: 2026-12-18
- 원본 파일: `data/eval/rag-local-bge-m3-v1-20261218.jsonl`, `rag-local-bge-m3-v2-20261218.jsonl`, `rag-local-bge-m3-v2rule-20261218.jsonl` (각 `.meta.json` 포함, 순위 목록 깊이 60). 기존 40건 셋은 `rag-local-bge-m3-acl-{v1,v2,v2rule}-20261218.jsonl`
- 데이터셋: 구조·Git 셋 39건, 케이스 216건. `dataset_sha256` `1b08ea63…3909db`, 코드 `3870992`
- 임베딩: `BAAI/bge-m3`(1024차원, sentence-transformers 6.3.0, Apple M4 Pro MPS), L2 정규화, taskType 없음. API 호출 0건
- 검색: 하이브리드(BM25 + 벡터, RRF), top-k 5, 리랭크 없음, 접근 제어 없는 셋
- 조건 세 가지: 기본 청킹(`v1`) / `CHUNKER_VERSION=v2` + `CHUNK_CONTEXT_BM25=true` / 여기에 `CHUNK_CONTEXT_MODE=rule`
- 명령: 조건마다 `--live --dump-ranks`를 한 번 실행했다(실행당 약 30초). 벡터 단독·BM25 단독은 `--from-cache --pool-sim`, 토큰화별 하이브리드는 `--bm25-only --fuse-with <캐시> --tokenizer <이름>`으로 저장된 벡터 순위에 BM25 목록을 다시 병합해 계산했다
- 집계 대상: 튜닝셋 147건. 홀드아웃 69건은 같은 실행에 기록돼 있고, 기준선(`v1`)과 최종(청킹 `v2` + 규칙 문맥) 두 조건만 한 번씩 집계했다(아래 홀드아웃 절)

각 칸은 청크 recall@5 / 청크 MRR / 청크 hit@1이다.

#### 검색 방식별 (BM25 토큰화 `current`)

| 조건 | 코퍼스 청크 | BM25 단독 | 벡터 단독 | 하이브리드 |
| --- | --- | --- | --- | --- |
| 기본 청킹(`v1`) | 294 | 70.7% / 0.560 / 46.9% | 87.8% / 0.650 / 51.7% | 81.6% / 0.622 / 50.3% |
| 청킹 `v2` | 470 | 84.4% / 0.616 / 48.3% | 96.6% / 0.762 / 62.6% | 96.6% / 0.798 / 70.1% |
| 청킹 `v2` + 규칙 문맥 | 470 | 89.8% / 0.719 / 60.5% | 97.3% / 0.806 / 68.7% | 98.0% / 0.845 / 76.9% |

카테고리별 청크 recall@5:

| 조건 | 방식 | code_block (27) | git_commit (33) | long_doc_section (45) | plain_text (12) | table_lookup (30) |
| --- | --- | --- | --- | --- | --- | --- |
| `v1` | BM25 단독 | 70.4% | 27.3% | 84.4% | 100.0% | 86.7% |
| `v1` | 벡터 단독 | 85.2% | 81.8% | 82.2% | 100.0% | 100.0% |
| `v1` | 하이브리드 | 96.3% | 42.4% | 86.7% | 100.0% | 96.7% |
| `v2` | BM25 단독 | 85.2% | 78.8% | 84.4% | 100.0% | 83.3% |
| `v2` | 벡터 단독 | 100.0% | 100.0% | 88.9% | 100.0% | 100.0% |
| `v2` | 하이브리드 | 92.6% | 93.9% | 97.8% | 100.0% | 100.0% |
| `v2` + 규칙 문맥 | BM25 단독 | 81.5% | 78.8% | 100.0% | 100.0% | 90.0% |
| `v2` + 규칙 문맥 | 벡터 단독 | 88.9% | 100.0% | 97.8% | 100.0% | 100.0% |
| `v2` + 규칙 문맥 | 하이브리드 | 96.3% | 97.0% | 100.0% | 100.0% | 96.7% |

#### 토큰화별 하이브리드 (overall, 147건)

| 조건 | `current` | `bigram_all` | `josa_strip` | `kiwi` |
| --- | --- | --- | --- | --- |
| 기본 청킹(`v1`) | 81.6% / 0.622 / 50.3% | 78.2% / 0.637 / 53.7% | 77.6% / 0.626 / 52.4% | 81.6% / 0.646 / 53.1% |
| 청킹 `v2` | 96.6% / 0.798 / 70.1% | 98.6% / 0.807 / 70.7% | 97.3% / 0.811 / 72.1% | 97.3% / 0.789 / 68.7% |
| 청킹 `v2` + 규칙 문맥 | 98.0% / 0.845 / 76.9% | 99.3% / 0.869 / 78.9% | 98.0% / 0.864 / 80.3% | 95.9% / 0.839 / 76.9% |

git_commit 청크 recall@5(33건)는 규칙 문맥 조건에서 `current` 97.0%, `bigram_all` 100.0%, `josa_strip` 93.9%, `kiwi` 84.8%다.

#### 홀드아웃 (69건, 기준선과 최종 각 1회)

토큰화 `current`. 중간 조건(청킹 `v2`만)과 다른 토큰화는 홀드아웃으로 집계하지 않았다. 케이스 단위로도 보지 않았다.

| 조건 | BM25 단독 | 벡터 단독 | 하이브리드 |
| --- | --- | --- | --- |
| 기본 청킹(`v1`) | 69.6% / 0.578 / 50.7% | 78.3% / 0.598 / 47.8% | 82.6% / 0.626 / 53.6% |
| 청킹 `v2` + 규칙 문맥 | 81.2% / 0.667 / 58.0% | 92.8% / 0.781 / 69.6% | 94.2% / 0.782 / 66.7% |

하이브리드의 카테고리별 청크 recall@5 / 청크 hit@1:

| 조건 | code_block (12) | git_commit (15) | long_doc_section (21) | plain_text (6) | table_lookup (15) |
| --- | --- | --- | --- | --- | --- |
| 기본 청킹(`v1`) | 100.0% / 50.0% | 53.3% / 20.0% | 76.2% / 33.3% | 100.0% / 100.0% | 100.0% / 100.0% |
| 청킹 `v2` + 규칙 문맥 | 66.7% / 66.7% | 100.0% / 26.7% | 100.0% / 71.4% | 100.0% / 100.0% | 100.0% / 86.7% |

튜닝셋과 나란히 놓으면 다음과 같다(하이브리드).

| 셋 | 기본 청킹 | 청킹 `v2` + 규칙 문맥 | 차이 (recall@5 / hit@1) |
| --- | --- | --- | --- |
| 튜닝 147건 | 81.6% / 0.622 / 50.3% | 98.0% / 0.845 / 76.9% | +16.4%p / +26.6%p |
| 홀드아웃 69건 | 82.6% / 0.626 / 53.6% | 94.2% / 0.782 / 66.7% | +11.6%p / +13.1%p |

#### 기존 문서 40건 셋 (회귀 확인, 102건)

접근 제어가 있는 기존 셋을 같은 모델로 세 조건에서 쟀다. `dataset_sha256` `ac88f782…da74808`. 채점 대상은 61건이고 문서 단위 지표다.

| 조건 | 청크 수 | recall@5 | MRR | hit@1 | ACL leak |
| --- | --- | --- | --- | --- | --- |
| 기본 청킹(`v1`) | 60 | 95.1% | 0.885 | 82.0% | 0 |
| 청킹 `v2` | 119 | 96.7% | 0.889 | 82.0% | 0 |
| 청킹 `v2` + 규칙 문맥 | 119 | 98.4% | 0.908 | 83.6% | 0 |

- 세 조건 모두 ACL leak 0이고, recall@5·MRR·hit@1이 내려간 조건이 없다. 차이는 61건 중 1~2건이다.
- 카테고리로 보면 distractor의 hit@1이 80.0% → 73.3% → 86.7%, acl_task(채점 4건)의 hit@1이 75.0% → 75.0% → 50.0%로 1건씩 움직였다.

#### 읽는 법

- **청킹 `v2`의 효과가 가장 크다.** 하이브리드 청크 recall@5가 81.6%에서 96.6%로(+15.0%p), 1위 적중이 50.3%에서 70.1%로 올랐다. git_commit은 42.4%에서 93.9%가 됐다. BM25 단독으로 봤던 방향(70.7% → 84.4%)이 임베딩을 넣어도 유지된다.
- **규칙 문맥은 순위를 올린다.** 청크 recall@5는 +1.4%p(2건)로 작지만 MRR 0.798 → 0.845, 1위 적중 70.1% → 76.9%다. long_doc_section의 1위 적중은 75.6%에서 91.1%가 됐다.
- **기본 청킹에서 하이브리드와 벡터 단독의 우열은 셋에 따라 갈린다.** 튜닝셋에서는 하이브리드가 낮고(81.6% 대 87.8%) 홀드아웃에서는 높다(82.6% 대 78.3%). 튜닝셋에서는 git_commit에서 BM25 단독이 27.3%라 병합하면서 벡터가 찾은 정답 청크를 밀어낸다(벡터 단독 81.8% → 하이브리드 42.4%). 후보 풀 15 기준으로 정답 청크가 벡터 목록에만 있는 케이스가 20건이다. 청킹 `v2`에서는 7건, 규칙 문맥까지 켜면 5건으로 줄고, 튜닝셋에서는 하이브리드가 벡터 단독보다 1위 적중이 7.5%p, 8.2%p 높다. 홀드아웃의 최종 조건에서는 청크 recall@5가 하이브리드 94.2%, 벡터 단독 92.8%이고 1위 적중은 66.7% 대 69.6%로 벡터 단독이 높다.
- **토큰화는 하이브리드에서 차이가 작다.** `kiwi`는 `current` 대비 0%p / +0.7%p / -2.1%p로, BM25 단독에서 보였던 이득(+8.9%p / +4.0%p / +0.7%p)이 나오지 않는다. 규칙 문맥 조건에서는 git_commit이 97.0%에서 84.8%로 내려간다. `bigram_all`은 -3.4%p / +2.0%p / +1.3%p다.
- 청킹 `v2` 이후의 차이는 1~3건이다(147건에서 1건이 0.68%p). 토큰화 사이의 우열을 이 수치로 가리기는 어렵다.
- **홀드아웃에서도 방향은 같고 크기는 작다.** 청킹 `v2` + 규칙 문맥의 이득이 튜닝셋 +16.4%p, 홀드아웃 +11.6%p다. 1위 적중은 +26.6%p 대 +13.1%p로 절반이다.
- **홀드아웃 code_block은 내려갔다.** 하이브리드 청크 recall@5가 100.0%에서 66.7%로(12건 중 4건) 내려갔고, 최종 조건의 홀드아웃 실패 4건이 모두 여기다. 같은 조건의 벡터 단독은 100.0%, BM25 단독은 66.7%라 병합에서 밀려난 것으로 보이지만, 홀드아웃이라 케이스 단위로 확인하지 않았다.

#### 한계

- 임베딩 모델이 운영(`gemini-embedding-2`)과 다르다. 6회차까지의 수치와 비교할 수 없고, 운영 기본값 전환의 근거로는 쓰지 않는다.
- 조건당 1회 실행이고 147건이다. 청킹 `v2` 이후 청크 recall@5가 96~99%라 남은 실패가 1~5건뿐이어서, 이 셋으로는 기법 사이의 작은 차이를 구분하지 못한다.
- 청킹 `v2`와 규칙 문맥은 튜닝셋 케이스를 보며 만들었다. 홀드아웃에서 이득이 더 작게 나온 것이 그 영향일 수 있다.
- 홀드아웃은 정해 둔 두 번(기준선, 최종)을 다 썼다. 이후 변경을 홀드아웃으로 다시 재면 홀드아웃에 맞추게 되므로, 새 변경의 확인에는 새 케이스가 필요하다.
- 홀드아웃 69건은 카테고리당 6~21건이다. code_block 4건 하락은 12건 중의 값이다.
- 리랭커와 LLM 문맥 모드는 재지 않았다(생성 모델 API가 필요하다).

#### 결론

- 로컬 임베딩 기준으로 청킹 `v2` + 규칙 문맥이 기본 청킹보다 청크 recall@5가 튜닝셋 +16.4%p, 홀드아웃 +11.6%p다. 기존 40건 셋에서는 하락이 없고 ACL leak 0을 유지한다.
- 토큰화 교체는 하이브리드에서 근거가 부족하다. 기본값은 `current`로 둔다.
- 남은 문제는 코드 블록 질문이다. 최종 조건에서 벡터 단독은 찾는데 하이브리드가 놓친다. 후보 풀과 병합 규칙(H-1)에서 다룬다.
- 기본값 전환(`CHUNKER_VERSION`, `CHUNK_CONTEXT_MODE`)은 운영 임베딩 모델 기준 확인과 재인덱싱 수단이 갖춰진 뒤에 정한다.

### 8회차 (조직 문서 셋, 청킹·검색 방식·토큰화 비교) - 로컬 환경 기준

7회차의 구조·Git 셋은 청킹 `v2` 이후 청크 recall@5가 96~99%라 기법 사이의 차이를 가릴 수 없었다. 문서 144건, 질문 1,483건으로 늘린 조직 문서 셋(`docs/rag-eval-org-dataset.md`)에서 같은 비교를 다시 하고, 차이에 신뢰구간을 붙였다.

- 실행일: 2026-12-18
- 원본 파일: `data/eval/org-bge-m3-{v1,v2,v2rule}-20261218.jsonl` (각 `.meta.json` 포함, 순위 목록 깊이 60), 토큰화별 병합 결과 `org-fuse-v2rule-{current,bigram_all,josa_strip,kiwi}.jsonl`, 접근 제어 질문 `org-acl-{v1,v2rule}-20261218.jsonl`
- 데이터셋: 조직 문서 셋 144건(문서 120, 커밋 24), 질문 1,483건. `dataset_sha256` `1ce81270…697fb6`, 코드 `f1b3ac3`
- 임베딩: `BAAI/bge-m3`(1024차원, sentence-transformers 6.3.0, Apple M4 Pro MPS). API 호출 0건
- 검색: 하이브리드(BM25 + 벡터, RRF, 후보 풀 15), top-k 5, 리랭크 없음. 질문은 모두 전체 권한
- 조건 세 가지(7회차와 같다): 기본 청킹(`v1`, 청크 529) / `CHUNKER_VERSION=v2` + `CHUNK_CONTEXT_BM25=true`(청크 909) / 여기에 `CHUNK_CONTEXT_MODE=rule`
- 명령: 조건마다 `--live --dump-ranks`를 한 번 실행했다(실행당 약 2분). 벡터 단독·BM25 단독·후보 풀 변형은 `--from-cache --pool-sim`, 토큰화별 하이브리드는 `--bm25-only --fuse-with <캐시> --tokenizer <이름> --out`, 두 조건의 차이와 신뢰구간은 `scripts/eval/rag_stats.py`로 계산했다
- 집계 대상: 개발용(tune) 894건 중 정답 문서가 있는 837건(씨앗 280개). 문서에 답이 없는 질문 57건은 검색 지표에서 빠진다. 확인용(holdout) 589건은 같은 실행에 기록돼 있지만 이 회차에서는 집계하지 않았다(아래 한계)
- 신뢰구간: 바꿔 쓴 질문은 씨앗과 독립이 아니므로 씨앗 단위로 묶어 다시 뽑은 부트스트랩(10,000회, seed 0)의 95% 구간이다. "개선/악화"는 질문 단위로 점수가 오른 건수와 내린 건수다

#### 검색 방식별 (BM25 토큰화 `current`)

각 칸은 청크 recall@5 / 청크 MRR / 청크 hit@1이다.

| 조건 | 코퍼스 청크 | BM25 단독 | 벡터 단독 | 하이브리드 |
| --- | --- | --- | --- | --- |
| 기본 청킹(`v1`) | 529 | 76.7% / 0.595 / 47.2% | 71.1% / 0.546 / 43.0% | 83.4% / 0.635 / 49.7% |
| 청킹 `v2` | 909 | 75.1% / 0.597 / 48.0% | 78.7% / 0.633 / 52.8% | 86.7% / 0.698 / 57.9% |
| 청킹 `v2` + 규칙 문맥 | 909 | 80.0% / 0.644 / 52.8% | 83.4% / 0.692 / 59.0% | 89.5% / 0.763 / 67.0% |

하이브리드 기준 차이(청크 recall@5 / 청크 hit@1, 괄호는 95% 신뢰구간).

| 비교 | 청크 recall@5 | 개선/악화 | 청크 hit@1 | 개선/악화 |
| --- | --- | --- | --- | --- |
| `v1` → `v2` | +3.3%p (-0.4 ~ +7.2) | 88 / 60 | +8.2%p (+2.3 ~ +14.3) | 191 / 122 |
| `v2` → `v2` + 규칙 문맥 | +2.7%p (+1.1 ~ +4.5) | 33 / 12 | +9.1%p (+6.0 ~ +12.5) | 95 / 19 |
| `v1` → `v2` + 규칙 문맥 | +6.1%p (+2.7 ~ +9.6) | 88 / 39 | +17.3%p (+11.6 ~ +23.1) | 222 / 77 |
| 벡터 단독 → 하이브리드 (`v2` + 규칙 문맥) | +6.1%p (+3.0 ~ +9.2) | 82 / 25 | +8.0%p (+3.7 ~ +12.4) | 122 / 55 |
| BM25 단독 → 하이브리드 (`v2` + 규칙 문맥) | +9.5%p (+6.4 ~ +12.6) | 102 / 20 | +14.2%p (+9.7 ~ +18.8) | 173 / 54 |
| 벡터 단독 → 하이브리드 (`v1`) | +12.2%p (+8.2 ~ +16.5) | 141 / 28 | +6.7%p (+3.1 ~ +10.4) | 103 / 47 |

#### 유형별 (하이브리드, 청크 recall@5 / 청크 hit@1)

| 유형 | 채점 n(씨앗) | 기본 청킹(`v1`) | 청킹 `v2` | 청킹 `v2` + 규칙 문맥 | `v1` 대비 recall 차이 (95% 구간) |
| --- | --- | --- | --- | --- | --- |
| single_doc | 282(94) | 90.8% / 56.4% | 91.5% / 59.6% | 97.2% / 78.7% | +6.4%p (+2.8 ~ +10.6) |
| table_lookup | 147(49) | 92.5% / 63.3% | 82.3% / 48.3% | 85.7% / 55.1% | -6.8%p (-15.6 ~ +2.0) |
| long_doc_section | 95(32) | 75.8% / 23.2% | 100.0% / 85.3% | 100.0% / 90.5% | +24.2%p (+12.5 ~ +37.9) |
| plain_text | 95(32) | 96.8% / 69.5% | 92.6% / 60.0% | 94.7% / 63.2% | -2.1%p (-6.3 ~ +2.1) |
| git_commit | 86(29) | 39.5% / 15.1% | 58.1% / 25.6% | 58.1% / 24.4% | +18.6%p (+3.5 ~ +34.5) |
| cross_doc | 57(19) | 77.2% / 56.1% | 77.2% / 73.7% | 73.7% / 71.9% | -3.5%p (-15.8 ~ +8.8) |
| distractor | 48(16) | 85.4% / 35.4% | 89.6% / 41.7% | 93.8% / 54.2% | +8.3%p (-4.2 ~ +22.9) |
| code_block | 27(9) | 85.2% / 51.9% | 100.0% / 88.9% | 100.0% / 88.9% | +14.8%p (+0.0 ~ +37.0) |

#### 질문 표현별 (청킹 `v2` + 규칙 문맥, 청크 recall@5 / 청크 hit@1)

| 검색 | 씨앗 (280) | 구어체 (187) | 핵심어 (185) | 동의어 (185) |
| --- | --- | --- | --- | --- |
| BM25 단독 | 78.4% / 53.9% | 82.4% / 51.9% | 79.5% / 47.0% | 80.5% / 57.8% |
| 벡터 단독 | 85.2% / 59.3% | 84.5% / 60.4% | 78.1% / 56.8% | 84.9% / 59.5% |
| 하이브리드 | 89.1% / 65.7% | 88.8% / 70.6% | 88.6% / 61.6% | 91.6% / 70.8% |

#### BM25 토큰화별 하이브리드 (청킹 `v2` + 규칙 문맥)

| 토큰화 | 청크 recall@5 | 청크 MRR | 청크 hit@1 | `current` 대비 recall 차이 (95% 구간) | 개선/악화 |
| --- | --- | --- | --- | --- | --- |
| `current` | 89.5% | 0.763 | 67.0% | - | - |
| `bigram_all` | 90.1% | 0.766 | 66.5% | +0.6%p (-1.0 ~ +2.3) | 22 / 16 |
| `josa_strip` | 90.1% | 0.774 | 68.1% | +0.6%p (-1.1 ~ +2.3) | 20 / 15 |
| `kiwi` | 90.6% | 0.776 | 67.7% | +1.1%p (-0.6 ~ +2.9) | 30 / 17 |

#### 후보 풀과 반환 건수 (청킹 `v2` + 규칙 문맥)

| 변형 | 후보 풀 | k | 청크 recall@k | 청크 hit@1 | git_commit recall@k |
| --- | --- | --- | --- | --- | --- |
| 현재 | 15 | 5 | 89.5% | 67.0% | 58.1% |
| 풀 30 | 30 | 5 | 88.3% | 67.0% | 47.7% |
| 풀 60 | 60 | 5 | 87.7% | 67.0% | 48.8% |
| 상위 10건 반환 | 15 | 10 | 95.0% | 67.0% | 76.7% |
| 하이브리드 + 벡터 상위 합집합 10건 | 15 + 벡터 | 10 | 93.8% | 67.0% | 76.7% |

- 기록된 검색 결과와 모의 계산의 일치 검사: `v2`, `v2` + 규칙 문맥은 1,483건 모두 일치한다. `v1`은 1건이 다르다. 개정 전후 문서의 내용이 같은 청크 두 개가 벡터 점수 동률로 후보 풀 경계(15위, 16위)에 걸려, 실행과 모의 계산이 서로 다른 쪽을 골랐다. 이 1건은 확인용 질문이고 개발용 894건은 모두 일치한다. `v1`의 풀 변형 수치는 싣지 않았다.

#### 문서에 답이 없는 질문

개발용 57건(out_of_corpus)은 정답 문서가 없어 위 지표에 들어가지 않는다. 검색 점수만으로 이 질문을 가릴 수 있는지 1위 청크의 벡터 유사도로 확인했다.

| 조건 | 답이 있는 질문 중앙값 | 답이 없는 질문 중앙값 | AUROC | 답이 있는 질문 95%를 통과시키는 기준에서 걸러지는 비율 |
| --- | --- | --- | --- | --- |
| 기본 청킹(`v1`) | 0.662 | 0.543 | 0.795 | 66.7% (38/57) |
| 청킹 `v2` | 0.677 | 0.553 | 0.810 | 64.9% (37/57) |
| 청킹 `v2` + 규칙 문맥 | 0.683 | 0.561 | 0.797 | 56.1% (32/57) |

#### 접근 제어 질문

`rag_cases_org_acl.jsonl` 74건을 접근 필터를 켠 채로 기본 청킹과 청킹 `v2` + 규칙 문맥에서 실행했다.

- 거절 질문 30건(열람 제한 16, 다른 프로젝트 문서 14)에서 금지 문서가 상위 5건에 나온 경우는 두 조건 모두 0건이다.
- 다른 프로젝트 권한만 가진 사용자가 커밋을 묻는 7건은 두 조건 모두 6건에서 그 커밋이 상위 5건에 들었다. 커밋은 프로젝트와 무관하게 공용으로 인덱싱되므로 설계대로다.
- 첫 실행에서는 커밋에 대한 거절 질문 6건이 누출로 집계됐다. 데이터 셋이 커밋에 프로젝트를 지정해 둔 오류였고 필터의 결함이 아니었다. 데이터를 고친 뒤 이 회차의 모든 조건을 다시 수집했다(`docs/rag-eval-org-dataset.md`의 알려진 한계).
- 이 파일의 검색 지표는 쓰지 않는다. 확인용 질문에서 파생된 건이 섞여 있다.

#### 읽는 법

- **이 셋은 7회차 셋보다 어렵다.** 같은 최종 조건(청킹 `v2` + 규칙 문맥, 하이브리드)의 청크 recall@5가 7회차 98.0%, 여기서 89.5%다. 남은 실패가 88건이라 기법 사이의 차이를 구간으로 말할 수 있다.
- **청킹 `v2`만으로는 recall 이득이 확인되지 않는다.** +3.3%p이고 구간이 0을 포함한다(-0.4 ~ +7.2). 오른 질문 88건, 내린 질문 60건으로 유형에 따라 방향이 갈린다. 긴 문서(+24.2%p)와 커밋(+18.6%p)에서 오르고 표(-10.2%p)에서 내린다. 1위 적중은 +8.2%p로 구간이 0 위다.
- **규칙 문맥은 내리는 질문이 적다.** `v2` 위에서 recall +2.7%p(오른 질문 33, 내린 질문 12), 1위 적중 +9.1%p다. 문서 제목과 섹션 경로를 청크 앞에 붙이는 것만으로 생기는 차이다.
- **하이브리드는 세 조건 모두에서 단독 검색보다 높다.** 최종 조건에서 벡터 단독 대비 +6.1%p(+3.0 ~ +9.2), BM25 단독 대비 +9.5%p다. 7회차 튜닝셋에서는 기본 청킹의 하이브리드가 벡터 단독보다 낮았는데, 이 셋에서는 그렇지 않다.
- **기본 청킹에서는 BM25 단독이 벡터 단독보다 높다**(76.7% 대 71.1%). 청크가 평균 약 840자로 길어 한 청크에 여러 주제가 섞이면 임베딩이 흐려지고, 숫자·용어가 겹치는 BM25가 유리하다. 청킹 `v2`에서는 순서가 바뀐다.
- **표 질문은 청킹 `v2`에서 내려갔다.** 92.5% → 82.3%(-10.2%p, 구간 -20.4 ~ -0.7)이고 규칙 문맥을 켜도 85.7%다(`v1` 대비 내린 질문 16건, 오른 질문 6건). 내린 16건을 읽어 보면 `v2`가 표를 앞 절의 본문과 분리해 표 청크에 "## 3. 처리 단계" 같은 헤더와 표 행만 남는다. 질문에 쓰인 말("보류 판정", "2주차 과제")은 같은 문서의 다른 절이나 다른 팀의 비슷한 문서(온보딩 가이드 3종)에 더 많이 나온다. 16건 중 14건에서 정답 청크의 벡터 순위가 내려갔다(예: 1위 → 20위).
- **Git 커밋이 가장 약하다.** 청킹 `v2`에서 39.5% → 58.1%로 오르지만 규칙 문맥은 더하지 못해 최종 조건에서도 58.1%다. 벡터 단독 64.0%, BM25 단독 30.2%라 병합하면 벡터 단독보다 낮아진다. 커밋 청크는 파일 경로와 변경 줄이 대부분이라 질문의 말과 겹치는 토큰이 적다.
- **후보 풀을 키우면 내려간다.** 풀 15 → 60에서 89.5% → 87.7%이고 git_commit은 58.1% → 48.8%다. 풀이 커지면 BM25 목록에만 있던 청크가 병합 점수를 얻어 벡터 상위 청크를 밀어낸다. 상위 10건을 반환하면 95.0%이므로, 정답 청크의 상당수는 6~10위에 있다.
- **토큰화 교체는 차이가 확인되지 않는다.** 세 토큰화 모두 recall 차이의 구간이 0을 포함한다. `kiwi`가 +1.1%p(-0.6 ~ +2.9)로 가장 크다.
- **질문 표현에 따라 단독 검색은 흔들리고 하이브리드는 덜 흔들린다.** 핵심어만 나열한 질문에서 벡터 단독이 78.1%로 씨앗(85.2%)보다 낮고, BM25 단독은 79.5%로 씨앗(78.4%)과 비슷하다. 하이브리드는 네 표현에서 88.6~91.6%다.
- **검색 점수만으로는 답이 없는 질문을 가리기 어렵다.** AUROC 0.80 안팎이고, 답이 있는 질문의 5%를 잃는 기준에서도 답이 없는 질문의 3~4할이 통과한다.

#### 한계

- 임베딩 모델이 운영(`gemini-embedding-2`)과 다르다. 운영 기본값 전환의 근거로는 쓰지 않는다.
- 문서와 질문을 모두 언어 모델로 만들었다. 실제 사내 문서보다 문장이 고르고 오탈자·중복·낡은 문서가 없다. 구성과 검수 범위는 `docs/rag-eval-org-dataset.md`에 있다.
- 조건당 1회 실행이다. 로컬 임베딩은 같은 입력에 같은 값을 내므로 실행 간 변동은 없지만, 벡터 점수 동률에서 순서가 달라질 수 있다(위 일치 검사).
- 유형별 구간은 넓다. code_block은 씨앗 9개, distractor는 16개다.
- 확인용 589건은 집계하지 않았다. 기준선과 최종 구성에 한 번씩만 쓰기로 했고, 최종 구성은 리랭킹과 쿼리 변환까지 본 뒤 정한다. 청킹 `v2`와 규칙 문맥은 이 셋을 보기 전에 만든 것이라 이 셋의 개발용 질문에 맞춰진 것은 아니다.
- 표 질문 하락의 원인은 내린 16건을 읽어 본 설명이다. 표 청크에 앞 문단을 붙이는 식으로 고쳐서 확인한 것은 아니다. 12회차에서 실패 건의 청크를 다시 만들어 읽었다. 정답 청크는 이미 섹션 헤더와 표 앞 문단을 포함하고 있어 앞 문단을 붙이는 수정은 해당하지 않았고, 청커는 고치지 않았다.

#### 결론

- 조직 문서 셋에서 청킹 `v2` + 규칙 문맥은 기본 청킹보다 청크 recall@5 +6.1%p(+2.7 ~ +9.6), 1위 적중 +17.3%p다. 긴 문서와 커밋에서 오르고 표에서 내린다.
- 하이브리드는 단독 검색보다 높고 질문 표현이 바뀌어도 안정적이다.
- 토큰화 교체는 근거가 부족하다. 기본값은 `current`로 둔다.
- 남은 문제는 Git 커밋(58.1%), 표(85.7%), 여러 문서를 묶는 질문(73.7%)이다. 상위 10건 안에는 95.0%가 들어 있으므로 다음 단계는 후보를 넓게 가져와 다시 정렬하는 리랭킹이다.

### 9회차 (조직 문서 셋, 로컬 리랭커와 후보 수) - 로컬 환경 기준

8회차에서 상위 5건에는 89.5%, 상위 10건에는 95.0%의 정답 청크가 들어 있었다. 후보를 넓게 가져와 로컬 CrossEncoder로 다시 정렬하면 그 차이를 얼마나 회수하는지, 후보를 몇 건까지 늘릴 가치가 있는지, 청킹 개선과 겹치는 효과인지를 측정했다.

- 실행일: 2026-12-18 ~ 2026-12-19
- 원본 파일: `data/eval/org-rerank-{v2rule-c10,v2rule-c20,v2rule-c30,v1-c20}-20261218.jsonl` (각 `.meta.json` 포함, 순위 목록 깊이 180). 리랭크 없는 기준은 8회차의 `org-bge-m3-{v1,v2rule}-20261218.jsonl`
- 데이터셋: 8회차와 같다. `dataset_sha256` `1ce81270…697fb6`, 코드 `492689e`
- 임베딩: `BAAI/bge-m3`. 리랭커: `BAAI/bge-reranker-v2-m3`(`RERANK_PROVIDER=local`, 배치 16, 최대 길이 512토큰, Apple M4 Pro MPS). API 호출 0건
- 검색: 하이브리드로 후보 N건을 가져와(후보 풀은 N의 3배) 리랭커가 상위 5건을 고른다
- 조건 네 가지: 청킹 `v2` + 규칙 문맥에서 후보 10 / 20 / 30건, 기본 청킹(`v1`)에서 후보 20건
- 명령: 조건마다 `RERANK_ENABLED=true RERANK_PROVIDER=local RERANK_CANDIDATES=<N>`을 주고 `--live --rerank --dump-ranks 180`을 한 번 실행했다. 차이와 신뢰구간은 `scripts/eval/rag_stats.py`의 `--b-variant reranked`로 계산했다
- 집계 대상과 신뢰구간: 8회차와 같다(개발용 837건, 씨앗 280개, 씨앗 단위 부트스트랩 10,000회). 확인용 589건은 집계하지 않았다
- 비교 기준: 리랭크 없는 현재 구성(후보 풀 15, 상위 5건)이다. 리랭크 실행 파일 안에 함께 기록된 기준선은 후보 풀이 커진 상태의 상위 5건이라 88.3%(후보 10) / 87.7%(후보 20, 30)로 더 낮다. 이 값은 비교에 쓰지 않았다

#### 후보 수별 (청킹 `v2` + 규칙 문맥)

"후보 안 정답"은 리랭커에 넘긴 후보 N건 안에 정답 청크가 있는 비율로, 리랭크 후 recall@5의 상한이다. 지연은 질문 한 건의 리랭크 시간이다.

| 조건 | 후보 안 정답 | 청크 recall@5 | 청크 MRR | 청크 hit@1 | 지연 p50 | 지연 p95 |
| --- | --- | --- | --- | --- | --- | --- |
| 리랭크 없음 | - | 89.5% | 0.763 | 67.0% | - | - |
| 후보 10 | 94.3% | 92.9% | 0.875 | 82.6% | 733ms | 813ms |
| 후보 20 | 96.1% | 94.1% | 0.883 | 83.3% | 1,366ms | 1,570ms |
| 후보 30 | 96.7% | 94.5% | 0.887 | 83.6% | 1,776ms | 2,104ms |

| 비교 | 청크 recall@5 | 개선/악화 | 청크 hit@1 | 개선/악화 |
| --- | --- | --- | --- | --- |
| 리랭크 없음 → 후보 10 | +3.4%p (+1.1 ~ +5.7) | 49 / 14 | +15.5%p (+11.0 ~ +20.1) | 172 / 42 |
| 리랭크 없음 → 후보 20 | +4.6%p (+2.2 ~ +7.2) | 61 / 14 | +16.2%p (+11.6 ~ +20.9) | 178 / 42 |
| 리랭크 없음 → 후보 30 | +5.0%p (+2.6 ~ +7.5) | 64 / 13 | +16.6%p (+11.9 ~ +21.2) | 181 / 42 |
| 후보 10 → 후보 20 | +1.2%p (+0.1 ~ +2.4) | 19 / 7 | +0.7%p (-0.1 ~ +1.7) | 10 / 4 |
| 후보 20 → 후보 30 | +0.4%p (-0.3 ~ +1.1) | 7 / 3 | +0.4%p (-0.1 ~ +1.0) | 4 / 1 |

#### 청킹과 리랭킹 (후보 20)

| 조건 | 후보 안 정답 | 청크 recall@5 | 청크 MRR | 청크 hit@1 |
| --- | --- | --- | --- | --- |
| 기본 청킹(`v1`), 리랭크 없음 | - | 83.4% | 0.635 | 49.7% |
| 기본 청킹(`v1`) + 리랭크 | 94.1% | 87.7% | 0.745 | 64.0% |
| 청킹 `v2` + 규칙 문맥, 리랭크 없음 | - | 89.5% | 0.763 | 67.0% |
| 청킹 `v2` + 규칙 문맥 + 리랭크 | 96.1% | 94.1% | 0.883 | 83.3% |

| 비교 | 청크 recall@5 | 개선/악화 | 청크 hit@1 | 개선/악화 |
| --- | --- | --- | --- | --- |
| `v1` → `v1` + 리랭크 | +4.3%p (+1.1 ~ +7.5) | 77 / 42 | +14.3%p (+9.2 ~ +19.6) | 187 / 67 |
| `v1` + 리랭크 → `v2` + 규칙 문맥 + 리랭크 | +6.4%p (+3.3 ~ +9.7) | 79 / 20 | +19.2%p (+14.2 ~ +24.3) | 195 / 34 |
| `v2` + 규칙 문맥(리랭크 없음) → `v1` + 리랭크 | -1.8%p (-5.5 ~ +1.7) | 59 / 73 | -3.0%p (-9.6 ~ +3.5) | 156 / 181 |

#### 유형별 (청킹 `v2` + 규칙 문맥, 리랭크 없음 → 후보 20)

| 유형 | 채점 n(씨앗) | 청크 recall@5 | recall 차이 (95% 구간) | 청크 hit@1 | hit@1 차이 (95% 구간) |
| --- | --- | --- | --- | --- | --- |
| single_doc | 282(94) | 97.2% → 99.6% | +2.5%p (+0.4 ~ +5.3) | 78.7% → 97.5% | +18.8%p (+12.8 ~ +25.2) |
| table_lookup | 147(49) | 85.7% → 97.3% | +11.6%p (+5.4 ~ +18.4) | 55.1% → 81.6% | +26.5%p (+15.6 ~ +37.4) |
| long_doc_section | 95(32) | 100.0% → 100.0% | +0.0%p | 90.5% → 100.0% | +9.5%p (+1.1 ~ +19.8) |
| plain_text | 95(32) | 94.7% → 96.8% | +2.1%p (-2.1 ~ +6.2) | 63.2% → 84.2% | +21.1%p (+4.3 ~ +37.6) |
| git_commit | 86(29) | 58.1% → 67.4% | +9.3%p (-4.7 ~ +23.3) | 24.4% → 40.7% | +16.3%p (-2.3 ~ +33.7) |
| cross_doc | 57(19) | 73.7% → 90.4% | +16.7%p (+7.9 ~ +25.4) | 71.9% → 87.7% | +15.8%p (-5.3 ~ +36.8) |
| distractor | 48(16) | 93.8% → 95.8% | +2.1%p (+0.0 ~ +6.2) | 54.2% → 43.8% | -10.4%p (-35.4 ~ +16.7) |
| code_block | 27(9) | 100.0% → 77.8% | -22.2%p (-55.6 ~ +0.0) | 88.9% → 77.8% | -11.1%p (-33.3 ~ +0.0) |

#### 문서에 답이 없는 질문 (리랭커 1위 점수)

8회차와 같은 방법으로, 1위 청크의 벡터 유사도 대신 리랭커가 1위에 준 점수(0~1)를 썼다. 개발용 답이 있는 질문 837건, 답이 없는 질문 57건이다.

| 조건 | 답이 있는 질문 중앙값 | 답이 없는 질문 중앙값 | AUROC | 답이 있는 질문 95%를 통과시키는 기준에서 걸러지는 비율 |
| --- | --- | --- | --- | --- |
| 벡터 유사도, 청킹 `v2` + 규칙 문맥 (8회차) | 0.683 | 0.561 | 0.797 | 56.1% (32/57) |
| 리랭커 점수, 청킹 `v2` + 규칙 문맥, 후보 20 | 0.982 | 0.072 | 0.876 | 54.4% (31/57) |
| 리랭커 점수, 기본 청킹(`v1`), 후보 20 | 0.955 | 0.009 | 0.846 | 59.6% (34/57) |

- 답이 없는 질문 57건의 리랭커 점수는 양쪽으로 갈린다(청킹 `v2` + 규칙 문맥, 후보 20). 0.05 미만 27건, 0.5 이상 25건, 그 사이 5건이다.
- 점수가 0.5 이상인 25건은 관련 문서는 있는데 묻는 사실만 없는 질문이다. 예: "2027년 설 연휴에도 고객센터 채팅은 몇 시부터 몇 시까지 운영하나요?"(0.993), "소비자원에 들어온 환불 조정 신청 27건 중 실제로 조정이 성립된 건은 몇 건인가요?"(0.983).
- 답이 있는 질문 가운데 기준 아래로 떨어지는 5%(41건)는 표 조회 15건, 커밋 14건에 몰려 있다.

#### 읽는 법

- **리랭킹은 recall보다 1위 적중을 크게 올린다.** 후보 20건에서 청크 recall@5 +4.6%p(+2.2 ~ +7.2), 1위 적중 +16.2%p(+11.6 ~ +20.9)다. 정답 청크가 상위 5건 안에 이미 있던 질문에서도 순서가 앞으로 당겨진다.
- **후보는 20건까지가 확인된다.** 10 → 20은 +1.2%p(+0.1 ~ +2.4)이고, 20 → 30은 +0.4%p(-0.3 ~ +1.1)로 구간이 0을 포함한다. 지연은 후보 수에 거의 비례해 733ms → 1,366ms → 1,776ms로 늘어난다.
- **리랭커는 후보 안에 있는 정답의 대부분을 상위 5건으로 올린다.** 청킹 `v2` + 규칙 문맥의 후보 20건 안에 정답이 96.1% 있고 리랭크 후 94.1%가 상위 5건에 든다. 후보 풀을 키우기만 하면 8회차처럼 상위 5건 recall이 내려가는데(87.7%), 다시 정렬하면 그 손실이 없어진다.
- **청킹 개선과 리랭킹은 서로를 대신하지 못한다.** 기본 청킹에 리랭킹만 붙인 87.7%는 리랭킹 없는 청킹 `v2` + 규칙 문맥 89.5%와 차이가 확인되지 않는다(-1.8%p, -5.5 ~ +1.7). 둘을 함께 쓰면 94.1%로, 기본 청킹 + 리랭킹보다 +6.4%p(+3.3 ~ +9.7)다.
- **기본 청킹에서는 리랭커가 후보 안의 정답을 더 많이 놓친다.** 후보 20건 안에 정답이 94.1% 있는데 상위 5건에는 87.7%만 든다(청킹 `v2` + 규칙 문맥은 96.1% → 94.1%). 내린 질문도 42건으로 많다. 기본 청킹의 청크는 평균 약 840자로 여러 주제가 섞여 있다.
- **8회차에서 약했던 표와 여러 문서 질문이 가장 크게 오른다.** 표 조회 85.7% → 97.3%(+11.6%p), 여러 문서를 묶는 질문 73.7% → 90.4%(+16.7%p)로 둘 다 구간이 0 위다. 청킹 `v2`에서 생긴 표 질문 하락을 리랭킹이 회수한다.
- **Git 커밋은 여전히 가장 약하다.** 58.1% → 67.4%로 오르지만 구간이 0을 포함한다(-4.7 ~ +23.3).
- **코드 블록 질문은 내려갔다.** 27건 중 6건(씨앗 2개)에서 정답 청크가 상위 5건 밖으로 밀렸고 오른 질문은 없다. 정답이 설정값이나 의사 코드로만 된 청크이고, 리랭커가 같은 문서의 다른 절이나 같은 주제를 문장으로 설명한 다른 문서의 청크에 더 높은 점수를 줬다(상위 5건의 점수가 0.93~0.99로 붙어 있다). 씨앗 9개라 구간은 넓다(-55.6 ~ +0.0).
- **개정 전후 문서가 섞인 질문은 1위 적중이 내려갔다.** 54.2% → 43.8%(오른 질문 9, 내린 질문 14)이고 구간이 0을 포함한다. 내린 14건 중 12건은 개정 전 문서의 청크가 1위, 개정 후 문서의 청크가 2위이고 두 점수의 차이가 0.02 이하다. 리랭커는 질문과 청크의 관련성만 보므로 어느 쪽이 최신인지 알 수 없다.
- **리랭커 점수도 답이 없는 질문을 다 가리지 못한다.** AUROC는 0.797 → 0.876으로 오르지만, 답이 있는 질문 95%를 통과시키는 기준에서 걸러지는 수는 31/57로 벡터 유사도(32/57)와 같다. 주제가 아예 다른 질문 27건은 점수가 0.05 미만이라 쉽게 걸러지고, 관련 문서는 있는데 사실만 없는 25건은 답이 있는 질문과 같은 점수대다. 검색 점수는 "관련 문서가 있는가"까지만 가른다. "그 문서에 답이 있는가"는 답변 생성 단계에서 판단해야 한다.

#### 한계

- 임베딩과 리랭커 모두 운영 구성과 다르다. 운영은 `gemini-embedding-2`를 쓰고 리랭크가 꺼져 있으며, 켜면 기본 제공자는 언어 모델(`RERANK_PROVIDER=llm`)이다. 운영 기본값 전환의 근거로는 쓰지 않는다.
- 지연은 Apple M4 Pro MPS에서 잰 값이다. 운영 서버의 CPU나 다른 GPU에서는 다르다.
- 조건당 1회 실행이다. 청킹 `v2` + 규칙 문맥의 세 조건은 데이터 수정 전에 한 번 더 수집한 결과가 있고, 리랭크 결과 순서가 1,483건 모두 같았다.
- 후보 수를 늘리면 후보 풀도 같이 커진다(N의 3배). 후보 수의 효과와 후보 풀의 효과를 따로 재지는 않았다.
- 기본 청킹에서 리랭커가 정답을 더 놓치는 원인은 확인하지 않았다. 긴 청크가 리랭커의 최대 길이(512토큰)에서 잘렸을 가능성이 있다.
- 코드 블록과 개정 문서의 하락은 해당 질문을 읽어 본 설명이고, 씨앗이 각각 9개, 16개다.
- 확인용 589건은 집계하지 않았다.

#### 결론

- 청킹 `v2` + 규칙 문맥에 로컬 리랭커(후보 20)를 더하면 청크 recall@5 89.5% → 94.1%, 1위 적중 67.0% → 83.3%다. 기본 청킹(83.4%, 49.7%)에서 시작하면 +10.7%p, +33.6%p다.
- 후보는 20건으로 둔다. 30건은 지연이 0.4초 늘고 차이가 확인되지 않는다.
- 청킹 개선과 리랭킹은 함께 써야 한다. 리랭킹만으로는 청킹 개선 효과를 대신하지 못한다.
- `RERANK_ENABLED` 기본값은 바꾸지 않는다.
- 남은 문제는 Git 커밋(67.4%), 설정값·코드만 있는 청크, 개정 전후 문서의 구분, 관련 문서는 있지만 답이 없는 질문이다. 앞의 셋은 쿼리 변환과 청크 구성에서, 마지막은 답변 품질 평가의 거절 지표에서 본다.

### 10회차 (조직 문서 셋, 질의 변환: 다중 질의와 가상 문서) - 로컬 환경 기준

질문을 검색 전에 바꿔 쓰면 정답 청크를 더 잘 찾는지 측정했다. 다중 질의(`multi_query`)는 표현만 바꾼 질의 3개를 원래 질문과 함께 검색해 RRF로 합치고, 가상 문서(`hyde`)는 질문에 답하는 단락을 만들어 그 임베딩으로 벡터 검색을 한다(BM25는 원래 질문).

- 실행일: 2026-12-19
- 원본 파일: `data/eval/org-qt-{v2rule-mq,v2rule-hyde,v2rule-mq-c20}-20261219.jsonl` (각 `.meta.json` 포함). 질의 변환 출력은 `data/eval/offline/qt/org-tune-transform-haiku.jsonl`(sha256 `e4f0e66c…a1de2781`). 비교 기준은 8회차의 `org-bge-m3-v2rule-20261218.jsonl`과 9회차의 `org-rerank-v2rule-c20-20261218.jsonl`
- 데이터셋: 8회차와 같다. `dataset_sha256` `1ce81270…697fb6`, 코드 `12f2fe6`
- 청킹: `v2` + 규칙 문맥. 임베딩 `BAAI/bge-m3`, 리랭커 `BAAI/bge-reranker-v2-m3`(후보 20건)
- 질의 변환 출력: API 키가 없어 `--query-transform-file`로 실행했다. 앱의 시스템 프롬프트(`app/core/rag/query_transform.py`, 변형 3개)를 그대로 써서 스크립트 밖의 모델 세션에서 개발용 894건의 출력을 만들고, 앱의 파싱 코드가 그 출력을 읽게 했다. 파일의 모델 라벨은 `claude-haiku-5-5`로, 앱 기본값(`QUERY_TRANSFORM_MODEL=gemini-2.5-flash-lite`)과 다른 모델이다
- 생성 결과: 894건 모두 적용됐다. 다중 질의는 873건이 변형 3개, 21건이 2개다(모델이 원래 질문을 그대로 되풀이한 줄은 앱의 파서가 버린다). 가상 문서 단락은 중앙값 109자, 최대 176자다
- 명령: `QUERY_TRANSFORM_MODE=multi_query|hyde`와 `--live --query-transform --query-transform-file <파일>`. 리랭크 조합은 `RERANK_ENABLED=true RERANK_PROVIDER=local RERANK_CANDIDATES=20 --rerank --dump-ranks 180`을 더했다
- 집계 대상과 신뢰구간: 8회차와 같다(개발용 837건, 씨앗 280개, 씨앗 단위 부트스트랩 10,000회). 확인용 589건은 변환 출력을 만들지 않았고 집계하지 않았다

#### 전체

| 조건 | 청크 recall@5 | 청크 MRR | 청크 hit@1 |
| --- | --- | --- | --- |
| 변환 없음 | 89.5% | 0.763 | 67.0% |
| 다중 질의 | 90.6% | 0.775 | 67.3% |
| 가상 문서 | 89.2% | 0.723 | 60.5% |
| 리랭크 20 (변환 없음) | 94.1% | 0.883 | 83.3% |
| 다중 질의 + 리랭크 20 | 94.7% | 0.890 | 84.0% |

| 비교 | 청크 recall@5 | 개선/악화 | 청크 hit@1 | 개선/악화 |
| --- | --- | --- | --- | --- |
| 변환 없음 → 다중 질의 | +1.1%p (-0.5 ~ +2.8) | 27 / 19 | +0.2%p (-2.6 ~ +3.1) | 60 / 58 |
| 변환 없음 → 가상 문서 | -0.3%p (-2.1 ~ +1.6) | 25 / 27 | -6.6%p (-9.7 ~ -3.5) | 32 / 87 |
| 다중 질의 → 가상 문서 | -1.4%p (-3.5 ~ +0.6) | 26 / 36 | -6.8%p (-10.5 ~ -3.1) | 53 / 110 |
| 리랭크 20 → 다중 질의 + 리랭크 20 | +0.7%p (-0.2 ~ +1.7) | 10 / 4 | +0.7%p (-0.1 ~ +1.7) | 8 / 2 |

#### 유형별 (리랭크 없음, 청크 recall@5 / 청크 hit@1)

| 유형 | n | 변환 없음 | 다중 질의 | 가상 문서 |
| --- | --- | --- | --- | --- |
| single_doc | 282 | 97.2% / 78.7% | 97.2% / 77.7% | 97.2% / 77.0% |
| table_lookup | 147 | 85.7% / 55.1% | 93.2% / 61.2% | 89.1% / 51.0% |
| long_doc_section | 95 | 100.0% / 90.5% | 100.0% / 92.6% | 100.0% / 87.4% |
| plain_text | 95 | 94.7% / 63.2% | 92.6% / 55.8% | 87.4% / 38.9% |
| git_commit | 86 | 58.1% / 24.4% | 59.3% / 25.6% | 55.8% / 17.4% |
| cross_doc | 57 | 73.7% / 71.9% | 71.9% / 68.4% | 74.6% / 66.7% |
| distractor | 48 | 93.8% / 54.2% | 100.0% / 62.5% | 97.9% / 39.6% |
| code_block | 27 | 100.0% / 88.9% | 88.9% / 81.5% | 96.3% / 81.5% |

신뢰구간이 0을 포함하지 않는 유형별 차이는 다음 셋이다.

- 다중 질의, table_lookup: 청크 recall@5 +7.5%p (+2.7 ~ +12.9, 개선 12 / 악화 1), 청크 hit@1 +6.1%p (+0.7 ~ +12.2)
- 가상 문서, plain_text: 청크 recall@5 -7.4%p (-14.9 ~ -1.0, 개선 1 / 악화 8)
- 가상 문서, plain_text: 청크 hit@1 -24.2%p (-37.2 ~ -12.6, 개선 0 / 악화 23)

리랭크와 함께 쓰면 table_lookup의 차이는 97.3% → 99.3%(+2.0%p, 0.0 ~ +5.4)로 줄어든다.

#### 읽는 법

- **다중 질의는 전체 효과가 확인되지 않는다.** 청크 recall@5 차이가 +1.1%p이고 신뢰구간이 0을 포함한다. 837건 중 27건이 나아지고 19건이 나빠져 서로 상쇄된다.
- **다중 질의는 표 조회에서만 이득이 확인된다.** 표의 행은 질문과 겹치는 낱말이 적어 표현을 바꾼 질의 중 하나가 행의 낱말과 맞은 것으로 보이지만, 케이스 단위로 확인하지는 않았다. 이 이득의 대부분은 리랭커가 이미 회수한다. 리랭크 20에서 표 조회가 97.3%이고 다중 질의를 더해도 +2.0%p다.
- **가상 문서는 순위를 떨어뜨린다.** 청크 recall@5는 같고 청크 hit@1이 6.6%p 내려간다. 모델이 사내 문서의 값을 모르기 때문에 가상 문서는 "제안된 기준 값은 테스트 보고서에 정리되어 있다"처럼 값이 빠진 일반적인 단락이 된다. 837건 중 정답 문구가 들어 있는 단락은 한 건도 없다. 이 단락의 임베딩은 같은 주제의 여러 청크와 비슷해져 정답 청크를 앞세우지 못한다. 수치를 묻는 plain_text 질문에서 hit@1이 63.2%에서 38.9%가 됐다.
- **리랭커가 있으면 다중 질의의 추가 이득이 없다.** +0.7%p, 신뢰구간이 0을 포함하고 837건 중 달라진 것이 14건이다. 질문 한 건에 변환 모델 호출 1회와 검색 4회가 더해지는 비용에 비해 얻는 것이 없다.
- **code_block은 다중 질의에서 3건이 빠졌다.** 27건 중 3건(씨앗 `product-s006` 하나의 질문 3개)이고 신뢰구간이 0을 포함한다. 방향만 기록한다.

#### 한계

- 변환 출력을 만든 모델이 앱 기본값과 다르다. 더 작은 모델이나 다른 계열 모델에서는 변형의 품질과 원문 반복 비율이 달라질 수 있다.
- 한 세션이 질문 60건 안팎을 이어서 처리했고 두 방식의 출력을 같은 세션이 함께 만들었다. 같은 씨앗의 질문은 서로 다른 묶음에 넣었다. 묶음 하나(60건)는 줄바꿈이 이중으로 이스케이프돼 저장돼 병합할 때 바로잡았다.
- 변환 지연은 재지 못했다(파일 조회라 0에 가깝다). 운영에서는 질문마다 모델 호출 1회의 지연과 비용이 더해진다.
- 조건당 1회 생성, 1회 실행이다.
- 가상 문서는 벡터 쪽만 바꾸는 구현 하나만 쟀다. 단락 길이나 프롬프트를 바꾼 변형은 재지 않았다.
- 멀티턴 질의 재구성(`query_rewriter`)과의 조합은 재지 않았다. 케이스가 모두 단일 턴이다.
- 확인용으로는 집계하지 않았다.

#### 결론

- 다중 질의와 가상 문서 모두 이 문서 셋에서는 켤 근거가 없다. `QUERY_TRANSFORM_MODE` 기본값 `off`를 유지한다.
- 가상 문서는 1위 적중을 6.6%p 떨어뜨린다. 사내 고유 정보를 묻는 질문에는 맞지 않는다.
- 다중 질의의 이득은 표 조회에 한정되고 리랭커와 겹친다. 표 조회는 질의 변환보다 표 청크의 구성(행 단위 문맥)을 고치는 쪽이 비용이 낮다.
- 검색 구성의 최종 후보는 9회차와 같다: 청킹 `v2` + 규칙 문맥 + 리랭커 후보 20건.

### 11회차 (조직 문서 셋, 답변 품질: 기준선과 최종 검색 구성) - 로컬 환경 기준

10회차까지는 정답 청크가 상위 5건에 들어오는지를 쟀다. 이번에는 검색 구성을 바꿨을 때 최종 답변이 실제로 나아지는지를 쟀다. 기본 청킹에 리랭크가 없는 구성(기준선)과 청킹 `v2` + 규칙 문맥 + 로컬 리랭커 후보 20건(최종)을 같은 질문 299건으로 비교했다.

- 실행일: 2026-12-19
- 원본 파일: `data/eval/org-answer-{v1,v2rule-c20}-20261219.jsonl` (각 `.meta.json`, 리포트 `.report.txt` 포함). 프롬프트는 `data/eval/offline/ans/prompts-{v1,v2rule-c20}.jsonl`, 답변은 `answers-{v1,v2rule-c20}.jsonl`
- 데이터셋: 8회차와 같다. `dataset_sha256` `1ce81270…697fb6`, 코드 `12f2fe6`
- 질문: 개발용 씨앗 질문 299건(정답이 있는 280건, 문서에 답이 없는 19건). 증강 질문과 확인용은 수집하지 않았다
- 검색: 임베딩 `BAAI/bge-m3`, 리랭커 `BAAI/bge-reranker-v2-m3`. 9회차와 같은 설정이다
- 답변 생성: API 키가 없어 오프라인 생성으로 실행했다(`docs/rag-eval-org-dataset.md`의 "오프라인 생성"). `--export-prompts`로 파이프라인이 메인 모델에 보내는 시스템 프롬프트와 질문을 그대로 내보내고, 스크립트 밖의 모델 세션에서 답변을 만들어 `--answers-file`로 다시 넣어 채점했다. 답변 파일의 모델 라벨은 `claude-sonnet-5-5`로, 운영 기본값(`MAIN_MODEL=claude-sonnet-4-6`)과 다른 모델이다
- 생성 절차: 프롬프트를 조건별로 12건씩 25묶음으로 나누고(팀이 섞이도록 배열), 한 세션이 한 묶음을 순서대로 처리했다. 각 문항은 그 문항의 시스템 프롬프트와 컨텍스트만으로 답하도록 지시했다. 두 조건은 서로 다른 세션에서 만들었다
- 역할 프롬프트: `developer`. 대화 이력 없음, 전체 권한
- 그라운딩 판정 모델은 호출하지 않았다. 유사도 임계치 검사는 그대로 수행했고 299건 모두 통과했다(`is_groundable` 참). 따라서 거절은 모두 생성 단계의 거절(soft)이다
- 신뢰구간: 질문 단위 부트스트랩 10,000회(`scripts/eval/rag_stats.py --metrics`). 씨앗 질문만 썼으므로 질문 하나가 씨앗 하나다

#### 전체 (정답이 있는 280건)

| 지표 | 기준선 | 최종 | 차이 (95% 신뢰구간) | 개선 / 악화 |
| --- | --- | --- | --- | --- |
| 사실 recall | 79.3% | 89.9% | +10.6%p (+6.4 ~ +15.0) | 42 / 10 |
| 필수 사실 전부 포함 | 77.5% | 87.5% | +10.0%p (+5.7 ~ +14.6) | 37 / 9 |
| 잘못된 거절 | 13.2% | 3.6% | -9.6%p (-13.6 ~ -5.7) | - |
| 컨텍스트 적중 | 83.9% | 94.6% | +10.7%p (+6.4 ~ +15.0) | 34 / 4 |
| 인용 문서 적중 | 93.2% | 97.1% | +3.9%p (+1.4 ~ +6.8) | 14 / 3 |
| 미지원 숫자(답변한 것 중) | 5.0% | 3.3% | -1.7%p (-4.6 ~ +0.8) | - |

문서에 답이 없는 19건은 두 조건 모두 19건 전부 거절했다.

미지원 숫자의 기준선 값은 두 조건이 모두 답변한 240건 기준이다. 기준선에서 답변한 243건 전체로는 5.8%다.

#### 컨텍스트 적중 여부로 나눈 답변

| 조건 | 컨텍스트 적중 시 전부 포함 | 컨텍스트 미적중 시 전부 포함 | 미적중 시 거절 |
| --- | --- | --- | --- |
| 기준선 | 91.1% (214 / 235) | 6.7% (3 / 45) | 80.0% (36 / 45) |
| 최종 | 91.3% (242 / 265) | 20.0% (3 / 15) | 60.0% (9 / 15) |

두 조건 모두 컨텍스트가 적중한 231건만 보면 전부 포함이 90.9%와 90.5%로 같다(차이 -0.4%p, -3.5 ~ +2.2).

기준선에서 실패했다가 최종에서 전부 포함이 된 37건 중 32건은 컨텍스트가 미적중에서 적중으로 바뀐 질문이다.

#### 유형별 (사실 recall, 컨텍스트 적중)

| 유형 | n | 사실 recall 기준선 → 최종 | 차이 (95% 신뢰구간) | 컨텍스트 적중 기준선 → 최종 |
| --- | --- | --- | --- | --- |
| single_doc | 94 | 86.7% → 97.9% | +11.2%p (+5.3 ~ +18.1) | 89.4% → 100.0% |
| table_lookup | 49 | 85.7% → 92.9% | +7.1%p (-2.0 ~ +17.3) | 89.8% → 98.0% |
| long_doc_section | 32 | 71.9% → 95.3% | +23.4%p (+9.4 ~ +39.1) | 75.0% → 100.0% |
| plain_text | 32 | 82.8% → 78.1% | -4.7%p (-12.5 ~ 0.0) | 96.9% → 96.9% |
| git_commit | 29 | 48.3% → 67.2% | +19.0%p (-1.7 ~ +39.7) | 41.4% → 65.5% |
| cross_doc | 19 | 76.8% → 87.7% | +11.0%p (+1.3 ~ +21.9) | 94.7% → 100.0% |
| distractor | 16 | 84.4% → 90.6% | +6.2%p (-12.5 ~ +25.0) | 93.8% → 93.8% |
| code_block | 9 | 77.8% → 88.9% | +11.1%p (0.0 ~ +33.3) | 77.8% → 77.8% |

#### 읽는 법

- **답변 품질 개선은 검색 개선에서 나왔다.** 필수 사실을 모두 담은 답변이 77.5%에서 87.5%가 됐고, 같은 기간 컨텍스트 적중이 83.9%에서 94.6%가 됐다. 컨텍스트에 정답이 있을 때 답변이 맞는 비율은 두 조건에서 91%로 같다. 생성 모델은 그대로이고 모델에 넘기는 청크가 달라졌을 뿐이다.
- **검색이 놓치면 모델은 지어내기보다 거절한다.** 기준선에서 컨텍스트에 정답이 없던 45건 중 36건이 거절이었다. 잘못된 거절이 13.2%에서 3.6%로 준 것도 검색 개선의 결과다. 문서에 답이 없는 질문은 두 조건 모두 전부 거절했으므로, 거절이 줄면서 없는 답을 만들어 내는 쪽으로 옮겨 간 것은 아니다.
- **긴 문서와 단일 문서 질문에서 차이가 크다.** long_doc_section은 컨텍스트 적중이 75.0%에서 100.0%로, 사실 recall이 71.9%에서 95.3%로 올랐다. 8회차에서 청킹 `v2` + 규칙 문맥으로 청크 recall@5가 75.8%에서 100.0%가 된 유형이다.
- **커밋 질문은 여전히 약하다.** 사실 recall 67.2%, 잘못된 거절 24.1%다. 컨텍스트 적중이 65.5%에 머물러 검색 단계의 한계가 그대로 답변에 나타난다. 29건이라 차이의 신뢰구간이 0을 포함한다.
- **컨텍스트가 적중했는데 사실이 빠진 답변이 9% 남는다.** 최종 조건에서 22건이다. 악화로 집계된 9건을 읽어 보니 최소 4건은 답이 맞는데 표현이 기준 사실과 달랐다(`15곳 가운데 11곳`을 `15곳 중 11곳`으로, `2027-02-22`를 `2027년 2월 22일`로 쓴 경우 등). 사실 비교가 부분 문자열 일치라 생기는 과소 집계이고, 두 조건에 같은 방향으로 작용한다.
- **컨텍스트 글자 수가 줄었다.** 인용 청크의 글자 수 중앙값이 5,062자에서 2,782자가 됐다. 청킹 `v2`의 청크가 더 짧기 때문이다. 정답은 더 자주 들어 있고 프롬프트는 짧아졌다.

#### 한계

- 운영의 호출 경로가 아니다. 답변은 스크립트 밖의 모델 세션에서 만들었고, 최대 토큰 수와 생성 설정을 맞추지 못했다. 모델도 운영 기본값과 다르다. 절대값(87.5% 등)을 운영 품질로 읽으면 안 되고, 같은 방식으로 만든 두 조건의 차이로 읽어야 한다.
- 한 세션이 12문항을 이어서 처리했다. 다른 문항의 컨텍스트에서 본 내용이 답에 섞일 수 있다. 자기 컨텍스트에 없는 숫자가 같은 묶음의 다른 문항 프롬프트에 있는 비율을 무작위로 고른 다른 묶음과 비교했더니 기준선 29개 중 16개 대 16개, 최종 21개 중 11개 대 10개로 차이가 없었다. 컨텍스트 미적중인데 전부 포함으로 집계된 3건(기준선)은 같은 문서의 다른 청크에 있는 상수에서 값을 계산한 답이었다. 숫자가 아닌 내용의 혼입은 이 방법으로 확인하지 못한다.
- 그라운딩 판정 모델을 껐다. 운영에서는 판정 모델이 답변 생성 전에 걸러 내는 질문이 있을 수 있어 `is_groundable`과 거절 비율이 다를 수 있다.
- 조건당 1회 생성이다. 다시 만들면 답변이 달라진다. 저장한 답변 파일로 채점은 재현된다.
- 기준선 조건에서 두 묶음(24건)은 첫 시도에 출력 파일이 만들어지지 않아 새 세션에서 다시 생성했다.
- 정답이 있는 질문이 280건이고 유형별로는 9~94건이다. code_block(9건), distractor(16건), cross_doc(19건)의 수치는 방향만 참고할 수 있다.
- 청킹과 리랭킹을 한꺼번에 바꾼 비교다. 각각이 답변 품질에 얼마나 기여했는지는 가르지 않았다(검색 지표 기준의 분해는 9회차에 있다).
- 사실 비교는 문자열 일치다. 표현이 다른 정답을 누락으로 세고, 답변의 논리나 문장 품질은 재지 않는다.
- 확인용 질문으로는 수집하지 않았다.

#### 결론

- 검색 구성을 기본 청킹에서 청킹 `v2` + 규칙 문맥 + 리랭커 후보 20건으로 바꾸면 필수 사실을 모두 담은 답변이 77.5%에서 87.5%로 늘고(+10.0%p, +5.7 ~ +14.6), 답할 수 있는 질문을 거절하는 비율이 13.2%에서 3.6%로 준다.
- 컨텍스트에 정답이 있으면 답변은 두 조건 모두 91% 맞는다. 남은 개선 여지는 생성보다 검색에 있고, 유형으로는 커밋 질문이다.
- 운영 호출 경로와 운영 모델로 잰 값이 아니므로 기본값 전환의 근거로 쓰기 전에 API 경로에서 다시 재야 한다.

### 12회차 (조직 문서 셋, 리랭커 후보 풀 배수와 커밋 본문 문맥) - 로컬 환경 기준

11회차까지의 최종 후보(청킹 `v2` + 규칙 문맥 + 리랭커 후보 20건)에서 가장 약한 유형은 Git 커밋이었고(청크 recall@5 67.4%), 8회차는 표 질문 하락의 대책으로 표 청크에 앞 문단을 붙이는 방법을 남겨 두었다. 확인용 질문을 쓰기 전에 두 유형의 실패 건을 다시 읽어 원인을 확인하고, 원인에 맞는 변경 두 가지를 쟀다.

- 실행일: 2026-12-20
- 원본 파일: `data/eval/org-rerank-v2rule-c20-{p1,body,p1-body}-20261220.jsonl`, 리랭크 없는 `org-bge-m3-v2rule-body-20261220.jsonl`, 접근 제어 질문 `org-acl-rerank-v2rule-c20-p1-20261220.jsonl` (각 `.meta.json` 포함, 순위 목록 깊이 180). 기준은 9회차의 `org-rerank-v2rule-c20-20261218.jsonl`
- 데이터셋: 8회차와 같다. `dataset_sha256` `1ce81270…697fb6`, 코드 `aca9827`
- 임베딩 `BAAI/bge-m3`, 리랭커 `BAAI/bge-reranker-v2-m3`. 9회차와 같은 설정이고 API 호출 0건
- 고정 조건: `CHUNKER_VERSION=v2`, `CHUNK_CONTEXT_BM25=true`, `CHUNK_CONTEXT_MODE=rule`, `RERANK_ENABLED=true`, `RERANK_PROVIDER=local`, `RERANK_CANDIDATES=20`
- 바꾼 조건: `HYBRID_OVERFETCH_FACTOR` 3(기존) / 1, `GIT_CHUNK_CONTEXT_BODY` false(기존) / true
- 명령: 조건마다 `--live --rerank --dump-ranks 180`을 한 번 실행했다(실행당 36~40분). 차이와 신뢰구간은 `scripts/eval/rag_stats.py --a-variant reranked --b-variant reranked`, 후보 안 정답은 `--a-variant recorded --top-k 20`으로 계산했다
- 집계 대상과 신뢰구간: 8회차와 같다(개발용 837건, 씨앗 280개, 씨앗 단위 부트스트랩 10,000회). 확인용 589건은 집계하지 않았다

#### 실패 건 진단 (변경 전, 9회차 최종 후보)

정답 청크가 상위 5건에 하나도 없는 질문은 46건이다. Git 커밋 28건, 코드 블록 6건, 표 조회 4건, 일반 텍스트 3건, 개정 문서 2건, 여러 문서 2건, 단일 문서 1건이다.

- **46건 중 31건은 리랭커에 넘긴 후보 20건에 정답이 없다.** 커밋은 28건 중 25건이 그렇다. 리랭커가 놓친 것이 아니라 후보를 고르는 단계에서 빠졌다.
- **벡터 검색은 커밋 정답을 찾는다.** 커밋 질문 86건에서 정답 청크가 벡터 20위 안에 있는 질문이 81건(94.2%), BM25 20위 안이 48건(55.8%)인데, 둘을 병합한 후보 20건 안에는 61건(70.9%)뿐이다. 병합이 벡터 단독보다 낮다.
- **원인은 후보 풀 크기다.** 후보 20건을 고를 때 벡터와 BM25에서 각각 60건(`top_k`의 3배)을 가져와 RRF(k=60)로 합친다. 두 목록에 모두 든 청크는 양쪽 60위여도 2/120점이고, 한쪽 목록에만 있는 1위 청크는 1/61점이다. 2/120 > 1/61이므로 두 목록에 모두 든 청크가 20개를 넘으면 한쪽 1위 청크도 후보에서 빠진다. 벡터 1위가 정답인데 후보 20건에 없는 질문이 2건 있었다. 커밋 청크는 파일 경로와 변경 줄이 대부분이라 질문의 말과 겹치는 토큰이 적어 BM25 목록에 잘 들지 못한다.
- **커밋 청크의 문맥에는 메시지 제목 줄만 있었다.** 본문은 첫 청크(머리말)에만 있고, 정답이 있는 diff 청크에는 붙지 않는다.
- **표 청크에 앞 문단을 붙이는 수정은 근거가 없다.** 8회차의 리랭크 없는 구성에서 표 질문 실패 21건의 정답 청크를 다시 만들어 읽었다. 21건 모두 자기 섹션 헤더로 시작하고, 15건은 표 앞 문단까지 이미 한 청크에 들어 있다. 청킹 `v2`의 청크가 섹션 단위로 좁아져 이웃 절의 말이 빠지고 1차 검색 순위가 내려간다는 8회차의 설명은 그대로이고, 이는 붙일 문단이 없어서 생긴 일이 아니다. 21건 중 14건은 정답 청크가 벡터나 BM25 한쪽에서 5위 안인데 병합 뒤 5위 밖으로 밀렸다. 리랭커를 켠 구성에서는 표 질문 실패가 4건이다. 청커는 고치지 않았다.

#### 결과

| 조건 | 후보 안 정답 | 청크 recall@5 | 청크 MRR | 청크 hit@1 | 리랭크 지연 p50 |
| --- | --- | --- | --- | --- | --- |
| 풀 배수 3 (9회차 최종 후보) | 96.1% | 94.1% | 0.883 | 83.3% | 1,366ms |
| 풀 배수 1 | 97.8% | 95.6% | 0.893 | 84.0% | 1,479ms |
| 풀 배수 3 + 커밋 본문 | 97.1% | 94.8% | 0.885 | 83.2% | 1,388ms |
| 풀 배수 1 + 커밋 본문 | 98.3% | 95.9% | 0.895 | 84.1% | 1,395ms |

이 표의 네 값은 모두 위 명령으로 다시 계산했다. 후보 수는 네 조건 모두 20건이라 리랭크 지연의 차이는 실행 간 변동이다.

| 비교 | 청크 recall@5 | 개선/악화 | 청크 hit@1 | 개선/악화 |
| --- | --- | --- | --- | --- |
| 풀 배수 3 → 1 | +1.6%p (+0.3 ~ +3.0) | 19 / 5 | +0.7%p (-0.5 ~ +2.1) | 11 / 5 |
| 풀 배수 3 → 3 + 커밋 본문 | +0.7%p (-0.6 ~ +2.0) | 11 / 5 | -0.1%p (-1.1 ~ +0.8) | 4 / 5 |
| 풀 배수 3 → 1 + 커밋 본문 | +1.9%p (+0.5 ~ +3.5) | 22 / 5 | +0.8%p (-0.4 ~ +2.3) | 12 / 5 |
| 풀 배수 1 → 1 + 커밋 본문 | +0.3%p (-0.2 ~ +1.0) | 4 / 1 | +0.1%p (-0.2 ~ +0.5) | 2 / 1 |

#### 유형별 (풀 배수 3 → 1)

| 유형 | 채점 n(씨앗) | 후보 안 정답 | 청크 recall@5 | recall 차이 (95% 구간) | 청크 hit@1 |
| --- | --- | --- | --- | --- | --- |
| git_commit | 86(29) | 70.9% → 87.2% | 67.4% → 80.2% | +12.8%p (+2.3 ~ +24.7) | 40.7% → 47.7% |
| table_lookup | 147(49) | 98.0% → 99.3% | 97.3% → 98.6% | +1.4%p (+0.0 ~ +3.4) | 81.6% → 83.0% |
| cross_doc | 57(19) | 96.5% → 96.5% | 90.4% → 92.1% | +1.8%p (-1.8 ~ +5.3) | 87.7% → 87.7% |
| single_doc | 282(94) | - | 99.6% → 99.3% | -0.4%p (-1.8 ~ +0.7) | 97.5% → 97.2% |
| code_block | 27(9) | 100.0% → 100.0% | 77.8% → 77.8% | +0.0%p | 77.8% → 74.1% |
| long_doc_section, plain_text, distractor | 238(80) | - | 변화 없음 | +0.0%p | 변화 없음 |

커밋 본문 문맥의 Git 커밋 수치는 다음과 같다.

| 비교 (git_commit 86건) | 후보 안 정답 | 청크 recall@5 | recall 차이 (95% 구간) | 개선/악화 |
| --- | --- | --- | --- | --- |
| 풀 배수 3 → 3 + 커밋 본문 | 70.9% → 82.6% | 67.4% → 75.6% | +8.1%p (-4.6 ~ +19.8) | 11 / 4 |
| 풀 배수 1 → 1 + 커밋 본문 | 87.2% → 91.9% | 80.2% → 82.6% | +2.3%p (-2.4 ~ +8.2) | 3 / 1 |
| 리랭크 없음 → 리랭크 없음 + 커밋 본문 | - | 58.1% → 60.5% | +2.3%p (-12.9 ~ +17.4) | 11 / 9 |

리랭크 없는 구성 전체에서는 청크 recall@5 89.5% → 89.4%(-0.1%p, -1.8 ~ +1.6)다.

#### 접근 제어 질문

풀을 줄이면 접근 필터로 걸러진 뒤 후보가 모자랄 수 있어 `rag_cases_org_acl.jsonl` 74건을 풀 배수 1로 실행했다. 접근 제한이 걸린 58건을 포함해 74건 모두 후보 20건이 채워졌고, 금지 문서가 후보 20건이나 상위 5건에 나온 경우는 0건이다.

#### 읽는 법

- **후보 풀을 후보 수와 같게 하면 리랭킹 뒤 recall이 오른다.** 청크 recall@5 94.1% → 95.6%(+1.6%p, +0.3 ~ +3.0)이고 오른 질문 19건, 내린 질문 5건이다. 후보 안 정답이 96.1% → 97.8%로 늘어난 만큼이 리랭킹 뒤에도 남는다.
- **이득은 Git 커밋에서 나온다.** 67.4% → 80.2%(+12.8%p, +2.3 ~ +24.7)이고 오른 19건 중 13건이 커밋이다. 다른 유형은 구간이 0을 포함한다. 표 질문은 97.3% → 98.6%로 내린 질문 없이 2건이 올랐다.
- **내린 질문은 풀이 깊어야 후보에 들던 건이다.** 정답 청크가 하나도 안 남게 된 4건 중 3건은 기존 구성에서 후보 12~13위였다. 두 목록에서 모두 20위 밖 60위 안이던 청크라 풀이 20이면 후보에 들지 못한다.
- **커밋 본문 문맥은 후보는 늘리지만 리랭킹 뒤 차이는 확인되지 않는다.** 풀 배수 1 위에서 커밋 질문의 후보 안 정답이 87.2% → 91.9%로 오르는데 recall@5는 80.2% → 82.6%(+2.3%p, -2.4 ~ +8.2)로 구간이 0을 포함한다. 풀 배수 3 위에서도 +8.1%p(-4.6 ~ +19.8)다. 리랭커는 문맥 없이 청크 원문만 읽으므로, 후보에 새로 든 diff 청크를 상위 5건으로 올리지 못한 경우가 많다.
- **남은 실패는 리랭커 쪽으로 옮겨 갔다.** 풀 배수 1에서 정답이 상위 5건에 하나도 없는 질문은 33건이다(기존 46건). 커밋 17건 중 후보에 없는 것이 11건, 후보에 있는데 리랭커가 내린 것이 6건이다. 코드 블록 6건은 전부 후보에 있는데 리랭커가 내렸고, 이번 변경으로 달라지지 않았다.

#### 한계

- 개발용 질문의 실패 건을 읽고 고른 변경이다. 같은 질문으로 효과를 쟀으므로 수치가 낙관적일 수 있다. 확인용 질문으로 한 번 더 봐야 한다.
- 실행 전에 기록된 순위로 여러 변형(풀 20/30/40/60, RRF k 5종, 목록별 상위 보장)을 모의 계산해 보고 풀 배수 1을 골랐다. 실제 리랭킹으로 잰 조건은 위 네 가지뿐이다.
- 풀 배수는 리랭크 없는 기본 경로(상위 5건, 풀 15)에서는 재지 않았다. 이 회차의 결론은 리랭커 후보를 고르는 경우에 한한다.
- 임베딩과 리랭커가 운영 구성과 다르다. BM25가 커밋 청크에 약한 정도는 토큰화와 문서 구성에 따라 달라진다. 운영 기본값 전환의 근거로는 쓰지 않는다.
- 커밋은 24건, 커밋 질문은 씨앗 29개(86건)다. 커밋 본문은 94~149자로 짧고 모두 한국어 문장이다. 실제 저장소의 메시지는 길이와 품질이 고르지 않다.
- 모의 계산 일치 검사에서 풀 배수 1 실행은 1,483건 중 7건, 풀 배수 1 + 커밋 본문 실행은 4건이 기록된 후보와 다르다(9회차 실행은 85건). 순위 목록은 깊이 180으로 따로 조회해 기록하는데, 벡터 색인이 근사 검색이라 조회 건수가 다르면 순위가 조금 달라진다. 이 회차의 수치는 모두 실제 실행 결과이고 모의 수치는 진단에만 썼다.
- 답변 품질(11회차)은 이 구성으로 다시 재지 않았다.

#### 결론

- 최종 후보에 `HYBRID_OVERFETCH_FACTOR=1`을 더한다: 청킹 `v2` + 규칙 문맥 + 리랭커 후보 20건 + 풀 배수 1. 청크 recall@5 95.6%, 1위 적중 84.0%다.
- `GIT_CHUNK_CONTEXT_BODY`는 효과가 확인되지 않아 최종 후보에 넣지 않는다. 설정은 기본값 꺼짐으로 남긴다.
- 표 질문은 청커를 고치지 않는다. 정답 청크에 붙일 앞 문단이 따로 없었고, 리랭킹과 풀 배수로 98.6%까지 회복됐다.
- 남은 약점은 커밋(80.2%)과 코드 블록(77.8%)이고, 둘 다 후보에 있는 정답을 리랭커가 올리지 못하는 경우가 남아 있다.
- 기본값은 바꾸지 않았다.
