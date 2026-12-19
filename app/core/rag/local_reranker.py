"""
로컬 리랭커 (sentence-transformers CrossEncoder).

settings.rerank_provider == "local"일 때 reranker.rerank가 이 모듈의 score_pairs를 호출합니다.
모델은 프로세스당 한 번만 불러와 (모델 이름, 장치) 키로 캐시하며, 추론 호출은 락으로 직렬화합니다
(MPS 등에서 여러 스레드가 같은 모델을 동시에 호출하면 안전하지 않음).

sentence-transformers는 선택 의존성(pyproject.toml의 local-embed 그룹, 로컬 임베딩과 공용)입니다.
설치되어 있지 않으면 RuntimeError를 던지며, API 경로로 대신 호출하지 않습니다.
"""

import threading
from typing import Any

_models: dict[tuple[str, str | None], Any] = {}
_models_lock = threading.Lock()
_predict_lock = threading.Lock()


def _load_model(model_name: str, device: str | None, max_length: int) -> Any:
    """(model_name, device) CrossEncoder를 캐시에서 꺼내고, 없으면 한 번 불러옵니다."""
    key = (model_name, device)
    with _models_lock:
        model = _models.get(key)
        if model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "RERANK_PROVIDER=local에는 sentence-transformers가 필요합니다. "
                    "선택 의존성 그룹 local-embed를 설치하세요 (pip install '.[local-embed]'). "
                    "API 경로로 대신 호출하지 않습니다."
                ) from exc
            model = CrossEncoder(model_name, device=device, max_length=max_length)
            _models[key] = model
        return model


def score_pairs(
    query: str,
    passages: list[str],
    model_name: str,
    *,
    device: str | None,
    batch_size: int,
    max_length: int,
) -> list[float]:
    """(query, passage) 쌍마다 관련도 점수를 매깁니다(동기 호출, 입력 순서 그대로, 클수록 관련 높음)."""
    model = _load_model(model_name, device, max_length)
    with _predict_lock:
        scores = model.predict(
            [(query, passage) for passage in passages],
            batch_size=batch_size,
            show_progress_bar=False,
        )
    # numpy 배열/스칼라를 파이썬 float 리스트로 바꾼다.
    return [float(s) for s in scores]


def clear_local_rerankers() -> None:
    """캐시된 모델을 모두 비웁니다(테스트용)."""
    with _models_lock:
        _models.clear()
