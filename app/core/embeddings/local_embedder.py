"""
로컬 임베딩 (sentence-transformers).

settings.embedding_provider == "local"일 때 embedder.embed_texts가 이 모듈의 encode_local을 호출합니다.
모델은 프로세스당 한 번만 불러와 (모델 이름, 장치) 키로 캐시하며, 인코딩 호출은 락으로 직렬화합니다
(MPS 등에서 여러 스레드가 같은 모델을 동시에 호출하면 안전하지 않음).

sentence-transformers는 선택 의존성(pyproject.toml의 local-embed 그룹)입니다. 설치되어 있지 않으면
RuntimeError를 던지며, API 경로로 대신 호출하지 않습니다(운영자가 요청하지 않은 외부 전송을 막기 위함).
"""

import threading
from typing import Any

_models: dict[tuple[str, str | None], Any] = {}
_models_lock = threading.Lock()
_encode_lock = threading.Lock()


def _load_model(model_name: str, device: str | None) -> Any:
    """(model_name, device) 모델을 캐시에서 꺼내고, 없으면 한 번 불러옵니다."""
    key = (model_name, device)
    with _models_lock:
        model = _models.get(key)
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "EMBEDDING_PROVIDER=local에는 sentence-transformers가 필요합니다. "
                    "선택 의존성 그룹 local-embed를 설치하세요 (pip install '.[local-embed]'). "
                    "API 경로로 대신 호출하지 않습니다."
                ) from exc
            model = SentenceTransformer(model_name, device=device)
            _models[key] = model
        return model


def encode_local(
    texts: list[str],
    model_name: str,
    *,
    device: str | None,
    batch_size: int,
) -> list[list[float]]:
    """텍스트 목록을 로컬 모델로 임베딩합니다(동기 호출, L2 정규화된 벡터)."""
    model = _load_model(model_name, device)
    with _encode_lock:
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    # numpy 배열을 파이썬 float 리스트로 바꾼다(벡터스토어와 JSON 직렬화가 받는 형태).
    return vectors.tolist()


def clear_local_models() -> None:
    """캐시된 모델을 모두 비웁니다(테스트용)."""
    with _models_lock:
        _models.clear()
