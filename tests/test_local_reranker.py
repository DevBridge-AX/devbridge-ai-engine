"""로컬 리랭커(app/core/rag/local_reranker.py) 테스트. 실제 모델·네트워크 호출 없음."""

import sys
import types

import numpy as np
import pytest

from app.core.rag import local_reranker


class _FakeCrossEncoder:
    instances: list["_FakeCrossEncoder"] = []

    def __init__(self, model_name, device=None, max_length=None):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.predict_calls: list[dict] = []
        type(self).instances.append(self)

    def predict(self, pairs, **kwargs):
        self.predict_calls.append({"pairs": list(pairs), **kwargs})
        return np.array([float(len(passage)) / 10 for _, passage in pairs], dtype=np.float32)


@pytest.fixture
def fake_ce(monkeypatch):
    _FakeCrossEncoder.instances = []
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = _FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    local_reranker.clear_local_rerankers()
    yield _FakeCrossEncoder
    local_reranker.clear_local_rerankers()


def _score(passages, model="m", device="cpu", batch_size=8, max_length=256):
    return local_reranker.score_pairs(
        "질문", passages, model, device=device, batch_size=batch_size, max_length=max_length
    )


def test_scores_are_python_floats_in_input_order(fake_ce):
    scores = _score(["abcde", "ab", "abcdefghij"])

    assert scores == pytest.approx([0.5, 0.2, 1.0])
    assert all(type(s) is float for s in scores)


def test_constructor_and_predict_arguments(fake_ce):
    _score(["a", "b"], model="BAAI/bge-reranker-v2-m3", device="mps", batch_size=4, max_length=64)

    model = fake_ce.instances[0]
    assert (model.model_name, model.device, model.max_length) == ("BAAI/bge-reranker-v2-m3", "mps", 64)
    call = model.predict_calls[0]
    assert call["pairs"] == [("질문", "a"), ("질문", "b")]
    assert call["batch_size"] == 4
    assert call["show_progress_bar"] is False


def test_model_loaded_once_per_name_and_device(fake_ce):
    _score(["a"])
    _score(["b"])
    assert len(fake_ce.instances) == 1

    _score(["c"], device="mps")
    _score(["d"], model="other")
    assert len(fake_ce.instances) == 3


def test_missing_dependency_raises_runtime_error(monkeypatch):
    local_reranker.clear_local_rerankers()
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import 시 ImportError

    with pytest.raises(RuntimeError, match="sentence-transformers"):
        _score(["a"])
    local_reranker.clear_local_rerankers()
