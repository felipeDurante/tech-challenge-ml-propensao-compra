"""Testes unitarios para resolucao, carregamento e inferencia de modelos."""

import time
from collections.abc import Sequence
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from propensao_compra.models import (
    MODEL_PATH_ENV_VAR,
    MlflowPurchasePredictor,
    ModelNotAvailableError,
    ModelPredictionError,
    resolve_model_uri,
)


def _save_dummy_mlflow_model(target_dir: Path, constant: bool) -> Path:
    features = pd.DataFrame({"PageValues": [0.0, 50.0]})
    labels = pd.Series([not constant, constant])
    estimator = DummyClassifier(strategy="constant", constant=constant)
    estimator.fit(features, labels)
    mlflow.sklearn.save_model(
        sk_model=estimator,
        path=str(target_dir),
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
        skops_trusted_types=["numpy.dtype"],
    )
    return target_dir


def test_resolve_model_uri_selects_latest_mlflow_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seleciona o modelo com utc_time_created mais recente dentro de models/."""
    monkeypatch.delenv(MODEL_PATH_ENV_VAR, raising=False)
    older_dir = _save_dummy_mlflow_model(tmp_path / "melhor_modelo_antigo", constant=False)
    time.sleep(0.05)
    newer_dir = _save_dummy_mlflow_model(tmp_path / "melhor_modelo_novo", constant=True)

    resolved = resolve_model_uri(models_dir=tmp_path)

    assert Path(resolved) == newer_dir.resolve()
    assert Path(resolved) != older_dir.resolve()


def test_resolve_model_uri_honors_model_path_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prioriza MODEL_PATH quando definido no ambiente."""
    explicit_dir = _save_dummy_mlflow_model(tmp_path / "custom_model", constant=False)
    _save_dummy_mlflow_model(tmp_path / "other_model", constant=True)
    monkeypatch.setenv(MODEL_PATH_ENV_VAR, str(explicit_dir))

    resolved = resolve_model_uri(models_dir=tmp_path)

    assert Path(resolved) == explicit_dir.resolve()


def test_resolve_model_uri_raises_when_no_models_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Falha explicitamente quando o diretorio nao contem artefatos MLmodel."""
    monkeypatch.delenv(MODEL_PATH_ENV_VAR, raising=False)
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")

    with pytest.raises(ModelNotAvailableError, match="No trained MLflow models found"):
        resolve_model_uri(models_dir=tmp_path)


def test_predictor_converts_numpy_boolean_and_handles_empty_output() -> None:
    """Retorna bool nativo do Python e rejeita saidas vazias do estimador."""

    class _StubModel:
        def __init__(self, output: Sequence[object]) -> None:
            self._output = output

        def predict(self, data: pd.DataFrame) -> Sequence[object]:
            assert list(data.columns) == ["PageValues"]
            return self._output

    predictor = MlflowPurchasePredictor(model=_StubModel([np.bool_(True)]))
    assert predictor.predict({"PageValues": 10.0}) is True

    broken_predictor = MlflowPurchasePredictor(model=_StubModel([]))
    with pytest.raises(ModelPredictionError, match="empty prediction"):
        broken_predictor.predict({"PageValues": 10.0})
