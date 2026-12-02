"""Carregamento e inferencia do modelo de propensao de compra."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Protocol, Self

import mlflow.sklearn
import pandas as pd
from mlflow.models import Model

MODEL_PATH_ENV_VAR = "MODEL_PATH"
DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
_MLFLOW_URI_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]+:/")


class ModelNotAvailableError(Exception):
    """Indica que nenhum artefato valido de modelo esta disponivel para inferencia."""


class ModelPredictionError(Exception):
    """Indica falha ao executar a predicao com o modelo carregado."""


class SupportsPredict(Protocol):
    """Contrato minimo exigido de um estimador ou pipeline scikit-learn."""

    def predict(self, data: pd.DataFrame) -> Sequence[object]:
        """Executa a predicao para as linhas informadas."""
        ...


class PurchasePredictor(Protocol):
    """Contrato do servico de predicao de propensao de compra."""

    def predict(self, features: Mapping[str, object]) -> bool:
        """Estima se a sessao resultara em compra (Revenue)."""
        ...


def _is_mlflow_uri(raw_path: str) -> bool:
    """Identifica URIs do MLflow sem confundi-las com caminhos Windows (ex.: C:\\)."""
    return bool(_MLFLOW_URI_PATTERN.match(raw_path))


def _has_mlflow_models(directory: Path) -> bool:
    """Verifica se o diretorio contem ao menos um subdiretorio com MLmodel."""
    if not directory.is_dir():
        return False
    return any(
        entry.is_dir() and (entry / "MLmodel").is_file() for entry in directory.iterdir()
    )


def _default_models_dir() -> Path:
    """Resolve o diretorio padrao de modelos priorizando o workspace atual quando valido."""
    cwd_models = Path.cwd() / "models"
    if _has_mlflow_models(cwd_models):
        return cwd_models
    return DEFAULT_MODELS_DIR


def _model_sort_key(model_dir: Path) -> tuple[str, float, str]:
    """Ordena modelos pela data de criacao registrada no MLmodel e mtime como desempate."""
    mlmodel_file = model_dir / "MLmodel"
    try:
        metadata = Model.load(str(model_dir))
    except Exception as error:
        raise ModelNotAvailableError(
            f"Could not read MLmodel metadata at {model_dir}: {error}"
        ) from error

    created_at = str(metadata.utc_time_created or "")
    return (created_at, mlmodel_file.stat().st_mtime, model_dir.name)


def resolve_model_uri(
    model_path: str | Path | None = None,
    models_dir: Path | None = None,
) -> str:
    """Resolve o caminho ou URI do modelo a partir de argumento, MODEL_PATH ou models/."""
    raw_override = (
        str(model_path).strip()
        if model_path is not None
        else os.getenv(MODEL_PATH_ENV_VAR, "").strip()
    )

    if raw_override:
        if _is_mlflow_uri(raw_override):
            return raw_override

        candidate = Path(raw_override)
        if not candidate.is_absolute() and not candidate.exists():
            repo_candidate = DEFAULT_MODELS_DIR.parent / candidate
            if repo_candidate.exists():
                candidate = repo_candidate

        if not candidate.is_dir() or not (candidate / "MLmodel").is_file():
            raise ModelNotAvailableError(
                f"MLflow model directory not found or missing MLmodel at: {candidate}"
            )
        return str(candidate.resolve())

    base_dir = models_dir if models_dir is not None else _default_models_dir()
    if not base_dir.is_dir():
        raise ModelNotAvailableError(f"Models directory does not exist: {base_dir}")

    candidates = [
        entry
        for entry in base_dir.iterdir()
        if entry.is_dir() and (entry / "MLmodel").is_file()
    ]
    if not candidates:
        raise ModelNotAvailableError(f"No trained MLflow models found in: {base_dir}")

    latest_model_dir = max(candidates, key=_model_sort_key)
    return str(latest_model_dir.resolve())


class MlflowPurchasePredictor:
    """Executa predicoes de propensao de compra a partir de um modelo MLflow sklearn."""

    def __init__(self, model: SupportsPredict, model_uri: str | None = None) -> None:
        """Inicializa o preditor com o pipeline/estimador ja carregado."""
        self._model = model
        self._model_uri = model_uri

    @property
    def model_uri(self) -> str | None:
        """Retorna o caminho ou URI de origem do modelo carregado."""
        return self._model_uri

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path | None = None,
        models_dir: Path | None = None,
    ) -> Self:
        """Resolve e carrega o modelo salvo no formato MLflow."""
        resolved_uri = resolve_model_uri(model_path=model_path, models_dir=models_dir)
        try:
            loaded_model = mlflow.sklearn.load_model(resolved_uri)
        except Exception as error:
            raise ModelNotAvailableError(
                f"Could not load MLflow model from {resolved_uri}: {error}"
            ) from error

        if loaded_model is None or not hasattr(loaded_model, "predict"):
            raise ModelNotAvailableError(
                f"Loaded object from {resolved_uri} does not implement predict()."
            )

        return cls(model=loaded_model, model_uri=resolved_uri)

    def predict(self, features: Mapping[str, object]) -> bool:
        """Converte os atributos da sessao em DataFrame e retorna a classe prevista."""
        dataframe = pd.DataFrame([dict(features)])
        try:
            predictions = self._model.predict(dataframe)
        except Exception as error:
            raise ModelPredictionError(f"Model prediction failed: {error}") from error

        if len(predictions) == 0:
            raise ModelPredictionError("Model returned an empty prediction array.")

        return bool(predictions[0])


@lru_cache(maxsize=4)
def _load_cached_predictor_by_uri(resolved_uri: str) -> MlflowPurchasePredictor:
    """Mantem cache em memoria por URI resolvida para evitar recarga a cada requisicao."""
    return MlflowPurchasePredictor.from_pretrained(model_path=resolved_uri)


def load_predictor(
    model_path: str | Path | None = None,
    models_dir: Path | None = None,
) -> MlflowPurchasePredictor:
    """Resolve a origem configurada e retorna instancia em cache do preditor."""
    resolved_uri = resolve_model_uri(model_path=model_path, models_dir=models_dir)
    return _load_cached_predictor_by_uri(resolved_uri)
