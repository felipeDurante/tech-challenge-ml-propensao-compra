"""Testes de integracao para o endpoint POST /predict da API."""

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlflow.sklearn
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from propensao_compra.api.main import app
from propensao_compra.api.routes import get_predictor
from propensao_compra.models import MODEL_PATH_ENV_VAR


def _valid_payload(page_values: float = 45.0) -> dict[str, object]:
    return {
        "Administrative": 2,
        "Administrative_Duration": 35.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 18,
        "ProductRelated_Duration": 640.0,
        "BounceRates": 0.01,
        "ExitRates": 0.02,
        "PageValues": page_values,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }


def _request_json(
    method: str,
    path: str,
    payload: Mapping[str, object] | None = None,
) -> tuple[int, Any]:
    """Executa uma chamada HTTP ASGI diretamente na aplicacao FastAPI."""

    async def _call() -> tuple[int, Any]:
        raw_body = (
            json.dumps(payload).encode("utf-8") if payload is not None else b""
        )
        messages: list[dict[str, Any]] = []
        body_sent = False

        async def receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        status_code = next(
            msg["status"] for msg in messages if msg["type"] == "http.response.start"
        )
        response_bytes = b"".join(
            msg.get("body", b"")
            for msg in messages
            if msg["type"] == "http.response.body"
        )
        return status_code, json.loads(response_bytes.decode("utf-8"))

    return asyncio.run(_call())


def _train_and_save_pipeline(model_dir: Path) -> Path:
    low_intent = _valid_payload(page_values=0.0)
    high_intent = _valid_payload(page_values=80.0)

    features = pd.DataFrame([low_intent, low_intent, high_intent, high_intent])
    target = pd.Series([False, False, True, True])

    categorical_cols = [
        "Month",
        "OperatingSystems",
        "Browser",
        "Region",
        "TrafficType",
        "VisitorType",
        "Weekend",
    ]
    numerical_cols = [col for col in features.columns if col not in categorical_cols]

    pipeline = Pipeline([
        (
            "preprocessamento",
            ColumnTransformer(
                transformers=[
                    (
                        "numericas",
                        Pipeline([
                            ("imputacao", SimpleImputer(strategy="median")),
                            ("escala", StandardScaler()),
                        ]),
                        numerical_cols,
                    ),
                    (
                        "categoricas",
                        Pipeline([
                            ("imputacao", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]),
                        categorical_cols,
                    ),
                ]
            ),
        ),
        ("modelo", GradientBoostingClassifier(n_estimators=10, random_state=42)),
    ])
    pipeline.fit(features, target)

    mlflow.sklearn.save_model(
        sk_model=pipeline,
        path=str(model_dir),
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
        skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
    )
    return model_dir


def test_predict_endpoint_serves_mlflow_skops_pipeline_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Carrega um pipeline MLflow skops real via MODEL_PATH e retorna Revenue."""
    saved_model_dir = _train_and_save_pipeline(tmp_path / "melhor_modelo_teste")
    monkeypatch.setenv(MODEL_PATH_ENV_VAR, str(saved_model_dir))

    status_high, body_high = _request_json("POST", "/predict", _valid_payload(80.0))
    status_low, body_low = _request_json("POST", "/predict", _valid_payload(0.0))

    assert status_high == 200
    assert body_high == {"Revenue": True}
    assert status_low == 200
    assert body_low == {"Revenue": False}


def test_predict_endpoint_rejects_invalid_payload() -> None:
    """Retorna HTTP 422 quando os dados de entrada violam o contrato."""
    invalid_payload = _valid_payload()
    invalid_payload["BounceRates"] = 1.5

    class _StubPredictor:
        def predict(self, features: Mapping[str, object]) -> bool:
            del features
            return True

    app.dependency_overrides[get_predictor] = _StubPredictor
    try:
        status_code, _ = _request_json("POST", "/predict", invalid_payload)
    finally:
        app.dependency_overrides.clear()

    assert status_code == 422


def test_predict_endpoint_returns_503_when_model_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retorna HTTP 503 quando o caminho configurado para o modelo nao existe."""
    monkeypatch.setenv(MODEL_PATH_ENV_VAR, str(tmp_path / "inexistente"))

    status_code, body = _request_json("POST", "/predict", _valid_payload())

    assert status_code == 503
    assert "MLmodel" in body["detail"]
