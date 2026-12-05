import os
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from propensao_compra.api.schemas import (
    PropensaoCompraRequest,
    PropensaoCompraResponse,
)
from propensao_compra.models import (
    MODEL_PATH_ENV_VAR,
    ModelNotAvailableError,
    ModelPredictionError,
    PurchasePredictor,
    load_predictor,
)

router = APIRouter()


def get_predictor(request: Request) -> PurchasePredictor:
    """Fornece o preditor carregado para o endpoint de inferencia."""
    current_env = os.getenv(MODEL_PATH_ENV_VAR)
    cached_predictor = getattr(request.app.state, "predictor", None)
    cached_env = getattr(request.app.state, "predictor_env", None)

    if cached_predictor is not None and cached_env == current_env:
        return cached_predictor

    try:
        return load_predictor()
    except ModelNotAvailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error


@router.get("/", tags=["root"])
def read_root() -> dict[str, str]:
    return {"message": "Welcome to the Propensity to Purchase API!"}


@router.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.post(
    "/predict",
    response_model=PropensaoCompraResponse,
    tags=["prediction"],
)
def predict_purchase(
    payload: PropensaoCompraRequest,
    predictor: Annotated[PurchasePredictor, Depends(get_predictor)],
) -> PropensaoCompraResponse:
    """Endpoint para prever a propensão de compra de um usuário online.

    Retorna:
        PropensaoCompraResponse: Objeto serializado com a chave "Revenue" indicando se o
        usuário tem propensão a realizar uma compra (True) ou não (False).
    """
    features = payload.model_dump(by_alias=True)
    try:
        revenue_prediction = predictor.predict(features)
    except ModelPredictionError as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(error),
        ) from error

    return PropensaoCompraResponse(Revenue=revenue_prediction)