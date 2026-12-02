import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from propensao_compra.api.routes import router
from propensao_compra.models import (
    MODEL_PATH_ENV_VAR,
    ModelNotAvailableError,
    load_predictor,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
    """Pre-carrega o modelo na inicializacao da API quando disponivel."""
    current_env = os.getenv(MODEL_PATH_ENV_VAR)
    try:
        application.state.predictor = load_predictor()
        application.state.predictor_env = current_env
    except ModelNotAvailableError as error:
        logger.warning("Model unavailable during startup: %s", error)
        application.state.predictor = None
        application.state.predictor_env = None

    try:
        yield
    finally:
        application.state.predictor = None
        application.state.predictor_env = None


app = FastAPI(
    title="Propensão de compra",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
