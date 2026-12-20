"""Parametros de configuracao do treinamento."""

from dataclasses import dataclass


@dataclass
class TrainParams:
    """Parametros compartilhados pelas estrategias de modelos."""

    seed: int = 42
    logistic_max_iter: int = 1000
    forest_n_estimators: int = 100
    forest_max_depth: int | None = None
