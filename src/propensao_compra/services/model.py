"""Estrategias e registro de modelos."""

from typing import Protocol

from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from propensao_compra.features.preprocessing import create_preprocessor
from propensao_compra.training.params import TrainParams


class ModelStrategy(Protocol):
    """Interface das estrategias de candidatos a modelo."""

    def name(self) -> str:
        """Retorna o identificador estavel do candidato."""
        ...

    def create(self, config: TrainParams) -> Pipeline:
        """Cria um pipeline novo de pre-processamento e estimador."""
        ...

    def parameter_grid(self) -> dict[str, list[object]]:
        """Retorna os valores de hiperparametros a testar para este candidato."""
        ...


def _create_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Combina o pre-processamento compartilhado com um estimador."""
    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            ("modelo", estimator),
        ]
    )


class LogisticRegressionStrategy:
    """Candidato que utiliza regressao logistica."""

    def name(self) -> str:
        return "logistic_regression"

    def create(self, config: TrainParams) -> Pipeline:
        return _create_pipeline(
            LogisticRegression(
                max_iter=config.logistic_max_iter,
                random_state=config.seed,
            )
        )

    def parameter_grid(self) -> dict[str, list[object]]:
        return {
            "modelo__C": [0.1, 1.0, 10.0],
            "modelo__class_weight": [None, "balanced"],
        }


class DecisionTreeStrategy:
    """Candidato que utiliza uma arvore de decisao."""

    def name(self) -> str:
        return "decision_tree"

    def create(self, config: TrainParams) -> Pipeline:
        return _create_pipeline(DecisionTreeClassifier(random_state=config.seed))

    def parameter_grid(self) -> dict[str, list[object]]:
        return {
            "modelo__max_depth": [None, 10, 20],
            "modelo__min_samples_leaf": [1, 5],
            "modelo__class_weight": [None, "balanced"],
        }


class GradientBoostingStrategy:
    """Candidato que utiliza gradient boosting."""

    def name(self) -> str:
        return "gradient_boosting"

    def create(self, config: TrainParams) -> Pipeline:
        return _create_pipeline(
            GradientBoostingClassifier(random_state=config.seed)
        )

    def parameter_grid(self) -> dict[str, list[object]]:
        return {
            "modelo__n_estimators": [100, 200],
            "modelo__learning_rate": [0.05, 0.1],
            "modelo__max_depth": [1, 3],
        }


class RandomForestStrategy:
    """Candidato que utiliza random forest."""

    def name(self) -> str:
        return "random_forest"

    def create(self, config: TrainParams) -> Pipeline:
        return _create_pipeline(
            RandomForestClassifier(
                n_estimators=config.forest_n_estimators,
                max_depth=config.forest_max_depth,
                random_state=config.seed,
            )
        )

    def parameter_grid(self) -> dict[str, list[object]]:
        return {
            "modelo__n_estimators": [100, 200],
            "modelo__max_depth": [None, 15],
            "modelo__min_samples_leaf": [1, 3],
        }


class ModelRegistry:
    """Registro de estrategias de modelos disponiveis."""

    _strategies: dict[str, ModelStrategy] = {}

    @classmethod
    def register(cls, strategy: ModelStrategy) -> None:
        """Registra uma estrategia de modelo pelo nome."""
        cls._strategies[strategy.name()] = strategy

    @classmethod
    def get(cls, name: str) -> ModelStrategy:
        """Retorna uma estrategia registrada ou falha se ela nao existir."""
        if name not in cls._strategies:
            raise ValueError(f"Model strategy '{name}' is not registered.")
        return cls._strategies[name]
