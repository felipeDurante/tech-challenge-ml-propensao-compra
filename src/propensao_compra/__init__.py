"""Pipeline de propensao de compra."""

"""Classe que encapsula o treinamento do modelo de propensao de compra e a inferencia a partir do mesmo."""

from propensao_compra.services.model import LogisticRegressionStrategy, ModelRegistry, RandomForestStrategy


def main() -> None:
    """Ponto de entrada do pipeline de propensao de compra."""
    print("Pipeline de propensao de compra iniciado.")

    registry = ModelRegistry()
    registry.register(LogisticRegressionStrategy())
    registry.register(RandomForestStrategy())   

    