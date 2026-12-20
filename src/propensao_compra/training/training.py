
"""Módulo de treinamento do modelo de propensao de compra."""

import pandas as pd


class PurchaseModelTrainer:
    """Classe que encapsula o treinamento do modelo de propensao de compra."""

    def __init__(self, model: any) -> None:
        """Inicializa o treinador com o pipeline/estimador a ser treinado."""
        self._model = model

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Treina o modelo com os dados fornecidos."""
        self._model.fit(X, y)