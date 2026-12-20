import pytest

from propensao_compra.services.model import (
    DecisionTreeStrategy,
    GradientBoostingStrategy,
    LogisticRegressionStrategy,
    ModelStrategy,
    RandomForestStrategy,
)
from propensao_compra.training.params import TrainParams


@pytest.mark.parametrize(
    "strategy",
    [
        LogisticRegressionStrategy(),
        DecisionTreeStrategy(),
        GradientBoostingStrategy(),
        RandomForestStrategy(),
    ],
)
def test_strategy_parameter_grid_matches_pipeline(
    strategy: ModelStrategy,
) -> None:
    pipeline = strategy.create(TrainParams())
    parameter_grid = strategy.parameter_grid()

    assert parameter_grid
    assert set(parameter_grid).issubset(pipeline.get_params(deep=True))
