from pathlib import Path
import pandas as pd

from propensao_compra.data.loader import CsvDatasetLoader
from sklearn.model_selection import train_test_split

RAW = Path("data/raw/online_shoppers_intention.csv")
PROCESSED = Path("data/processed")
TARGET = "Revenue"

class DatasetSplitter:
    """Divide sessoes em treino, validacao e teste."""

    def __init__(self, config) -> None:
        self._config = config

    def split(self, data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Separa as particoes de forma estratificada e deterministica."""
        train_val, test = train_test_split(
            data,
            test_size=self._config["test_size"],
            stratify=data[TARGET],
            random_state=self._config["seed"],
        )
        train, validation = train_test_split(
            train_val,
            test_size=self._config["validation_size"],
            stratify=train_val[TARGET],
            random_state=self._config["seed"],
        )
        return train, validation, test


def main() -> None:
    """Le o CSV versionado e grava as tres particoes."""
    project_root =  Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    csv_path = project_root / "data" / "raw" / "online_shoppers_intention.csv"

    df = CsvDatasetLoader(csv_path).load()


if __name__ == "__main__":
    main()