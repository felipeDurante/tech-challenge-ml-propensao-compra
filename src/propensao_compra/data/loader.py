"""Contratos e implementacoes para carregamento de datasets."""

from pathlib import Path
from typing import Protocol

import kagglehub
import pandas as pd


class DatasetLoadError(Exception):
    """Indica que um dataset nao pode ser carregado."""


class DatasetLoader(Protocol):
    """Contrato para componentes que carregam datasets."""

    def load(self) -> pd.DataFrame:
        """Carrega o dataset e retorna seus dados."""
        ...


class CsvDatasetLoader(DatasetLoader):
    """Carrega um dataset CSV a partir de um caminho local."""

    def __init__(self, path: Path) -> None:
        """Inicializa o carregador com o caminho do arquivo CSV."""
        self._path = path

    def load(self) -> pd.DataFrame:
        """Le o CSV e rejeita arquivos invalidos ou sem registros."""
        if not self._path.is_file():
            raise FileNotFoundError(f"Dataset file does not exist: {self._path}")

        try:
            dataframe = pd.read_csv(self._path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            raise DatasetLoadError(
                f"Could not read dataset at {self._path}: {error}"
            ) from error

        if dataframe.empty:
            raise DatasetLoadError(f"Dataset contains no rows: {self._path}")

        return dataframe


class KaggleDatasetLoader(DatasetLoader):
    """Baixa um dataset do Kaggle e carrega seu arquivo CSV."""

    def __init__(self, dataset_handle: str, file_name: str | None = None) -> None:
        """Inicializa o carregador com o identificador e arquivo opcional."""
        self._dataset_handle = dataset_handle
        self._file_name = file_name

    def load(self) -> pd.DataFrame:
        """Baixa o dataset e delega a leitura CSV ao carregador local."""
        downloaded_path = Path(
            kagglehub.dataset_download(self._dataset_handle, path=self._file_name)
        )
        csv_path = self._resolve_csv_path(downloaded_path)
        return CsvDatasetLoader(csv_path).load()

    def _resolve_csv_path(self, downloaded_path: Path) -> Path:
        """Localiza um unico CSV ou exige que o arquivo seja especificado."""
        if downloaded_path.is_file():
            if downloaded_path.suffix.lower() != ".csv":
                raise DatasetLoadError(f"Selected Kaggle file is not a CSV: {downloaded_path}")
            return downloaded_path

        csv_files = sorted(
            path
            for path in downloaded_path.rglob("*")
            if path.is_file() and path.suffix.lower() == ".csv"
        )
        if not csv_files:
            raise DatasetLoadError(f"No CSV files found in Kaggle dataset: {downloaded_path}")
        if len(csv_files) > 1:
            file_names = ", ".join(str(path.relative_to(downloaded_path)) for path in csv_files)
            raise DatasetLoadError(
                f"Multiple CSV files found ({file_names}); specify file_name."
            )

        return csv_files[0]