"""Testes unitarios para carregamento de datasets."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from propensao_compra.data.loader import (
    CsvDatasetLoader,
    DatasetLoadError,
    KaggleDatasetLoader,
)


def test_load_reads_csv_into_dataframe(tmp_path: Path) -> None:
    """Carrega o CSV e preserva suas colunas e registros."""
    dataset_path = tmp_path / "dataset.csv"
    dataset_path.write_text("visitor,Revenue\n1,True\n", encoding="utf-8")

    dataframe = CsvDatasetLoader(dataset_path).load()

    assert isinstance(dataframe, pd.DataFrame)
    assert dataframe.to_dict(orient="records") == [{"visitor": 1, "Revenue": True}]


def test_load_raises_for_missing_file(tmp_path: Path) -> None:
    """Informa explicitamente quando o arquivo nao existe."""
    dataset_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="Dataset file does not exist"):
        CsvDatasetLoader(dataset_path).load()


def test_load_raises_for_empty_file(tmp_path: Path) -> None:
    """Informa explicitamente quando o arquivo nao possui conteudo."""
    dataset_path = tmp_path / "empty.csv"
    dataset_path.write_text("", encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="Could not read dataset"):
        CsvDatasetLoader(dataset_path).load()


def test_load_raises_when_csv_has_no_rows(tmp_path: Path) -> None:
    """Rejeita arquivos que possuem cabecalho, mas nenhum registro."""
    dataset_path = tmp_path / "header_only.csv"
    dataset_path.write_text("visitor,Revenue\n", encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="Dataset contains no rows"):
        CsvDatasetLoader(dataset_path).load()


def test_kaggle_loader_loads_the_only_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Baixa pelo handle e carrega o unico CSV encontrado."""
    dataset_path = tmp_path / "online_shoppers.csv"
    dataset_path.write_text("visitor,Revenue\n1,True\n", encoding="utf-8")
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(
        "propensao_compra.data.loader.kagglehub.dataset_download",
        download,
    )

    dataset_handle = "imakash3011/online-shoppers-purchasing-intention-dataset"
    dataframe = KaggleDatasetLoader(dataset_handle).load()

    assert dataframe.to_dict(orient="records") == [{"visitor": 1, "Revenue": True}]
    download.assert_called_once_with(dataset_handle, path=None)


def test_kaggle_loader_selects_the_requested_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Solicita ao KaggleHub somente o arquivo configurado."""
    dataset_path = tmp_path / "online_shoppers.csv"
    dataset_path.write_text("visitor,Revenue\n1,True\n", encoding="utf-8")
    download = Mock(return_value=str(dataset_path))
    monkeypatch.setattr(
        "propensao_compra.data.loader.kagglehub.dataset_download",
        download,
    )

    dataset_handle = "imakash3011/online-shoppers-purchasing-intention-dataset"
    dataframe = KaggleDatasetLoader(
        dataset_handle, file_name="online_shoppers.csv"
    ).load()

    assert len(dataframe) == 1
    download.assert_called_once_with(dataset_handle, path="online_shoppers.csv")


def test_kaggle_loader_requires_file_name_for_multiple_csvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejeita selecao ambigua quando o dataset contem varios CSVs."""
    (tmp_path / "first.csv").write_text("value\n1\n", encoding="utf-8")
    (tmp_path / "second.csv").write_text("value\n2\n", encoding="utf-8")
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(
        "propensao_compra.data.loader.kagglehub.dataset_download",
        download,
    )

    with pytest.raises(DatasetLoadError, match="specify file_name"):
        KaggleDatasetLoader("owner/dataset").load()
