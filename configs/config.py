RAW = "data/raw/online_shoppers_intention.csv"
PROCESSED = "data/processed"
TARGET = "Revenue"



class Params(TypeDict):
    """Parâmetros de configuração do projeto."""

    dataset_path: str = RAW
    processed_path: str = PROCESSED
    target_column: str = TARGET