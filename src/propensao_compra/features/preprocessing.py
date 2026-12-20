"""Criacao de transformers para pre-processamento de features."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = (
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
)

CATEGORICAL_FEATURES = (
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
)


def create_preprocessor() -> ColumnTransformer:
    """Cria o transformer compartilhado para features numericas e categoricas."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="median")),
            ("escala", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numericas", numeric_pipeline, NUMERIC_FEATURES),
            ("categoricas", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
