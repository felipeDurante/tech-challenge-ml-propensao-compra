import pytest
from pydantic import ValidationError

from propensao_compra.api.schemas import PropensaoCompraRequest


def _valid_payload() -> dict[str, object]:
    return {
        "Administrative": 1,
        "Administrative_Duration": 10.5,
        "Informational": 1,
        "Informational_Duration": 5.0,
        "ProductRelated": 2,
        "ProductRelated_Duration": 20.0,
        "BounceRates": 0.02,
        "ExitRates": 0.04,
        "PageValues": 5.0,
        "SpecialDay": 0.0,
        "Month": "Feb",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 1,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }


def test_prediction_request_accepts_model_features_and_preserves_column_names() -> None:
    payload = _valid_payload()

    request = PropensaoCompraRequest.model_validate(payload)

    assert request.model_dump(by_alias=True) == payload


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("BounceRates", 1.01),
        ("Revenue", True),
    ],
)
def test_prediction_request_rejects_invalid_or_unexpected_fields(
    field: str,
    value: object,
) -> None:
    payload = _valid_payload()
    payload[field] = value

    with pytest.raises(ValidationError):
        PropensaoCompraRequest.model_validate(payload)
