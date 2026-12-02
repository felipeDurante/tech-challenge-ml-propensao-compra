
from pydantic import BaseModel, ConfigDict, Field


class PropensaoCompraRequest(BaseModel):
    """Validated input features for one online-shopping purchase prediction."""

    model_config = ConfigDict(extra="forbid")

    administrative: int = Field(alias="Administrative", ge=0)
    administrative_duration: float = Field(alias="Administrative_Duration", ge=0)
    informational: int = Field(alias="Informational", ge=0)
    informational_duration: float = Field(alias="Informational_Duration", ge=0)
    product_related: int = Field(alias="ProductRelated", ge=0)
    product_related_duration: float = Field(alias="ProductRelated_Duration", ge=0)
    bounce_rates: float = Field(alias="BounceRates", ge=0, le=1)
    exit_rates: float = Field(alias="ExitRates", ge=0, le=1)
    page_values: float = Field(alias="PageValues", ge=0)
    special_day: float = Field(alias="SpecialDay", ge=0, le=1)
    month: str = Field(alias="Month")
    operating_systems: int = Field(alias="OperatingSystems", ge=0)
    browser: int = Field(alias="Browser", ge=0)
    region: int = Field(alias="Region", ge=0)
    traffic_type: int = Field(alias="TrafficType", ge=0)
    visitor_type: str = Field(alias="VisitorType")
    weekend: bool = Field(alias="Weekend")

class PropensaoCompraResponse(BaseModel):
    """Validated output for one online-shopping purchase prediction."""

    model_config = ConfigDict(extra="forbid")

    revenue: bool = Field(alias="Revenue")