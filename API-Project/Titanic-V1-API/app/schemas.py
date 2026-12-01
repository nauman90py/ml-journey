from typing import Literal, Optional
from pydantic import BaseModel, Field

# Request schema
class PassengerInput(BaseModel):
    Pclass: Literal[1, 2, 3]
    Name: str = Field(
        ...,
        min_length=1,
        examples=["Braund, Mr. Owen Harris"]
    )
    Sex: Literal["male", "female"]

    Age: Optional[float] = Field(default=None, ge=0, le=120)
    SibSp: int = Field(default=0, ge=0)
    Parch: int = Field(default=0, ge=0)
    Fare: Optional[float] = Field(default=None, ge=0)
    Embarked: Optional[Literal["C", "Q", "S"]] = "S"

# Response schema
class PredictionResponse(BaseModel):
    survived: bool
    prediction_label: str
    survival_probability: float
    model_version: str

