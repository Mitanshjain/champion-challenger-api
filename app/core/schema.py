from pydantic import BaseModel, Field
from typing import Literal


class PredictRequest(BaseModel):
    age: int = Field(..., ge=18, le=100, example=34)
    income: float = Field(..., gt=0, example=52000)
    credit_score: float = Field(..., ge=300, le=850, example=690)
    existing_loans: int = Field(..., ge=0, example=1)
    employment_years: int = Field(..., ge=0, example=4)


class PredictResponse(BaseModel):
    request_id: str
    prediction: Literal["approved", "rejected"]
    probability: float
    model_used: Literal["champion", "challenger"]
    timestamp: str


class FeedbackRequest(BaseModel):
    request_id: str
    actual_outcome: Literal["approved", "rejected"]


class FeedbackResponse(BaseModel):
    status: str
    request_id: str