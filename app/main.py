import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException

from app.core.schema import (
    PredictRequest,
    PredictResponse,
    FeedbackRequest,
    FeedbackResponse,
)
from app.core.router import choose_model
from app.services import predictor, logger

app = FastAPI(
    title="Champion-Challenger Model Serving API",
    description="Serves two ML models side-by-side (A/B testing) for safe model rollout.",
    version="1.0.0",
)


@app.on_event("startup")
def on_startup():
    # Creates the predictions table if it doesn't exist yet.
    # Models are already loaded at import time in predictor.py.
    logger.init_db()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    model_used = choose_model()

    input_data = request.model_dump()
    result = predictor.predict(model_used, input_data)

    request_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    logger.log_prediction(
        request_id=request_id,
        timestamp=timestamp,
        model_used=model_used,
        input_features=input_data,
        prediction=result["prediction"],
        probability=result["probability"],
    )

    return PredictResponse(
        request_id=request_id,
        prediction=result["prediction"],
        probability=result["probability"],
        model_used=model_used,
        timestamp=timestamp,
    )


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(request: FeedbackRequest):
    updated = logger.update_feedback(request.request_id, request.actual_outcome)
    if not updated:
        raise HTTPException(status_code=404, detail="request_id not found")

    return FeedbackResponse(status="updated", request_id=request.request_id)