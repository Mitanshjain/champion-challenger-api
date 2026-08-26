import pickle
import pandas as pd
from app.core.config import CHAMPION_MODEL_PATH, CHALLENGER_MODEL_PATH


def _load_model(path):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["feature_order"]


# Loaded once when this module is first imported (app startup)
_champion_model, _champion_features = _load_model(CHAMPION_MODEL_PATH)
_challenger_model, _challenger_features = _load_model(CHALLENGER_MODEL_PATH)

_MODELS = {
    "champion": (_champion_model, _champion_features),
    "challenger": (_challenger_model, _challenger_features),
}


def predict(model_name: str, input_data: dict) -> dict:
    """
    Runs prediction using the chosen model.

    Returns:
        {"prediction": "approved"/"rejected", "probability": float}
    """
    model, feature_order = _MODELS[model_name]

    # Build a single-row DataFrame in the exact feature order the model expects
    row = pd.DataFrame([[input_data[f] for f in feature_order]], columns=feature_order)

    proba = model.predict_proba(row)[0]
    # class 1 = approved
    approved_prob = float(proba[1])
    label = "approved" if approved_prob >= 0.5 else "rejected"

    return {"prediction": label, "probability": round(approved_prob, 4)}