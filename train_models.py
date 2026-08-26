import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

RANDOM_SEED = 42
N_SAMPLES = 5000
MODELS_DIR = Path(__file__).parent / "app" / "models"
FEATURE_ORDER = ["age", "income", "credit_score", "existing_loans", "employment_years"]

def generate_synthetic_data(n=N_SAMPLES, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 65, n)
    income = rng.normal(55000, 20000, n).clip(15000, 200000)
    credit_score = rng.normal(650, 80, n).clip(300, 850)
    existing_loans = rng.integers(0, 5, n)
    employment_years = rng.integers(0, 30, n)
    score = 0.015*credit_score + 0.00002*income + 0.05*employment_years - 0.6*existing_loans - 8
    prob_approved = 1 / (1 + np.exp(-score))
    approved = (prob_approved + rng.normal(0, 0.15, n)) > 0.5
    return pd.DataFrame({
        "age": age, "income": income.round(2), "credit_score": credit_score.round(0),
        "existing_loans": existing_loans, "employment_years": employment_years,
        "approved": approved.astype(int)
    })

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_data()
    X, y = df[FEATURE_ORDER], df["approved"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    champion = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    challenger = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_SEED).fit(X_train, y_train)

    print("Champion acc:", accuracy_score(y_test, champion.predict(X_test)))
    print("Challenger acc:", accuracy_score(y_test, challenger.predict(X_test)))

    for name, model in [("champion_model.pkl", champion), ("challenger_model.pkl", challenger)]:
        with open(MODELS_DIR / name, "wb") as f:
            pickle.dump({"model": model, "feature_order": FEATURE_ORDER}, f)
    print("Saved to:", MODELS_DIR)

if __name__ == "__main__":
    main()