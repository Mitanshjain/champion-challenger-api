# Champion-Challenger (A/B Testing) for ML Models

This document explains, from start to finish, what was built in this project, why each piece exists, and how everything works together. It is written as a complete walkthrough so that anyone reading it — including your future self — can understand the system without needing to ask anyone.

---

## 1. The Problem This Project Solves

You have a model already running in production (the **Champion**). You've trained a new model (the **Challenger**) that you *think* is better. But you can't just swap it in overnight — if it turns out to be worse, it could hurt real users or real business decisions.

The safe way to handle this is to run both models **at the same time**, in production, side by side:

- Send most of the traffic (e.g. 90%) to the trusted Champion.
- Send a small slice (e.g. 10%) to the new Challenger.
- Log every prediction from both models.
- Wait for the real-world outcome of each prediction to become known.
- Compare the two models' real performance using real data.
- Only promote the Challenger to be the new Champion if it actually proves itself better.

This is the same pattern used by large tech companies for recommendation systems, fraud detection, and credit scoring — a way to test a new model safely, without betting the whole system on it.

---

## 2. What We Actually Built

A working FastAPI service with the following capabilities:

1. **`POST /predict`** — accepts an applicant's details (age, income, credit score, etc.), randomly routes the request to either the Champion or the Challenger model, returns a prediction, and logs everything to a database.
2. **`POST /feedback`** — once the real-world outcome becomes known (e.g. the loan actually got repaid or defaulted), this endpoint updates the original log entry with that outcome.
3. **`analyze_results.py`** — a script you run manually (weekly, monthly, whenever) that pulls all the labeled data from the log and compares the Champion's and Challenger's real accuracy, precision, recall, and F1 score.
4. **`train_models.py`** — a one-time helper script used to generate two trained models (since no real dataset was available), so the API had something real to serve.

Everything was built file by file, and every piece was actually run and tested — not just written and assumed to work.

---

## 3. System Workflow (Diagram)

This shows how a single request flows through the system, and how feedback later closes the loop.

```
                         ┌───────────────────────┐
                         │       Client App        │
                         │  (sends applicant data)  │
                         └────────────┬─────────────┘
                                      │  POST /predict
                                      ▼
                         ┌───────────────────────┐
                         │       FastAPI App        │
                         │      (app/main.py)       │
                         └────────────┬─────────────┘
                                      ▼
                         ┌───────────────────────┐
                         │      Traffic Router       │
                         │   (app/core/router.py)    │
                         │   random() < 0.10 ?        │
                         └──────┬───────────┬────────┘
                       90%      │           │      10%
                                ▼           ▼
                     ┌──────────────┐ ┌──────────────┐
                     │   CHAMPION    │ │  CHALLENGER   │
                     │ Logistic Reg. │ │ Random Forest │
                     │ (predictor.py)│ │ (predictor.py)│
                     └───────┬───────┘ └───────┬───────┘
                              │                 │
                              └────────┬────────┘
                                       ▼
                         ┌───────────────────────┐
                         │    Prediction Logger      │
                         │  (app/services/logger.py) │
                         │  saves: request_id,        │
                         │  model_used, input,        │
                         │  prediction, timestamp,     │
                         │  actual_outcome = NULL      │
                         └────────────┬─────────────┘
                                      ▼
                         ┌───────────────────────┐
                         │    Response to Client     │
                         │ {request_id, prediction,   │
                         │  probability, model_used}  │
                         └───────────────────────┘

              ── Later, once the real-world outcome is known ──

                         ┌───────────────────────┐
                         │      Client / System      │
                         │      POST /feedback        │
                         │ {request_id, actual_outcome}│
                         └────────────┬─────────────┘
                                      ▼
                         ┌───────────────────────┐
                         │  Logger finds the row by   │
                         │  request_id and fills in   │
                         │  actual_outcome             │
                         └───────────────────────┘

                  ── Offline analysis (run manually, anytime) ──

                         ┌───────────────────────┐
                         │    analyze_results.py     │
                         │  groups logged rows by     │
                         │  model_used, compares       │
                         │  accuracy / precision /     │
                         │  recall / F1, and prints    │
                         │  a verdict                  │
                         └───────────────────────┘
```

**The key idea:** every prediction and every later feedback event are linked by the same `request_id`. That's what makes it possible to fairly compare the Champion's and Challenger's real-world performance afterward — each row in the database tells you exactly which model made a call, what it predicted, and what actually happened.

---

## 4. Final Project Structure

```
champion_challenger_api/
│
├── app/
│   ├── main.py                     # FastAPI app + route definitions (/predict, /feedback)
│   │
│   ├── models/                     # trained model artifacts (not code)
│   │   ├── champion_model.pkl      # current production model (Logistic Regression)
│   │   └── challenger_model.pkl    # new model being tested (Random Forest)
│   │
│   ├── core/
│   │   ├── config.py               # CHALLENGER_TRAFFIC_PERCENT and file paths
│   │   ├── schema.py               # Pydantic request/response models
│   │   └── router.py               # decides champion vs challenger (random split logic)
│   │
│   ├── services/
│   │   ├── predictor.py            # loads .pkl models once at startup, runs predictions
│   │   └── logger.py               # writes/updates prediction rows in SQLite
│   │
│   └── logs/
│       └── predictions.db          # SQLite database — every request, prediction, and outcome
│
├── train_models.py                 # one-time script to generate the two .pkl model files
├── analyze_results.py              # standalone script — run manually to compare models
├── requirements.txt                # Python dependencies
└── README.md                       # this file
```

---

## 5. How Each File Was Built and What It Does

### `train_models.py` (helper script, not part of the live API)

Since no real dataset was available, this script generates 5,000 synthetic loan applications (age, income, credit score, existing loans, employment years) using a realistic underlying approval formula plus random noise. It then trains two different models on that same data:

- **Champion** — a `LogisticRegression` model, saved as `champion_model.pkl`
- **Challenger** — a `RandomForestClassifier`, saved as `challenger_model.pkl`

Each `.pkl` file stores both the trained model and the exact order of input features it expects, so the API can reconstruct the input correctly later.

This script was run once:
```
Champion acc: 0.951
Challenger acc: 0.95
Saved to: .../app/models
```

It is **not** meant to be part of the permanent API code — it is a one-time tool to produce the two `.pkl` files. In a real project, these files would instead come from your actual model training pipeline.

---

### `app/core/config.py`

Holds all the tunable settings in one place:

- `CHALLENGER_TRAFFIC_PERCENT = 0.10` — the single number that controls what fraction of traffic goes to the Challenger. This is the one line you change to shift more or less traffic to the new model over time.
- File paths for both models and the predictions database, built automatically from the project's folder location so the code works regardless of which machine it runs on.

---

### `app/core/schema.py`

Defines the exact shape of every request and response using Pydantic, so FastAPI can validate incoming data automatically and reject anything malformed:

- `PredictRequest` — the input fields required to make a prediction, with validation rules (e.g. `credit_score` must be between 300 and 850).
- `PredictResponse` — what the API returns: `request_id`, `prediction`, `probability`, `model_used`, `timestamp`.
- `FeedbackRequest` / `FeedbackResponse` — the contract for submitting and confirming a real-world outcome.

---

### `app/core/router.py`

This is the single most important business rule in the whole system, and it's kept isolated in its own tiny file so it's easy to find and adjust:

```python
def choose_model() -> str:
    return "challenger" if random.random() < CHALLENGER_TRAFFIC_PERCENT else "champion"
```

It generates a random number between 0 and 1. If it falls below the configured threshold (0.10), the request goes to the Challenger; otherwise it goes to the Champion. Over many requests, this produces roughly a 90/10 split, which was verified during testing.

---

### `app/services/predictor.py`

Loads both `.pkl` models into memory **once**, when the application starts — not on every request, which would be slow. It exposes a single `predict()` function that:

1. Takes the name of the chosen model (`"champion"` or `"challenger"`).
2. Builds the input into the exact feature order the model expects.
3. Runs `.predict_proba()` to get a probability.
4. Converts that probability into a final label (`"approved"` or `"rejected"`) using a 0.5 threshold.

---

### `app/services/logger.py`

Handles all reads and writes to the prediction log, backed by SQLite (chosen over plain CSV so the log survives restarts and can be queried directly). It provides:

- `init_db()` — creates the `predictions` table if it doesn't already exist.
- `log_prediction()` — inserts a new row every time `/predict` is called, with `actual_outcome` left empty (`NULL`) since the real result isn't known yet.
- `update_feedback()` — finds the row by `request_id` and fills in the real outcome once it becomes known. Returns `False` if the ID doesn't exist, which the API turns into a `404` error.
- `fetch_all()` — returns every row, used later by `analyze_results.py`.

---

### `app/main.py`

Wires everything together into the actual FastAPI application:

- **`GET /health`** — a simple check to confirm the server is running.
- **`POST /predict`** — calls the router to pick a model, calls the predictor to get a result, generates a unique `request_id` and timestamp, logs everything, and returns the prediction to the client.
- **`POST /feedback`** — updates the logged row for a given `request_id` with the real outcome, or returns a `404` if that ID was never logged.

`app/`, `app/core/`, and `app/services/` each needed an empty `__init__.py` file added so Python would treat them as proper packages that could be imported from `main.py`.

---

### `analyze_results.py`

A standalone script — never run automatically, only run manually when you want to check how the models are actually doing in the real world. It:

1. Pulls every logged row where `actual_outcome` is filled in (i.e. feedback has come back).
2. Splits the rows by which model handled them.
3. Calculates accuracy, precision, recall, and F1 score separately for the Champion and the Challenger.
4. Refuses to give a verdict if either model has fewer than 200 labeled samples — a small sample size would be statistically misleading.
5. Once there's enough data, prints a verdict: whether the Challenger is winning, losing, or too close to call.

---

## 6. Everything Was Tested, Not Just Written

Each piece was verified working, in this order:

1. **Model training** — ran `train_models.py`, confirmed both `.pkl` files were created with reasonable accuracy (95.1% Champion, 95.0% Challenger).
2. **Server startup** — ran `uvicorn app.main:app --reload`, confirmed the server started and `/docs` (the interactive Swagger UI) loaded correctly.
3. **`/predict` endpoint** — sent a real request through Swagger UI, got back a valid response including a `request_id`, a prediction, a probability, and which model (`champion`) handled it.
4. **`/feedback` endpoint** — used that same `request_id` to submit a real outcome, got back a confirmation that the row was updated.
5. **Database verification** — queried `predictions.db` directly and confirmed the row contained the correct prediction *and* the correct `actual_outcome`, proving the two endpoints were correctly linked by `request_id`.
6. **`analyze_results.py`** — ran the script and confirmed it correctly reported 1 labeled sample for the Champion, 0 for the Challenger, and correctly refused to give a verdict due to insufficient sample size.

At every step, the actual output was checked against what was expected — nothing was assumed to work without proof.

---

## 7. How to Run This Project Yourself

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the two trained models (one-time step)
python train_models.py

# 4. Start the API
uvicorn app.main:app --reload

# 5. Open the interactive docs in your browser
# http://127.0.0.1:8000/docs
```

From there, use `/predict` to generate predictions, `/feedback` to submit real outcomes for any `request_id` you received, and run `python analyze_results.py` at any time to compare the two models.

---

## 8. What Happens Next (Promotion Decision)

- **If the Challenger wins** (meaningfully higher accuracy on enough real data) → gradually raise `CHALLENGER_TRAFFIC_PERCENT` in `config.py` (10% → 50% → 100%), and eventually replace `champion_model.pkl` with the challenger's file, retiring the old Champion.
- **If the Challenger loses** → discard `challenger_model.pkl` without ever promoting it, and go train a different candidate model.

This is exactly the safe rollout pattern the project set out to build: two models running side by side, real outcomes tracked, and a data-driven decision made only once there's enough evidence.