# Champion-Challenger (A/B Testing) for ML Models — Production Guide

## 1. Concept (Simple Explanation)

Imagine you have an **old model (Champion)** that's already running in production — say, a Logistic Regression model. Now you've trained a **new model (Challenger)** — a Random Forest — that you believe performs better.

The problem: you can't simply replace the old model overnight. If the new model turns out to actually be worse, it could hurt the entire product experience for real users.

The solution: keep **both models live at the same time**. Send a small slice of real incoming traffic (say 10%) to the Challenger, and the remaining 90% to the Champion. Log every prediction from both models along with their actual outcomes. After collecting enough data over days or weeks, compare the two — if the Challenger performs better, promote it to be the new Champion.

This is the exact pattern used by Netflix, Amazon, and virtually every serious ML product (recommendations, fraud detection, credit scoring) to **safely** roll out a new model without risking the whole system.

---

## 2. System Design — Flow

```
                         ┌─────────────────────┐
                         │      Client App      │
                         │ (sends input JSON)   │
                         └──────────┬───────────┘
                                    │  POST /predict
                                    ▼
                         ┌─────────────────────┐
                         │     FastAPI App      │
                         │   (main.py entry)    │
                         └──────────┬───────────┘
                                    ▼
                         ┌─────────────────────┐
                         │   Traffic Router      │
                         │ (router.py)           │
                         │ random() < 0.10 ?      │
                         └──────┬───────┬────────┘
                    90% traffic│       │10% traffic
                                ▼       ▼
                     ┌──────────────┐ ┌──────────────┐
                     │   CHAMPION    │ │  CHALLENGER   │
                     │ Logistic Reg. │ │ Random Forest │
                     │ champion.pkl  │ │ challenger.pkl│
                     └───────┬───────┘ └───────┬───────┘
                              │                 │
                              └────────┬────────┘
                                       ▼
                         ┌─────────────────────┐
                         │   Prediction Logger   │
                         │   (logger.py)         │
                         │ saves: request_id,    │
                         │ model_used, input,    │
                         │ prediction, timestamp │
                         └──────────┬───────────┘
                                    ▼
                         ┌─────────────────────┐
                         │  Response to Client   │
                         └─────────────────────┘

                    ── Later, when the true outcome is known ──

                         ┌─────────────────────┐
                         │  Client / System      │
                         │ POST /feedback         │
                         │ {request_id, actual}   │
                         └──────────┬───────────┘
                                    ▼
                         ┌─────────────────────┐
                         │  Updates same log row  │
                         │  with actual_outcome   │
                         └─────────────────────┘

                    ── Offline analysis (weekly/manual) ──

                         ┌─────────────────────┐
                         │  analyze_results.py   │
                         │ groups logs by model,  │
                         │ compares accuracy,     │
                         │ precision, recall       │
                         └─────────────────────┘
```

**Key idea:** both the prediction and the outcome are linked by the same `request_id`, so later you can fairly compare the real-world performance of both models.

---

## 3. Folder Structure (with reasoning)

```
champion_challenger_api/
│
├── app/
│   ├── main.py                # FastAPI app + route definitions (/predict, /feedback)
│   │
│   ├── models/                     # trained model artifacts (not code)
│   │   ├── champion_model.pkl      # current production model
│   │   └── challenger_model.pkl    # new model being tested
│   │
│   ├── core/
│   │   ├── config.py          # CHALLENGER_TRAFFIC_PERCENT = 0.10 (easy to tune)
│   │   ├── schema.py          # Pydantic classes: PredictRequest, PredictResponse, FeedbackRequest
│   │   └── router.py          # decides champion vs challenger (random split logic)
│   │
│   ├── services/
│   │   ├── predictor.py       # loads .pkl models once at startup, runs .predict()
│   │   └── logger.py          # writes/updates prediction rows (CSV or SQLite)
│   │
│   └── logs/
│       └── predictions.db     # stores every request + prediction + later outcome
│
├── analyze_results.py         # standalone script — run manually to compare models
├── requirements.txt
└── README.md
```

**Why organize it this way?**
- `models/` holds only artifacts, separate from code — so swapping in a new model just means replacing a file, not touching logic.
- `core/router.py` is its own file because the traffic-split logic is the single most important business rule here — it should be easy to find and tune.
- `services/logger.py` is separate so that how you log (CSV → database → cloud) can change later without touching the rest of the code.
- `analyze_results.py` sits at the root as a standalone script because it isn't part of the live API — it's an offline tool you run yourself to generate a report.

---

## 4. API Contract

### `POST /predict`

**Request (what the client sends):**
```json
{
  "age": 34,
  "income": 52000,
  "credit_score": 690,
  "existing_loans": 1,
  "employment_years": 4
}
```

**Response (what the API returns):**
```json
{
  "request_id": "b3f1c2a4-9e21-4d3e-8a2f-1234567890ab",
  "prediction": "approved",
  "probability": 0.81,
  "model_used": "challenger",
  "timestamp": "2026-08-25T10:42:11Z"
}
```

> Always return the `model_used` field — you need it for debugging and later analysis. `request_id` is the unique ID that links this prediction to its feedback.

---

### `POST /feedback` (once the real outcome is known)

**Request:**
```json
{
  "request_id": "b3f1c2a4-9e21-4d3e-8a2f-1234567890ab",
  "actual_outcome": "approved"
}
```

**Response:**
```json
{
  "status": "updated",
  "request_id": "b3f1c2a4-9e21-4d3e-8a2f-1234567890ab"
}
```

This endpoint updates the same row created at `/predict` time, filling in the `actual_outcome` column.

---

## 5. Logging Schema (log table/CSV structure)

| column          | example value                           | purpose                                |
|-----------------|-------------------------------------------|------------------------------------------|
| request_id      | b3f1c2a4-...                             | links prediction to feedback            |
| timestamp       | 2026-08-25T10:42:11Z                     | for time-based analysis                 |
| model_used      | champion / challenger                     | used to group and compare results        |
| input_features  | {"age":34,"income":52000,...} (JSON)      | debugging, feature drift checks          |
| prediction      | approved                                  | the model's output                       |
| probability     | 0.81                                      | confidence score                        |
| actual_outcome  | approved (NULL until feedback arrives)    | needed to calculate accuracy             |

---

## 6. Implementation Flow (step-by-step)

1. **Startup:** `main.py` loads both models (`champion_model.pkl`, `challenger_model.pkl`) into memory once at startup — not reloaded on every request.
2. **On each request:** `router.py` generates a random number; if it falls below the threshold set in `config.py` (e.g. 0.10), the request goes to the Challenger, otherwise to the Champion.
3. **Prediction:** `predictor.py` calls `.predict()` and `.predict_proba()` on the chosen model.
4. **Logging:** `logger.py` writes a new row — `request_id`, `model_used`, input, prediction, timestamp — with `actual_outcome` left as NULL for now.
5. **Response:** the client receives the prediction, plus `model_used` and `request_id`.
6. **Later:** once the real outcome is known (did the loan actually default, was the candidate actually selected), the client calls `/feedback` with the same `request_id` and the actual outcome.
7. **Analysis:** run `analyze_results.py` manually — it pulls rows for both groups (champion vs challenger) where `actual_outcome` is not NULL, and computes accuracy/precision/recall to compare them.

---

## 7. When Do You Fully Roll Out the Challenger?

- Wait until you have a meaningful sample size (e.g. 200+ feedback rows per model) — deciding on too small a sample is misleading.
- The Challenger's accuracy/precision should be meaningfully better than the Champion's, not just better by chance.
- If the Challenger wins → increase its traffic share in `config.py` (10% → 50% → 100%), then retire the old Champion and promote the Challenger.
- If the Challenger loses → discard it without ever making it `champion.pkl`, and try a different model.

---

### Next Step (if you'd like)
I can also write the actual working code for `router.py`, `logger.py`, and `analyze_results.py` on top of this structure, so students can copy, run, and see the flow work end to end.