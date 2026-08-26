import sqlite3
import json
from app.core.config import PREDICTIONS_DB_PATH


def _get_connection():
    PREDICTIONS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(PREDICTIONS_DB_PATH)
    return conn


def init_db():
    """Creates the predictions table if it doesn't already exist."""
    conn = _get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            request_id      TEXT PRIMARY KEY,
            timestamp       TEXT NOT NULL,
            model_used      TEXT NOT NULL,
            input_features  TEXT NOT NULL,
            prediction      TEXT NOT NULL,
            probability     REAL NOT NULL,
            actual_outcome  TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def log_prediction(request_id, timestamp, model_used, input_features, prediction, probability):
    """Writes a new row for a fresh prediction. actual_outcome starts as NULL."""
    conn = _get_connection()
    conn.execute(
        """
        INSERT INTO predictions
            (request_id, timestamp, model_used, input_features, prediction, probability, actual_outcome)
        VALUES (?, ?, ?, ?, ?, ?, NULL)
        """,
        (request_id, timestamp, model_used, json.dumps(input_features), prediction, probability),
    )
    conn.commit()
    conn.close()


def update_feedback(request_id, actual_outcome) -> bool:
    """
    Updates the actual_outcome for an existing row.
    Returns True if a row was updated, False if request_id wasn't found.
    """
    conn = _get_connection()
    cursor = conn.execute(
        "UPDATE predictions SET actual_outcome = ? WHERE request_id = ?",
        (actual_outcome, request_id),
    )
    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()
    return updated


def fetch_all():
    """Returns every row as a list of dicts — used by analyze_results.py."""
    conn = _get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM predictions").fetchall()
    conn.close()
    return [dict(row) for row in rows]