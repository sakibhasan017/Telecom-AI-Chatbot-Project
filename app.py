from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request, jsonify

from search_engine import TelecomSearchEngine
from chatbot_engine import TelecomChatbotEngine
from eta_predictor import ETAPredictor

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = os.getenv("TELECOM_DATASET_PATH", str(BASE_DIR / "cleaned_telecom_dataset.csv"))

app = Flask(__name__)


def load_dataset() -> pd.DataFrame:
    path = Path(DATASET_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put your CSV there or set TELECOM_DATASET_PATH."
        )
    return pd.read_csv(path, low_memory=False)


df = load_dataset()
search_engine = TelecomSearchEngine(df)
chatbot_engine = TelecomChatbotEngine(df)
eta_model = ETAPredictor(df)


@app.route("/")
def home():
    return render_template("search.html", active_page="search", schema=search_engine.schema())


@app.route("/chatbot")
def chatbot():
    try:
        eta_schema = eta_model.form_schema()
    except Exception:
        eta_schema = {
            "categorical_fields": [],
            "numeric_fields": [],
            "time_fields": [],
            "defaults": {},
            "trained": False,
            "mae": None,
        }

    return render_template(
        "chatbot.html",
        active_page="chatbot",
        schema=chatbot_engine.schema(),
        stats={"rows": int(len(df)), "columns": int(len(df.columns))},
        eta_schema=eta_schema,
    )


@app.route("/api/schema")
def api_schema():
    return jsonify(search_engine.schema())


@app.route("/api/lookup", methods=["POST"])
def api_lookup():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(search_engine.lookup_ticket(payload.get("ticket_no"), payload.get("scrid")))
    except Exception as e:
        return jsonify({"ok": False, "message": f"Lookup error: {e}", "rows": []}), 500


@app.route("/api/search", methods=["POST"])
def api_search():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(search_engine.search(payload))
    except Exception as e:
        return jsonify({"ok": False, "message": f"Search error: {e}", "rows": []}), 500


@app.route("/api/aggregate", methods=["POST"])
def api_aggregate():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(search_engine.aggregate(payload))
    except Exception as e:
        return jsonify({"ok": False, "message": f"Aggregation error: {e}", "rows": []}), 500


@app.route("/api/mttr", methods=["POST"])
def api_mttr():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(search_engine.mttr_by_group(payload.get("group_field")))
    except Exception as e:
        return jsonify({"ok": False, "message": f"MTTR error: {e}", "rows": []}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(chatbot_engine.answer_question(payload.get("message", "")))
    except Exception as e:
        return jsonify({
            "ok": False,
            "answer": f"Chatbot error: {e}",
            "highlights": [],
            "table": [],
            "chart": None
        }), 500


@app.route("/api/eta/predict", methods=["POST"])
def api_eta_predict():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(eta_model.predict(payload))
    except Exception as e:
        return jsonify({
            "ok": False,
            "message": f"ETA prediction error: {e}",
            "predicted_hours": None,
            "lower_bound": None,
            "upper_bound": None,
            "mae": None
        }), 500


if __name__ == "__main__":
    app.run(debug=True)