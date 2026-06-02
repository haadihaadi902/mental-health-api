from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re

app = Flask(__name__)
CORS(app)

# Load trained files
model = joblib.load("mental_health_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")


# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# Suicide safety keywords
suicide_keywords = [
    "suicide",
    "kill myself",
    "end my life",
    "want to die",
    "dont want to live",
    "don't want to live",
    "die",
    "self harm",
    "self-harm",
    "end it all"
]


# Stress safety keywords
stress_keywords = [
    "stress",
    "stressed",
    "pressure",
    "overwhelmed",
    "exam",
    "exams",
    "workload",
    "burnout",
    "tension"
]


def emergency_check(text):
    text = text.lower()
    return any(keyword in text for keyword in suicide_keywords)


def stress_check(text):
    text = text.lower()
    return any(keyword in text for keyword in stress_keywords)


def get_risk_level(condition, confidence):
    if condition == "Normal":
        return "Low"

    elif condition in ["Stress", "Anxiety"]:
        if confidence >= 70:
            return "Medium"
        else:
            return "Low-Medium"

    elif condition == "Depression":
        if confidence >= 70:
            return "High"
        else:
            return "Medium"

    elif condition == "Suicidal":
        return "Emergency"

    return "Unknown"


def predict_condition_with_confidence(text):
    cleaned_text = clean_text(text)

    vector = tfidf.transform([cleaned_text])

    probabilities = model.predict_proba(vector)[0]

    predicted_index = probabilities.argmax()

    condition = le.inverse_transform([predicted_index])[0]

    confidence = probabilities[predicted_index] * 100

    return condition, confidence


def final_prediction(text):

    condition, confidence = predict_condition_with_confidence(text)

    if emergency_check(text):
        condition = "Suicidal"
        risk_level = "Emergency"
        confidence = max(confidence, 90)

    elif stress_check(text) and condition == "Normal":
        condition = "Stress"
        risk_level = "Medium"
        confidence = max(confidence, 70)

    else:
        risk_level = get_risk_level(condition, confidence)

    return {
        "condition": condition,
        "confidence": float(round(confidence, 2)),
        "risk_level": risk_level
    }


@app.route("/")
def home():
    return jsonify({
        "message": "Mental Health API Running Successfully"
    })


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({
            "error": "Please provide text"
        }), 400

    text = data["text"]

    result = final_prediction(text)

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)