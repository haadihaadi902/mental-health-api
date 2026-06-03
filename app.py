from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
import os
from google import genai

app = Flask(__name__)
CORS(app)

model = joblib.load("mental_health_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


suicide_keywords = [
    "suicide", "kill myself", "end my life", "want to die",
    "dont want to live", "don't want to live", "die",
    "self harm", "self-harm", "end it all"
]

stress_keywords = [
    "stress", "stressed", "pressure", "overwhelmed",
    "exam", "exams", "workload", "burnout", "tension"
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
        return "Medium" if confidence >= 70 else "Low-Medium"
    elif condition == "Depression":
        return "High" if confidence >= 70 else "Medium"
    elif condition == "Suicidal":
        return "Emergency"
    return "Unknown"


def get_basic_recommendation(condition):
    recommendations = {
        "Normal": "You appear to be doing well. Continue healthy habits and self-care.",
        "Anxiety": "Practice deep breathing, reduce caffeine, and take short breaks.",
        "Stress": "Create a study schedule, rest properly, and manage workload.",
        "Depression": "Talk to a trusted person and consider professional support.",
        "Suicidal": "Contact emergency services or a crisis helpline immediately."
    }
    return recommendations.get(condition, "Take care and seek help if needed.")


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

    basic_recommendation = get_basic_recommendation(condition)

    return {
        "condition": condition,
        "confidence": float(round(confidence, 2)),
        "risk_level": risk_level,
        "basic_recommendation": basic_recommendation
    }


def generate_ai_recommendation(user_text):
    if client is None:
        return "AI suggestion is currently unavailable."

    prompt = f"""
User text:
"{user_text}"

Give a short, safe, supportive mental health suggestion.
Do not diagnose.
Do not claim to be a doctor.
Use simple language.
Keep it under 90 words.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        return response.text

    except Exception as e:
        return f"Gemini error: {str(e)}"


@app.route("/")
def home():
    return jsonify({
        "message": "Mental Health API Running Successfully"
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Please provide text"}), 400

    text = data["text"]
    result = final_prediction(text)

    return jsonify(result)


@app.route("/suggest", methods=["POST"])
def suggest():
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Please provide text"}), 400

    text = data["text"]
    ai_suggestion = generate_ai_recommendation(text)

    return jsonify({
        "ai_suggestion": ai_suggestion
    })


if __name__ == "__main__":
    print("Gemini key loaded:", bool(GEMINI_API_KEY))
    app.run(debug=True)