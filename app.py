from flask import Flask, render_template, request
import joblib
import nltk
from preprocess import clean_text

# Download stopwords if they are not already available
nltk.download("stopwords")

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    news = request.form["news"]

    # Clean the text
    news = clean_text(news)

    # Convert to TF-IDF
    vector = vectorizer.transform([news])

    # Predict
    prediction = model.predict(vector)

    # Prediction confidence
    probability = model.predict_proba(vector)
    confidence = round(max(probability[0]) * 100, 2)

    if prediction[0] == 0:
        result = "❌ Fake News"
    else:
        result = "✅ Real News"

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(debug=True)