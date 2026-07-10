import pandas as pd
import joblib

from preprocess import clean_text

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("Step 1: Loading Dataset...")

# Load Dataset
fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

# Labels
fake["label"] = 0
true["label"] = 1

# Merge datasets
data = pd.concat([fake, true], ignore_index=True)

# Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Step 2: Cleaning Text...")

# Clean text
data["text"] = data["text"].apply(clean_text)

# Features and Labels
X = data["text"]
y = data["label"]

print("Step 3: TF-IDF Vectorization...")

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)

print("Step 4: Splitting Dataset...")

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Step 5: Training Logistic Regression Model...")

# Train Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Step 6: Predicting...")

# Prediction
prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, prediction))

print("Step 7: Saving Model...")

# Save Model
joblib.dump(model, "model/fake_news_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("\nModel Saved Successfully!")