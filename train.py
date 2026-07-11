import pandas as pd
import joblib

from preprocess import clean_text

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("=" * 50)
print(" FAKE NEWS DETECTION MODEL TRAINING ")
print("=" * 50)

# -----------------------------
# Step 1 : Load Dataset
# -----------------------------
print("\nStep 1: Loading Dataset...")

fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

# Labels
fake["label"] = 0
true["label"] = 1

# Merge datasets
data = pd.concat([fake, true], ignore_index=True)

# Shuffle
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Dataset Shape:", data.shape)

# -----------------------------
# Step 2 : Prepare Content
# -----------------------------
print("\nStep 2: Cleaning Text...")

data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

# Combine title + text
data["content"] = data["title"] + " " + data["text"]

cleaned = []

for i, article in enumerate(data["content"]):
    cleaned.append(clean_text(article))

    if (i + 1) % 5000 == 0:
        print(f"Processed {i+1} articles...")

data["content"] = cleaned

X = data["content"]
y = data["label"]

# -----------------------------
# Step 3 : TF-IDF
# -----------------------------
print("\nStep 3: TF-IDF Vectorization...")

vectorizer = TfidfVectorizer(max_features=10000)

X = vectorizer.fit_transform(X)

# -----------------------------
# Step 4 : Split
# -----------------------------
print("\nStep 4: Splitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -----------------------------
# Step 5 : Train
# -----------------------------
print("\nStep 5: Training Logistic Regression...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# -----------------------------
# Step 6 : Evaluate
# -----------------------------
print("\nStep 6: Evaluating Model...")

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report\n")

print(classification_report(y_test, prediction))

# -----------------------------
# Step 7 : Save Model
# -----------------------------
print("\nStep 7: Saving Model...")

joblib.dump(model, "model/fake_news_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Model Saved Successfully!")

print("\nTraining Completed Successfully!")