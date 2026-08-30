import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("=" * 50)
print(" PHISHING EMAIL ML TRAINING")
print("=" * 50)

# --------------------------------------------------
# 1. DATASET
# --------------------------------------------------

DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "Data",
    "phishingemails.csv"
)

print("\nLoading dataset...")
print("Dataset:", DATA_PATH)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATA_PATH}"
    )

# Read only required columns
df = pd.read_csv(
    DATA_PATH,
    usecols=["body", "label"],
    on_bad_lines="skip"
)

print("\nDataset loaded successfully.")
print("Rows:", len(df))
print("Columns:", list(df.columns))

# --------------------------------------------------
# 2. CLEAN DATA
# --------------------------------------------------

df = df.dropna(subset=["body", "label"])

df["body"] = df["body"].astype(str)
df["label"] = pd.to_numeric(df["label"], errors="coerce")

df = df.dropna(subset=["label"])

# Keep binary labels only
df = df[df["label"].isin([0, 1])]

print("\nAfter cleaning:", len(df), "emails")

print("\nClass distribution:")
print(df["label"].value_counts())

# --------------------------------------------------
# 3. FEATURES AND TARGET
# --------------------------------------------------

X = df["body"]
y = df["label"].astype(int)

# --------------------------------------------------
# 4. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 5. TF-IDF
# --------------------------------------------------

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=20000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF features:", X_train_tfidf.shape[1])

# --------------------------------------------------
# 6. LOGISTIC REGRESSION
# --------------------------------------------------

print("\nTraining Logistic Regression...")

lr = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr.fit(X_train_tfidf, y_train)

lr_pred = lr.predict(X_test_tfidf)
lr_accuracy = accuracy_score(y_test, lr_pred)

print("Logistic Regression Accuracy:",
      round(lr_accuracy * 100, 2), "%")

# --------------------------------------------------
# 7. NAIVE BAYES
# --------------------------------------------------

print("\nTraining Naive Bayes...")

nb = MultinomialNB()

nb.fit(X_train_tfidf, y_train)

nb_pred = nb.predict(X_test_tfidf)
nb_accuracy = accuracy_score(y_test, nb_pred)

print("Naive Bayes Accuracy:",
      round(nb_accuracy * 100, 2), "%")

# --------------------------------------------------
# 8. RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_tfidf, y_train)

rf_pred = rf.predict(X_test_tfidf)
rf_accuracy = accuracy_score(y_test, rf_pred)

print("Random Forest Accuracy:",
      round(rf_accuracy * 100, 2), "%")

# --------------------------------------------------
# 9. RESULTS
# --------------------------------------------------

print("\n" + "=" * 50)
print(" MODEL RESULTS")
print("=" * 50)

print(
    f"Logistic Regression : {lr_accuracy * 100:.2f}%"
)

print(
    f"Naive Bayes         : {nb_accuracy * 100:.2f}%"
)

print(
    f"Random Forest       : {rf_accuracy * 100:.2f}%"
)

# Select best model
models = {
    "logistic_regression": (lr, lr_accuracy),
    "naive_bayes": (nb, nb_accuracy),
    "random_forest": (rf, rf_accuracy)
}

best_name, (best_model, best_accuracy) = max(
    models.items(),
    key=lambda x: x[1][1]
)

print("\nBest Model:", best_name)
print(
    f"Best Accuracy: {best_accuracy * 100:.2f}%"
)

# --------------------------------------------------
# 10. SAVE MODEL
# --------------------------------------------------

MODEL_DIR = os.path.join(
    os.path.dirname(__file__),
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "phishing_model.pkl")
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
)

print("\nModels saved successfully:")
print("models/phishing_model.pkl")
print("models/tfidf_vectorizer.pkl")

# --------------------------------------------------
# 11. REPORT
# --------------------------------------------------

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        best_model.predict(X_test_tfidf)
    )
)

print("\n" + "=" * 50)
print(" TRAINING COMPLETE")
print("=" * 50)