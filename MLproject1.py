# ============================================================
# WEEK 3: AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS
# CODOMAX INTERNSHIP PROJECT
# ============================================================

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "D:\\Project\\codomax project\\amazon product review sentiment analysis\\Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv"


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLoading Amazon Reviews Dataset...")

    if DATA_PATH.exists():
        csv_path = DATA_PATH
    else:
        csv_files = list(DATA_DIR.glob("*.csv"))

        if not csv_files:
            print("Dataset not found!")
            print("Place your Kaggle CSV inside the data folder.")
            sys.exit(1)

        csv_path = csv_files[0]

    df = pd.read_csv(csv_path, low_memory=False)

    print("\nDataset Loaded Successfully!")
    print("Dataset Shape:", df.shape)
    print("\nColumns:", df.columns.tolist())

    return df


# ============================================================
# 3. IDENTIFY COLUMNS
# ============================================================

def identify_columns(df):

    review_candidates = [
        "reviews.text",
        "review_text",
        "review",
        "text"
    ]

    rating_candidates = [
        "reviews.rating",
        "rating",
        "review_rating"
    ]

    review_col = next(
        (c for c in review_candidates if c in df.columns),
        None
    )

    rating_col = next(
        (c for c in rating_candidates if c in df.columns),
        None
    )

    if review_col is None or rating_col is None:
        raise ValueError(
            "Review or rating column not found. "
            "Check the dataset column names."
        )

    return review_col, rating_col


# ============================================================
# 4. TEXT CLEANING
# ============================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 5. DATA PREPROCESSING
# ============================================================

def preprocess_data(df, review_col, rating_col):

    print("\nCleaning Dataset...")

    data = df[[review_col, rating_col]].copy()

    data.columns = ["Review", "Rating"]

    data["Rating"] = pd.to_numeric(
        data["Rating"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["Review", "Rating"]
    )

    data = data[
        data["Rating"].between(1, 5)
    ].copy()

    data["Review"] = data["Review"].astype(str)

    data = data[
        data["Review"].str.strip() != ""
    ].copy()

    # Exclude neutral 3-star reviews
    data = data[
        data["Rating"] != 3
    ].copy()

    # Create binary sentiment labels
    data["Sentiment"] = np.where(
        data["Rating"] >= 4,
        1,
        0
    )

    # Clean customer reviews
    data["Cleaned_Review"] = (
        data["Review"].apply(clean_text)
    )

    data = data[
        data["Cleaned_Review"].str.len() > 0
    ].copy()

    data = data.drop_duplicates(
        subset=["Cleaned_Review", "Sentiment"]
    )

    data.reset_index(drop=True, inplace=True)

    print("\nCleaned Dataset:", data.shape)

    print("\nSentiment Distribution:")

    print(
        data["Sentiment"]
        .map({0: "Negative", 1: "Positive"})
        .value_counts()
    )

    if data["Sentiment"].nunique() != 2:
        raise ValueError(
            "Dataset must contain both sentiment classes."
        )

    return data


# ============================================================
# 6. TRAIN TEST SPLIT
# ============================================================

def split_dataset(data):

    X = data["Cleaned_Review"]

    y = data["Sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining Records:", len(X_train))
    print("Testing Records:", len(X_test))

    return X_train, X_test, y_train, y_test


# ============================================================
# 7. BUILD MACHINE LEARNING MODEL
# ============================================================

def build_model():

    model = Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                max_features=30000,
                ngram_range=(1, 2),
                stop_words="english",
                min_df=2
            )
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )

    ])

    return model


# ============================================================
# 8. TRAIN MODEL
# ============================================================

def train_model(model, X_train, y_train):

    print("\nTraining Machine Learning Model...")

    model.fit(X_train, y_train)

    print("Model Training Completed!")

    return model


# ============================================================
# 9. EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    print("\n========== MODEL EVALUATION ==========")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print(f"\nAccuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1 Score  : {f1 * 100:.2f}%")

    report = classification_report(
        y_test,
        predictions,
        target_names=["Negative", "Positive"],
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    with open(
        OUTPUT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

        file.write(
            f"\nAccuracy: {accuracy * 100:.2f}%"
        )

        file.write(
            f"\nPrecision: {precision * 100:.2f}%"
        )

        file.write(
            f"\nRecall: {recall * 100:.2f}%"
        )

        file.write(
            f"\nF1 Score: {f1 * 100:.2f}%"
        )

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Negative", "Positive"],
        cmap="Blues",
        values_format="d"
    )

    plt.title("Amazon Review Sentiment Analysis")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.show()

    plt.close()

    # Save prediction results
    results = pd.DataFrame({
        "Review": X_test.values,
        "Actual": y_test.values,
        "Predicted": predictions
    })

    results["Actual"] = results["Actual"].map({
        0: "Negative",
        1: "Positive"
    })

    results["Predicted"] = results["Predicted"].map({
        0: "Negative",
        1: "Positive"
    })

    results.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False
    )

    return predictions


# ============================================================
# 10. SAVE MODEL
# ============================================================

def save_model(model):

    joblib.dump(
        model,
        OUTPUT_DIR / "sentiment_model.pkl"
    )

    print("\nModel Saved Successfully!")


# ============================================================
# 11. PREDICT NEW REVIEWS
# ============================================================

def predict_review(model):

    print("\n========== LIVE SENTIMENT PREDICTION ==========")

    while True:

        review = input(
            "\nEnter a product review (type exit to stop): "
        ).strip()

        if review.lower() == "exit":
            break

        if not review:
            print("Please enter a valid review.")
            continue

        cleaned = clean_text(review)

        if not cleaned:
            print("No usable review text found.")
            continue

        prediction = model.predict([cleaned])[0]

        probabilities = model.predict_proba([cleaned])[0]

        confidence = max(probabilities) * 100

        sentiment = (
            "POSITIVE"
            if prediction == 1
            else "NEGATIVE"
        )

        print("\nPredicted Sentiment:", sentiment)

        print(f"Confidence: {confidence:.2f}%")

        print("-" * 40)


# ============================================================
# 12. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 55)

    print(" AMAZON PRODUCT REVIEW SENTIMENT ANALYZER ")

    print("=" * 55)

    try:

        df = load_dataset()

        review_col, rating_col = identify_columns(df)

        data = preprocess_data(
            df,
            review_col,
            rating_col
        )

        X_train, X_test, y_train, y_test = (
            split_dataset(data)
        )

        model = build_model()

        model = train_model(
            model,
            X_train,
            y_train
        )

        evaluate_model(
            model,
            X_test,
            y_test
        )

        save_model(model)

        print("\nPROJECT COMPLETED SUCCESSFULLY!")

        predict_review(model)

    except (ValueError, KeyError) as error:

        print("\nError:", error)


# ============================================================
# 13. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()