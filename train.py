import csv
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from baseline import predict_by_keywords
from preprocess import load_stopwords, tokenize_text


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed.csv"
SLAM_DATA_PATH = BASE_DIR / "data" / "processed_slam.csv"
CAMPUS_HAM_PATH = BASE_DIR / "data" / "campus_ham.csv"
SCAM_SPAM_PATH = BASE_DIR / "data" / "scam_spam.csv"
MODELS_DIR = BASE_DIR / "models"
NB_MODEL_PATH = MODELS_DIR / "nb_model.joblib"
LR_MODEL_PATH = MODELS_DIR / "lr_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"


def load_csv_rows(path: Path) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get("text", "").strip()
            label = row.get("label", "").strip()
            if text and label in {"0", "1"}:
                rows.append((text, int(label)))
    return rows


def load_dataset(paths: list[Path] | None = None) -> tuple[list[str], list[int]]:
    paths = paths or [DATA_PATH, SLAM_DATA_PATH, CAMPUS_HAM_PATH, SCAM_SPAM_PATH]
    texts: list[str] = []
    labels: list[int] = []
    seen: set[tuple[str, int]] = set()
    for path in paths:
        rows = load_csv_rows(path)
        if rows:
            print(f"Loaded {len(rows)} rows from {path}")
        for text, label in rows:
            key = (text, label)
            if key in seen:
                continue
            seen.add(key)
            texts.append(text)
            labels.append(label)
    if not texts:
        raise ValueError("No valid training data found.")
    return texts, labels


def evaluate_model(name: str, y_true: list[int], y_pred: list[int], train_seconds: float, predict_seconds: float) -> dict[str, float | str]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "train_seconds": train_seconds,
        "predict_ms_per_email": predict_seconds / max(len(y_true), 1) * 1000,
    }


def print_comparison(rows: list[dict[str, float | str]]) -> None:
    print("\nModel comparison")
    print("model,accuracy,precision,recall,f1,train_seconds,predict_ms_per_email")
    for row in rows:
        print(
            f"{row['model']},{row['accuracy']:.4f},{row['precision']:.4f},"
            f"{row['recall']:.4f},{row['f1']:.4f},{row['train_seconds']:.4f},"
            f"{row['predict_ms_per_email']:.4f}"
        )


def main() -> None:
    texts, labels = load_dataset()
    train_texts, test_texts, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    stopwords = load_stopwords()
    processed_train = [tokenize_text(text, stopwords) for text in train_texts]
    processed_test = [tokenize_text(text, stopwords) for text in test_texts]

    vectorizer = TfidfVectorizer(
        max_features=8000,
        min_df=2,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform(processed_train)
    x_test = vectorizer.transform(processed_test)

    rows = []

    start = time.perf_counter()
    baseline_pred = predict_by_keywords(test_texts)
    baseline_predict_seconds = time.perf_counter() - start
    rows.append(evaluate_model("Keyword baseline", y_test, baseline_pred, 0.0, baseline_predict_seconds))

    nb_model = MultinomialNB(alpha=1.0, fit_prior=False)
    start = time.perf_counter()
    nb_model.fit(x_train, y_train)
    nb_train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    nb_pred = nb_model.predict(x_test)
    nb_predict_seconds = time.perf_counter() - start
    rows.append(evaluate_model("MultinomialNB", y_test, nb_pred, nb_train_seconds, nb_predict_seconds))

    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    start = time.perf_counter()
    lr_model.fit(x_train, y_train)
    lr_train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    lr_pred = lr_model.predict(x_test)
    lr_predict_seconds = time.perf_counter() - start
    rows.append(evaluate_model("LogisticRegression", y_test, lr_pred, lr_train_seconds, lr_predict_seconds))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(nb_model, NB_MODEL_PATH)
    joblib.dump(lr_model, LR_MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print_comparison(rows)
    print("\nMultinomialNB classification report")
    print(classification_report(y_test, nb_pred, target_names=["Ham", "Spam"], zero_division=0))
    print("Confusion matrix [[TN, FP], [FN, TP]]")
    matrix = confusion_matrix(y_test, nb_pred, labels=[0, 1])
    print(matrix)
    tn, fp, fn, tp = matrix.ravel()
    print(f"False positives (normal mail blocked): {fp}")
    print(f"False negatives (spam missed): {fn}")
    print(f"\nSaved model to {NB_MODEL_PATH}")
    print(f"Saved vectorizer to {VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
