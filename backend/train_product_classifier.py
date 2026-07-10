from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "product_classifier.joblib"


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def combine_text_columns(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return (
        df[columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def infer_text_columns(df: pd.DataFrame, label_column: str) -> list[str]:
    ignored = {label_column}
    preferred_words = ("product", "title", "name", "brand",
                       "company", "model", "category", "description")
    preferred = [
        column
        for column in df.columns
        if column not in ignored and any(word in column.lower() for word in preferred_words)
    ]
    if preferred:
        return preferred

    return [column for column in df.columns if column not in ignored]


def train_model(
    data_path: Path,
    label_column: str,
    text_columns: list[str] | None,
    model_path: Path,
) -> None:
    df = read_table(data_path)
    if label_column not in df.columns:
        raise ValueError(
            f"Label column '{label_column}' not found. Available columns: {list(df.columns)}")

    selected_text_columns = text_columns or infer_text_columns(
        df, label_column)
    missing = [
        column for column in selected_text_columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"Text columns not found: {missing}. Available columns: {list(df.columns)}")

    clean_df = df.dropna(subset=[label_column]).copy()
    x = combine_text_columns(clean_df, selected_text_columns)
    y = clean_df[label_column].astype(str)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if y.nunique() > 1 else None,
    )

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("classifier", LogisticRegression(
                max_iter=1000, class_weight="balanced")),
        ]
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print("Used text columns:", selected_text_columns)
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report:")
    print(classification_report(y_test, predictions))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "label_column": label_column,
            "text_columns": selected_text_columns,
        },
        model_path,
    )
    print(f"\nSaved classifier model to: {model_path}")


def predict(model_path: Path, text: str) -> None:
    bundle = joblib.load(model_path)
    model = bundle["model"]
    prediction = model.predict([text])[0]
    print(f"Predicted class: {prediction}")

    if hasattr(model.named_steps["classifier"], "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        classes = model.named_steps["classifier"].classes_
        best_index = probabilities.argmax()
        print(f"Confidence: {probabilities[best_index]:.2%}")
        print("Class probabilities:")
        for class_name, probability in sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True):
            print(f"  {class_name}: {probability:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or use a TV/product classification model.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--data", required=True,
                              type=Path, help="Cleaned CSV/XLSX file.")
    train_parser.add_argument("--label-column", required=True,
                              help="Target column, e.g. brand/category/company.")
    train_parser.add_argument(
        "--text-columns", nargs="*", help="Columns used as product text.")
    train_parser.add_argument(
        "--model-output", type=Path, default=DEFAULT_MODEL_PATH)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH)
    predict_parser.add_argument(
        "--text", required=True, help="Product text to classify.")

    args = parser.parse_args()
    if args.command == "train":
        train_model(args.data, args.label_column,
                    args.text_columns, args.model_output)
    elif args.command == "predict":
        predict(args.model, args.text)


if __name__ == "__main__":
    main()
