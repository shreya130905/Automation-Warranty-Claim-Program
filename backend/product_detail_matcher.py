from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def normalize_text(value: object) -> str:
    return " ".join(str(value).lower().split())


def combine_columns(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    return (
        df[columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .map(normalize_text)
    )


def infer_match_columns(df: pd.DataFrame) -> list[str]:
    preferred_words = ("product", "title", "name", "brand",
                       "company", "model", "serial", "category", "description")
    preferred = [
        column
        for column in df.columns
        if any(word in column.lower() for word in preferred_words)
    ]
    return preferred or df.columns.tolist()


def find_matches(
    master_path: Path,
    query: str,
    match_columns: list[str] | None,
    top_k: int,
    min_score: float,
) -> pd.DataFrame:
    df = read_table(master_path)
    selected_columns = match_columns or infer_match_columns(df)
    missing = [column for column in selected_columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"Match columns not found: {missing}. Available columns: {list(df.columns)}")

    master_text = combine_columns(df, selected_columns)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(
        master_text.tolist() + [normalize_text(query)])

    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    result = df.copy()
    result.insert(0, "match_score", scores)
    result = result[result["match_score"] >= min_score]
    return result.sort_values("match_score", ascending=False).head(top_k)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Match product details from a CSV/XLSX master file.")
    parser.add_argument("--master", required=True, type=Path,
                        help="Master product CSV/XLSX file.")
    parser.add_argument("--query", required=True,
                        help="Product details to search/match.")
    parser.add_argument("--columns", nargs="*",
                        help="Columns to use for matching.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--output", type=Path,
                        help="Optional CSV path to save matches.")
    args = parser.parse_args()

    matches = find_matches(args.master, args.query,
                           args.columns, args.top_k, args.min_score)
    if matches.empty:
        print("No matching product found.")
        return

    print(matches.to_string(index=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        matches.to_csv(args.output, index=False)
        print(f"\nSaved matches to: {args.output}")


if __name__ == "__main__":
    main()
