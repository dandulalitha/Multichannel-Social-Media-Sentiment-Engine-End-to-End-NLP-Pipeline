import argparse
from pathlib import Path

import pandas as pd

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except ModuleNotFoundError:
    SentimentIntensityAnalyzer = None


DEFAULT_INPUT_PATH = Path("twitter_training.csv")
DEFAULT_OUTPUT_PATH = Path("Processed_Sentiment.csv")
TRAINING_COLUMNS = ["ID", "Entity", "Original_Sentiment", "Tweet_Content"]
TEXT_COLUMN_ALIASES = (
    "Tweet_Content",
    "Tweet Text",
    "tweet_text",
    "full_text",
    "review",
    "review_text",
    "text",
)


def build_analyzer():
    if SentimentIntensityAnalyzer is None:
        raise RuntimeError("Install vaderSentiment before running sentiment analysis.")

    return SentimentIntensityAnalyzer()


def find_text_column(df):
    normalized_columns = {
        str(column).strip().casefold(): column
        for column in df.columns
    }

    for alias in TEXT_COLUMN_ALIASES:
        column = normalized_columns.get(alias.casefold())
        if column is not None:
            return column

    return None


def get_sentiment(text, analyzer):
    if pd.isna(text) or str(text).strip() == "":
        return 0, "Neutral"

    score = analyzer.polarity_scores(str(text))["compound"]
    label = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
    return score, label


def load_sentiment_source(input_path):
    try:
        df = pd.read_csv(
            input_path,
            encoding="utf-8-sig",
            skip_blank_lines=False,
        )
    except UnicodeDecodeError:
        df = pd.read_csv(
            input_path,
            encoding="latin1",
            skip_blank_lines=False,
        )

    text_column = find_text_column(df)
    if text_column is not None:
        return df, text_column

    df = pd.read_csv(
        input_path,
        names=TRAINING_COLUMNS,
        header=None,
        encoding="latin1",
        skip_blank_lines=False,
    )
    return df, "Tweet_Content"


def analyze_file(input_path=DEFAULT_INPUT_PATH, output_path=DEFAULT_OUTPUT_PATH):
    df, text_column = load_sentiment_source(input_path)
    non_empty_mask = df[text_column].fillna("").astype(str).str.strip() != ""
    analyzer = build_analyzer()

    scored_rows = [
        get_sentiment(value, analyzer)
        for value in df.loc[non_empty_mask, text_column]
    ]
    df["AI_Score"] = 0.0
    df["AI_Sentiment"] = "Neutral"
    if scored_rows:
        df.loc[non_empty_mask, "AI_Score"] = [score for score, _label in scored_rows]
        df.loc[non_empty_mask, "AI_Sentiment"] = [label for _score, label in scored_rows]

    df.to_csv(output_path, index=False)
    return df


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze sentiment for social or review CSV files.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Input CSV path.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output CSV path.")
    return parser.parse_args()


def main():
    args = parse_args()
    analyze_file(Path(args.input), Path(args.output))
    print(f"Processed sentiment saved to {args.output}.")


if __name__ == "__main__":
    main()
