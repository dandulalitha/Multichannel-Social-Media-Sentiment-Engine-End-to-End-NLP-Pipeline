import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


TRAINING_COLUMNS = ["ID", "Entity", "Original_Sentiment", "Tweet_Content"]
TEXT_FIELDS = ("text", "full_text", "content", "post_text", "Tweet_Content")
ID_FIELDS = ("id", "id_str", "tweet_id", "post_id")
WRAPPER_FIELDS = ("tweets", "items", "data", "results")


def first_text(record: dict[str, Any]) -> str:
    for field in TEXT_FIELDS:
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def stable_id(record: dict[str, Any], text: str) -> str:
    for field in ID_FIELDS:
        value = record.get(field)
        if value is not None and str(value).strip():
            return str(value).strip()
    source = "|".join(
        str(record.get(field, "")).strip()
        for field in ("url", "username", "author", "created_at")
    )
    digest = hashlib.sha1(f"{source}|{text}".encode("utf-8")).hexdigest()
    return str(int(digest[:12], 16))


def entity_name(record: dict[str, Any], default_entity: str) -> str:
    author = record.get("author")
    if isinstance(author, dict):
        username = author.get("username") or author.get("screen_name") or author.get("name")
        if isinstance(username, str) and username.strip():
            return username.strip()
    for field in ("username", "screen_name", "user", "entity"):
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default_entity


def sentiment_label(record: dict[str, Any], default_sentiment: str) -> str:
    value = record.get("Original_Sentiment") or record.get("sentiment")
    if isinstance(value, str) and value.strip():
        return value.strip().title()
    return default_sentiment


def iter_records(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for field in WRAPPER_FIELDS:
            value = payload.get(field)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [payload]
    return []


def convert_export(
    input_path: Path,
    output_path: Path,
    default_entity: str,
    default_sentiment: str,
) -> int:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    records = iter_records(payload)
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    for record in records:
        text = first_text(record)
        if not text:
            continue

        record_id = stable_id(record, text)
        if record_id in seen:
            continue

        seen.add(record_id)
        rows.append(
            {
                "ID": record_id,
                "Entity": entity_name(record, default_entity),
                "Original_Sentiment": sentiment_label(record, default_sentiment),
                "Tweet_Content": text,
            }
        )

    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TRAINING_COLUMNS)
        writer.writerows(rows)

    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert TweetClaw JSON exports into twitter_training.csv format."
    )
    parser.add_argument("input", type=Path, help="TweetClaw JSON export path")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("twitter_training.csv"),
        help="CSV path to write for analysis.py",
    )
    parser.add_argument(
        "--entity",
        default="Twitter",
        help="Fallback entity when a tweet has no author or entity field",
    )
    parser.add_argument(
        "--sentiment",
        default="Neutral",
        help="Fallback original sentiment label for unlabeled exports",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    count = convert_export(args.input, args.output, args.entity, args.sentiment)
    print(f"Wrote {count} row(s) to {args.output}")


if __name__ == "__main__":
    main()
