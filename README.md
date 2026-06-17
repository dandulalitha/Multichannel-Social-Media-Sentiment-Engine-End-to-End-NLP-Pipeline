# Multichannel-Social-Media-Sentiment-Engine-End-to-End-NLP-Pipeline
Multichannel Sentiment EngineBuilt an end-to-end NLP pipeline using Python (VADER) to analyze sentiment in Twitter &amp; review data. Processed raw CSVs in VS Code, then engineered interactive Power BI/Tableau dashboards to visualize brand reputation and customer KPIs. 

## Import TweetClaw Exports

The analysis script expects a `twitter_training.csv` file with these columns:
`ID`, `Entity`, `Original_Sentiment`, and `Tweet_Content`.

Use `tweetclaw_to_training_csv.py` to convert reviewed
[TweetClaw](https://github.com/Xquik-dev/tweetclaw) JSON exports into that
input shape before running the existing VADER sentiment pipeline:

```bash
python tweetclaw_to_training_csv.py examples/tweetclaw-export.json --output twitter_training.csv
python analysis.py
```

The converter accepts JSON arrays and common wrappers such as `tweets`, `items`,
`data`, and `results`. It maps tweet text, ids, and author names into the
training CSV while keeping sentiment scoring in `analysis.py`.
