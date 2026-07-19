# Multichannel-Social-Media-Sentiment-Engine-End-to-End-NLP-Pipeline

Multichannel Sentiment Engine built an end-to-end NLP pipeline using Python (VADER) to analyze sentiment in Twitter & review data. Processed raw CSVs in VS Code, then engineered interactive Power BI/Tableau dashboards to visualize brand reputation and customer KPIs.

## CSV inputs

`analysis.py` supports the original no-header Twitter training CSV and headered social or review exports. It detects text columns named `Tweet_Content`, `Tweet Text`, `tweet_text`, `full_text`, `review`, `review_text`, or `text`, so [Xquik CSV exports](https://github.com/Xquik-dev/x-twitter-scraper/blob/master/task-guides/export-tweets-csv.md) can use the same processing path.

Run `python analysis.py` to process `twitter_training.csv` into `Processed_Sentiment.csv`.
