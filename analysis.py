import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    if pd.isna(text): return 0, "Neutral"
    score = analyzer.polarity_scores(str(text))['compound']
    label = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
    return score, label

# 1. Load the CSV WITHOUT headers and assign names manually
# Column 3 (index 3) is where your text "im getting on borderlands..." lives.
col_names = ['ID', 'Entity', 'Original_Sentiment', 'Tweet_Content']
df_twitter = pd.read_csv('twitter_training.csv', names=col_names, header=None, encoding='latin1')

# 2. Run the analysis on the 'Tweet_Content' column
print("Analyzing data... please wait.")
df_twitter[['AI_Score', 'AI_Sentiment']] = df_twitter['Tweet_Content'].apply(lambda x: pd.Series(get_sentiment(x)))

# 3. Save the clean file
df_twitter.to_csv('Processed_Sentiment.csv', index=False)
print("Success! Processed_Sentiment.csv created with headers.")
