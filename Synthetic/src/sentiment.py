from textblob import TextBlob


def get_sentiment_score(texts):
    """
    texts: list of strings (news articles)
    returns: average sentiment score
    """

    if not texts:
        return 0.0

    scores = []

    for text in texts:
        blob = TextBlob(text)
        scores.append(blob.sentiment.polarity)  # -1 to +1

    return sum(scores) / len(scores)