import os
import json
import requests
import nltk
from dotenv import load_dotenv
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
API_KEY = os.getenv("CURRENTS_API_KEY")
if not API_KEY:
    raise ValueError("Missing CURRENTS_API_KEY in .env")

# 1. Initialize VADER (Lexicon-based sentiment)
nltk.download("vader_lexicon", quiet=True)
vader = SentimentIntensityAnalyzer()

# 2. Initialize DistilBERT (Transformer-based fake/sensational style classifier)
print("Loading DistilBERT model (first run downloads ~260 MB)...")
bert_classifier = pipeline(
    "text-classification",
    model="dhruvpal/fake-news-bert",
    truncation=True,
    max_length=512
)

def deduplicate_articles(articles: list, threshold: float = 0.45) -> list:
    """Groups near-identical headlines using TF-IDF cosine similarity and counts multi-source coverage."""
    if not articles:
        return []
    titles = [a.get("title", "") for a in articles]
    tfidf_matrix = TfidfVectorizer(stop_words="english").fit_transform(titles)
    sim_matrix = cosine_similarity(tfidf_matrix)

    unique_articles = []
    visited = set()

    for i, article in enumerate(articles):
        if i in visited:
            continue
        cluster_count = 0
        for j in range(len(articles)):
            if sim_matrix[i][j] >= threshold:
                visited.add(j)
                cluster_count += 1
        article["coverage_count"] = cluster_count
        unique_articles.append(article)

    # Rank stories reported by multiple outlets higher
    unique_articles.sort(key=lambda x: x["coverage_count"], reverse=True)
    return unique_articles[:10]

def analyze_article(title: str, description: str) -> dict:
    text = f"{title}. {description or ''}".strip()

    # VADER score
    vader_scores = vader.polarity_scores(text)
    compound = round(vader_scores["compound"], 3)
    sentiment = "Positive" if compound >= 0.05 else ("Negative" if compound <= -0.05 else "Neutral")

    # BERT prediction
    bert_result = bert_classifier(text)[0]
    raw_label = bert_result["label"].upper()
    confidence = round(bert_result["score"] * 100, 1)

    is_flagged = ("FAKE" in raw_label or raw_label == "LABEL_0") and confidence >= 70.0
    if is_flagged and abs(compound) >= 0.6:
        warning = "High Risk: Sensational / Unverified Style"
    elif is_flagged:
        warning = "Caution: Low Style Credibility"
    else:
        warning = "Verified Style"

    return {
        "sentiment": sentiment,
        "vader_compound": compound,
        "bert_label": "Flagged" if is_flagged else "Real",
        "bert_confidence": confidence,
        "warning_level": warning
    }

def run_pipeline():
    url = "https://api.currentsapi.services/v1/latest-news"
    params = {"apiKey": API_KEY, "language": "en", "page_size": 20}
    res = requests.get(url, params=params, timeout=15).json()

    if res.get("status") != "ok":
        print("API Error:", res)
        return

    raw_news = res.get("news", [])
    top_articles = deduplicate_articles(raw_news)
    results = []

    print(f"\nTop {len(top_articles)} Deduplicated Global Stories:\n")
    for idx, item in enumerate(top_articles, start=1):
        scores = analyze_article(item["title"], item.get("description", ""))
        record = {
            "rank": idx,
            "id": item.get("id"),
            "title": item.get("title"),
            "url": item.get("url"),
            "source": item.get("author") or "Global Desk",
            "category": (item.get("category") or ["world"])[0],
            "published": item.get("published"),
            "coverage_count": item.get("coverage_count", 1),
            **scores
        }
        results.append(record)
        print(f"{idx}. [{record['sentiment']} {record['vader_compound']:+.2f} | BERT: {record['warning_level']} ({record['bert_confidence']}%)] {record['title']}")

    # Save output locally so we can inspect the JSON schema
    with open("sample_top_news.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved structured output to sample_top_news.json")

if __name__ == "__main__":
    run_pipeline()