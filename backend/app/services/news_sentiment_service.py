"""News retrieval and VADER sentiment analysis.

Only articles returned by the configured Yahoo Finance feed are reported.
The service never fabricates articles or publication dates.
"""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

def analyze_news_sentiment(symbol: str, limit: int = 10) -> dict[str, Any]:
    ticker = symbol.strip().upper()
    if not ticker:
        raise ValueError("A ticker symbol is required.")
    raw = yf.Ticker(ticker).news or []
    articles = []
    for item in raw[:max(1, min(int(limit), 50))]:
        content = item.get("content") if isinstance(item, dict) else None
        content = content if isinstance(content, dict) else item
        title = content.get("title") or item.get("title")
        if not title:
            continue
        summary = content.get("summary") or item.get("summary") or ""
        provider = content.get("provider") or item.get("publisher") or {}
        publisher = provider.get("displayName") if isinstance(provider, dict) else provider
        canonical = content.get("canonicalUrl") or item.get("link") or {}
        url = canonical.get("url") if isinstance(canonical, dict) else canonical
        pub = content.get("pubDate") or item.get("providerPublishTime")
        published_at = None
        if isinstance(pub, (int, float)):
            published_at = datetime.fromtimestamp(pub, timezone.utc).isoformat()
        elif isinstance(pub, str):
            published_at = pub
        scores = _analyzer.polarity_scores(f"{title}. {summary}")
        compound = scores["compound"]
        sentiment = "positive" if compound >= .05 else "negative" if compound <= -.05 else "neutral"
        articles.append({
            "title": title, "summary": summary, "publisher": publisher,
            "url": url, "published_at": published_at,
            "sentiment": sentiment, "sentiment_score": round(compound, 4),
            "source": "Yahoo Finance",
        })
    if not articles:
        return {
            "status": "unavailable", "symbol": ticker, "news": [],
            "news_count": 0, "reason": "The provider returned no usable articles.",
            "source": "Yahoo Finance", "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }
    counts = {s: sum(a["sentiment"] == s for a in articles) for s in ("positive","neutral","negative")}
    avg = sum(a["sentiment_score"] for a in articles) / len(articles)
    return {
        "status": "available", "symbol": ticker, "news": articles,
        "news_count": len(articles), "sentiment_counts": counts,
        "overall_sentiment_score": round(avg, 4),
        "overall_sentiment": "positive" if avg >= .05 else "negative" if avg <= -.05 else "neutral",
        "method": "VADER", "source": "Yahoo Finance",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "note": "Ticker-feed articles are not guaranteed to be company-specific. Verify each source.",
    }
