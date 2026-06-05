"""News fetching module for the News Agent's 3-phase reading approach."""

import os
import requests
from bs4 import BeautifulSoup
from dataclasses import dataclass


@dataclass
class NewsArticle:
    title: str
    description: str  # first paragraph / summary
    full_text: str
    source: str
    url: str
    published_at: str


def fetch_news(ticker: str, company_name: str, num_articles: int = 10) -> list[NewsArticle]:
    """Fetch news articles for a company from multiple sources."""
    articles = []

    # Try NewsAPI first
    newsapi_key = os.getenv("NEWS_API_KEY")
    if newsapi_key:
        articles.extend(_fetch_from_newsapi(company_name, newsapi_key, num_articles))

    # Fallback: use yfinance news
    if len(articles) < num_articles:
        articles.extend(_fetch_from_yfinance(ticker, num_articles - len(articles)))

    return articles[:num_articles]


def _fetch_from_newsapi(query: str, api_key: str, limit: int) -> list[NewsArticle]:
    """Fetch from NewsAPI.org."""
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "sortBy": "relevancy",
        "pageSize": limit,
        "language": "en",
        "apiKey": api_key,
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        articles = []
        for item in data.get("articles", []):
            full_text = item.get("content", "") or ""
            # NewsAPI truncates content; try to fetch full article
            if item.get("url"):
                fetched = _scrape_article_text(item["url"])
                if fetched:
                    full_text = fetched

            articles.append(NewsArticle(
                title=item.get("title", ""),
                description=item.get("description", ""),
                full_text=full_text,
                source=item.get("source", {}).get("name", "Unknown"),
                url=item.get("url", ""),
                published_at=item.get("publishedAt", ""),
            ))
        return articles
    except Exception:
        return []


def _fetch_from_yfinance(ticker: str, limit: int) -> list[NewsArticle]:
    """Fetch news from yfinance as a fallback."""
    import yfinance as yf
    try:
        stock = yf.Ticker(ticker)
        news_items = stock.news or []

        articles = []
        for item in news_items[:limit]:
            content = item.get("content", {})
            title = content.get("title", "") if isinstance(content, dict) else item.get("title", "")
            summary = content.get("summary", "") if isinstance(content, dict) else ""
            link = content.get("canonicalUrl", {}).get("url", "") if isinstance(content, dict) else item.get("link", "")
            source = content.get("provider", {}).get("displayName", "Yahoo Finance") if isinstance(content, dict) else "Yahoo Finance"
            pub_date = content.get("pubDate", "") if isinstance(content, dict) else item.get("providerPublishTime", "")

            full_text = summary
            if link:
                fetched = _scrape_article_text(link)
                if fetched:
                    full_text = fetched

            articles.append(NewsArticle(
                title=title,
                description=summary,
                full_text=full_text or summary,
                source=source,
                url=link,
                published_at=str(pub_date),
            ))
        return articles
    except Exception:
        return []


def _scrape_article_text(url: str) -> str:
    """Attempt to scrape the full text of an article from its URL."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove script/style
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        # Try common article containers
        article = soup.find("article")
        if article:
            paragraphs = article.find_all("p")
        else:
            paragraphs = soup.find_all("p")

        text = "\n".join(p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 30)
        return text[:5000]  # cap to avoid token overload
    except Exception:
        return ""
