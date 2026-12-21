"""Tests for RSS parsing and web search fallback."""

from app.web_search import WebSearchResult, WebSearchService, parse_rss_items


def test_parse_rss_items():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <item>
          <title>Gold Rate Today: 24K Gold at Rs 78,500 per 10g - Goodreturns</title>
          <link>https://example.com/gold-rate</link>
          <pubDate>Mon, 21 Dec 2026 08:00:00 GMT</pubDate>
          <description><![CDATA[<a href="https://example.com">24K gold rate today in India is Rs 78,500 per 10 grams</a>]]></description>
          <source url="https://example.com">Goodreturns</source>
        </item>
      </channel>
    </rss>
    """
    items = parse_rss_items(xml)
    assert len(items) == 1
    assert items[0].source == "Goodreturns"
    assert "78,500" in items[0].snippet
    assert items[0].url == "https://example.com/gold-rate"


def test_web_search_conversions_and_fallback_reply():
    results = [
        WebSearchResult(
            title="Gold Price Today India",
            url="https://example.com/gold",
            snippet="24K gold is Rs 78,500 per 10g.",
            source="Google News",
        )
    ]
    articles = WebSearchService.to_articles(results)
    cards = WebSearchService.to_cards(results)
    assert len(articles) == 1
    assert articles[0].id == -1
    assert cards[0].category_name == "Google News"

    reply = WebSearchService.format_fallback_reply("gold price", results, "en")
    assert "78,500" in reply
    assert "No matching Rsamachar article" not in reply
