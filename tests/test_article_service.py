"""Tests for Rsamachar article normalization and HTML cleaning."""

from pathlib import Path

from app.article_service import ArticleService, clean_html_description, normalize_article


def test_clean_html_description_strips_urls_and_promos():
    raw_html = """
    <p style="margin-left:48px">&nbsp;</p>
    <p><span><strong>भारतीय रेलवे</strong> ने बिहार के लिए दो नई ट्रेनें मंजूर की हैं।</span></p>
    <p>https://x.com/iChiragPaswan/status/123456</p>
    <p><strong>यह भी पढ़ें-<a href="https://rsamachar.com/other">अन्य खबर</a></strong></p>
    """
    paragraphs, clean_text = clean_html_description(raw_html)
    assert len(paragraphs) == 1
    assert "भारतीय रेलवे" in paragraphs[0]
    assert "https://x.com" not in clean_text
    assert "यह भी पढ़ें" not in clean_text


def test_normalize_sample_articles():
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_articles.json"
    articles = ArticleService._load_sample_articles(sample_path)
    assert len(articles) == 10

    by_id = {a.id: a for a in articles}
    assert by_id[6057].is_breaking is False
    assert by_id[6054].is_breaking is True
    assert by_id[6054].is_live_blog is True
    assert by_id[6054].live_status == "live"
    assert by_id[6054].category.slug == "politics"


def test_normalize_article_handles_minimal_payload():
    art = normalize_article(
        {
            "id": 999,
            "title": "Test Headline",
            "is_breaking": "1",
            "description": "<p>First paragraph here.</p>",
            "full_url": "https://rsamachar.com/test",
            "category": {"name": "राष्ट्रीय", "slug": "national"},
        }
    )
    assert art.id == 999
    assert art.is_breaking is True
    assert art.summary == "First paragraph here."


def test_build_request_headers_and_query_params():
    from app.config import Settings

    svc = ArticleService(
        Settings(
            rsamachar_api_token="secret-token-123",
            rsamachar_api_header_name="X-Api-Key",
            rsamachar_api_header_value="my-key",
            rsamachar_api_limit=25,
            rsamachar_api_offset=5,
        )
    )
    headers = svc._build_request_headers()
    assert headers["Authorization"] == "Bearer secret-token-123"
    assert headers["X-Api-Key"] == "my-key"

    assert svc._build_query_params() == {"limit": 25, "offset": 5}
    assert svc._build_query_params(limit=10, offset=0, search="बिहार") == {
        "limit": 10,
        "offset": 0,
        "search": "बिहार",
    }

    svc_prefixed = ArticleService(Settings(rsamachar_api_token="Bearer already-prefixed"))
    assert svc_prefixed._build_request_headers()["Authorization"] == "Bearer already-prefixed"
