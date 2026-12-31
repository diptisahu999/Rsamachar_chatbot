"""Unit tests for dynamic RAG sync scheduler, admin routes, and hybrid card merging."""

import httpx
import pytest

from app.agent.nodes import _build_article_cards, _collect_videos
from app.core.config import Settings
from app.main import app
from app.rag.db_sync import SourceRecord
from app.rag.mysql_source import build_mysql_select_query
from app.rag.scheduler import RagSyncScheduler


def test_rag_scheduler_dynamic_interval_validation():
    settings = Settings(rag_enabled=False, rag_sync_enabled=False, rag_sync_interval_minutes=60)
    scheduler = RagSyncScheduler(settings)
    assert scheduler.interval_minutes == 60

    updated = scheduler.update_interval(15)
    assert updated["interval_minutes"] == 15

    with pytest.raises(ValueError):
        scheduler.update_interval(0)
    with pytest.raises(ValueError):
        scheduler.update_interval(2000)


@pytest.mark.asyncio
async def test_rag_scheduler_run_once_tracks_stats(monkeypatch):
    settings = Settings(rag_enabled=True, rag_sync_enabled=False, rag_sync_interval_minutes=30, rag_source_type="api")
    scheduler = RagSyncScheduler(settings)

    async def fake_fetch(**_kwargs):
        return [
            SourceRecord(
                source_table="rsamachar_articles",
                source_record_id="42",
                title="Sample Story",
                body="Sample body content",
                tenant_id="rsamachar-prod",
            )
        ]

    class DummySessionCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *args):
            return None

    async def fake_sync(*, session, records):
        assert len(records) == 1
        return {"inserted": 1, "updated": 0, "skipped": 0, "chunks_written": 1}

    monkeypatch.setattr("app.rag.scheduler.fetch_rsamachar_source_records", fake_fetch)
    monkeypatch.setattr("app.rag.scheduler.AsyncSessionLocal", lambda: DummySessionCtx())
    monkeypatch.setattr("app.rag.scheduler.sync_records_to_pgvector", fake_sync)

    result = await scheduler.run_once(trigger="manual")
    assert result["last_status"] == "ok"
    assert result["last_trigger"] == "manual"
    assert result["last_stats"]["inserted"] == 1
    assert result["last_error"] is None
    assert result["next_run_at"] is not None


@pytest.mark.asyncio
async def test_rag_admin_routes_mounted():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        st = await client.get("/api/v1/rag/status")
        upd = await client.put("/api/v1/rag/schedule", json={"interval_minutes": 45})
        bad = await client.put("/api/v1/rag/schedule", json={"interval_minutes": 0})

    assert st.status_code == 200
    assert "interval_minutes" in st.json()
    assert upd.status_code == 200
    assert upd.json()["interval_minutes"] == 45
    assert bad.status_code == 422


def test_build_article_cards_and_videos_merge_api_rag_and_web():
    source_results = {
        "api": {
            "items": [
                {
                    "articles": [
                        {
                            "id": 1,
                            "title": "API Article",
                            "summary": "From API",
                            "category_name": "Gujarat",
                            "full_url": "https://rsamachar.example/1",
                            "videos": [{"video_id": "v1", "url": "https://youtu.be/v1", "title": "V1"}],
                        }
                    ]
                }
            ]
        },
        "rag": {
            "chunks": [
                {
                    "document_id": 2,
                    "title": "Archived Story",
                    "content": "From pgvector archive",
                    "metadata": {
                        "full_url": "https://rsamachar.example/2",
                        "category_name": "Politics",
                        "videos": [{"video_id": "v2", "url": "https://youtu.be/v2", "title": "V2"}],
                    },
                },
                {
                    # Duplicate URL already present from API should be skipped
                    "document_id": 1,
                    "title": "API Article",
                    "content": "Duplicate",
                    "metadata": {"full_url": "https://rsamachar.example/1"},
                },
            ]
        },
        "web_search": {
            "results": [
                {
                    "title": "Web Hit",
                    "url": "https://example.com/news",
                    "content": "External report",
                    "published_date": None,
                }
            ]
        },
    }

    cards = _build_article_cards(source_results)
    assert [c["source_type"] for c in cards] == ["api", "rag", "web_search"]
    assert cards[2]["full_url"] == ""
    assert cards[2]["category_name"] == "समाचार"
    videos = _collect_videos(source_results)
    assert [v["video_id"] for v in videos] == ["v1", "v2"]

    from app.agent.nodes import _format_evidence_block

    evidence = _format_evidence_block(source_results)
    assert "https://example.com/news" not in evidence
    assert "Web Hit" in evidence


def test_mysql_select_query_builder_and_identifier_validation():
    from datetime import datetime, timezone

    cfg = Settings(
        source_mysql_table="articles",
        source_mysql_id_col="id",
        source_mysql_title_col="title",
        source_mysql_body_col="description",
    )
    sql, params = build_mysql_select_query(cfg, limit=25, offset=50)
    assert "FROM `articles` a" in sql
    assert "LEFT JOIN `categories` c ON c.id = a.category_id" in sql
    assert "LEFT JOIN `states` s ON s.id = a.state" in sql
    assert "LEFT JOIN `cities` ct ON ct.id = a.city" in sql
    assert "WHERE a.status = 'publish'" in sql
    assert "OFFSET %s" in sql
    assert params == (25, 50)

    since = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    inc_sql, inc_params = build_mysql_select_query(cfg, limit=25, updated_since=since)
    assert "AND a.updated_at > %s ORDER BY a.updated_at ASC LIMIT %s" in inc_sql
    assert inc_params == (since, 25)

    custom_cfg = Settings(
        source_mysql_table="custom_news",
        source_mysql_id_col="id",
        source_mysql_title_col="title",
        source_mysql_body_col="body",
        source_mysql_url_col="url",
        source_mysql_updated_col="updated_at",
    )
    csql, cparams = build_mysql_select_query(custom_cfg, limit=10)
    assert "FROM `custom_news`" in csql
    assert "`url` AS _url" in csql
    assert cparams == (10,)

    bad_cfg = Settings(source_mysql_table="articles; DROP TABLE users;--")
    with pytest.raises(ValueError):
        build_mysql_select_query(bad_cfg, limit=10)


@pytest.mark.asyncio
async def test_huggingface_api_embeddings_normalizes_and_pools(monkeypatch):
    from app.rag.embeddings import HuggingFaceAPIEmbeddings

    captured = {}

    class DummyAsyncClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["auth"] = headers["Authorization"]
            captured["inputs"] = json["inputs"]
            req = httpx.Request("POST", url)
            # Simulate batch of 1 token-level matrix (2 tokens x 3 dims)
            return httpx.Response(200, json=[[[3.0, 0.0, 0.0], [3.0, 8.0, 0.0]]], request=req)

    monkeypatch.setattr("app.rag.embeddings.httpx.AsyncClient", DummyAsyncClient)
    emb = HuggingFaceAPIEmbeddings(
        model="intfloat/multilingual-e5-base",
        api_key="hf_dummy_token",
    )
    vec = await emb.aembed_query("गुजरात समाचार")
    assert captured["url"] == "https://router.huggingface.co/hf-inference/models/intfloat/multilingual-e5-base/pipeline/feature-extraction"
    assert captured["auth"] == "Bearer hf_dummy_token"
    assert len(vec) == 3
    # Mean pooled [3, 4, 0] normalized -> [0.6, 0.8, 0.0]
    assert round(vec[0], 4) == 0.6
    assert round(vec[1], 4) == 0.8


def test_extract_date_and_location_filters():
    from datetime import datetime, timedelta, timezone

    from app.agent.filters import extract_date_and_location

    ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime(2026, 12, 28, 16, 0, tzinfo=ist)

    f1 = extract_date_and_location("muje kal ki new chahiye delhi ki", now_ist=now_ist)
    assert f1.date_from == "2026-12-27"
    assert f1.date_to == "2026-12-27"
    assert f1.location == "delhi"
    assert "दिल्ली" in f1.location_terms

    f2 = extract_date_and_location("Gujarat news", now_ist=now_ist)
    assert f2.date_from is None
    assert f2.date_to is None
    assert f2.location == "gujarat"

    f3 = extract_date_and_location("aaj ki UP khabar", now_ist=now_ist)
    assert f3.date_from == "2026-12-28"
    assert f3.date_to == "2026-12-28"
    assert f3.location == "uttar-pradesh"

    f4 = extract_date_and_location("breaking news", now_ist=now_ist)
    assert f4.date_from is None
    assert f4.location is None

    f5 = extract_date_and_location("bihar ka 20 tarikh ka accident ka new kya hai", now_ist=now_ist)
    assert f5.date_from == "2026-12-20"
    assert f5.date_to == "2026-12-20"
    assert f5.location == "bihar"

    f6 = extract_date_and_location("20 december delhi news", now_ist=now_ist)
    assert f6.date_from == "2026-12-20"
    assert f6.location == "delhi"

    f7 = extract_date_and_location("parso ke news chahiye", now_ist=now_ist)
    assert f7.date_from == "2026-12-26"
    assert f7.date_to == "2026-12-26"
    assert f7.location is None


def test_date_filter_drops_today_api_cards_when_parso_requested():
    from datetime import datetime, timedelta, timezone
    from app.agent.nodes import _build_article_cards, _format_evidence_block

    ist = timezone(timedelta(hours=5, minutes=30))
    dec29 = datetime(2026, 12, 29, 10, 0, tzinfo=ist).isoformat()
    dec31 = datetime(2026, 12, 31, 16, 0, tzinfo=ist).isoformat()

    source_results = {
        "api": {
            "items": [
                {
                    "articles": [
                        {"id": 1, "title": "Today News", "published_at": dec31},
                        {"id": 2, "title": "Parso News", "published_at": dec29},
                    ]
                }
            ]
        }
    }
    cards = _build_article_cards(source_results, date_from="2026-12-29", date_to="2026-12-29")
    assert [c["title"] for c in cards] == ["Parso News"]
    evidence = _format_evidence_block(source_results, date_from="2026-12-29", date_to="2026-12-29")
    assert "Parso News" in evidence
    assert "Today News" not in evidence


def test_sanitizer_strips_cite_tags_bold_followups_and_duplicates():
    from app.agent.nodes import _split_answer_and_followups

    raw = (
        "India won the T20 match by 17 runs. "
        '<Cite refs={["turn1search1","turn1search2"]}/>\n\n'
        "India won the T20 match by 17 runs.\n\n"
        "**FOLLOWUPS:** Q1? India's next match? | Q2? Who scored most runs? | "
        "Who took most wickets?I don't have a confirmed report in RSamachar."
    )
    ans, followups = _split_answer_and_followups(raw)
    assert "<Cite" not in ans
    assert "FOLLOWUPS" not in ans
    assert ans.count("India won the T20 match by 17 runs.") == 1
    assert followups == [
        "India's next match?",
        "Who scored most runs?",
        "Who took most wickets?",
    ]


@pytest.mark.asyncio
async def test_t20_typo_routes_to_web_search():
    from app.agent.nodes import query_analyzer_node

    out = await query_analyzer_node({"query": "who win the last t20 mtch", "messages": []})
    assert out["category"] == "EXTERNAL_KNOWLEDGE"
    assert out["selected_sources"] == ["web_search"]
    assert out["rewritten_query"] == "who win the last t20 match"

    tech_out = await query_analyzer_node({"query": "what is the latest google gemini news", "messages": []})
    assert tech_out["category"] == "EXTERNAL_KNOWLEDGE"
    assert tech_out["selected_sources"] == ["web_search"]


def test_spellfix_handles_news_and_hinglish_typos_without_mangling_brands():
    from app.agent.spellfix import normalize_query_typos

    assert normalize_query_typos("today brenking news") == "today breaking news"
    assert normalize_query_typos("gujrat ki taza khabr") == "gujarat ki taza khabar"
    assert normalize_query_typos("bihar ka 20 tarik ka acident new") == "bihar ka 20 tarikh ka accident news"
    assert normalize_query_typos("new delhi wether") == "new delhi weather"
    assert normalize_query_typos("Zomato Swiggy fees in parliament") == "Zomato Swiggy fees in parliament"
    assert normalize_query_typos("who win the last t20 mtch") == "who win the last t20 match"


@pytest.mark.asyncio
async def test_response_generator_reports_only_contributing_sources():
    from app.agent.nodes import _contributing_sources, response_generator_node

    results = {
        "api": {"status": "error", "items": [{"articles": []}]},
        "rag": {
            "status": "ok",
            "chunks": [{"document_id": 1, "title": "Archive Story", "content": "Grounded detail", "metadata": {}}],
        },
        "web_search": {"status": "empty", "results": []},
    }
    assert _contributing_sources(results) == ["rag"]

    out = await response_generator_node(
        {
            "query": "breaking news",
            "category": "APPLICATION_DATA",
            "executed_sources": ["api", "rag"],
            "source_results": results,
            "tool_errors": [{"source": "api", "code": "BAD_GATEWAY", "message": "failed"}],
        }
    )
    assert out["sources_used"] == ["rag"]
    assert out["mode"] == "rag"


def test_mysql_watermark_parsing():
    from app.rag.scheduler import _parse_watermark

    dt_naive = _parse_watermark("2026-12-28T10:15:30")
    assert dt_naive is not None and dt_naive.year == 2026 and dt_naive.tzinfo is None

    dt_utc = _parse_watermark("2026-12-28T10:15:30Z")
    assert dt_utc is not None and dt_utc.tzinfo is not None

    assert _parse_watermark(None) is None
    assert _parse_watermark("") is None
    assert _parse_watermark("not-a-date") is None


@pytest.mark.asyncio
async def test_rag_scheduler_mysql_uses_updated_since_watermark_and_catches_up(monkeypatch):
    from datetime import datetime, timedelta

    settings = Settings(
        rag_enabled=True,
        rag_sync_enabled=False,
        rag_sync_interval_minutes=60,
        rag_source_type="mysql",
        rag_sync_batch_size=2,
    )
    scheduler = RagSyncScheduler(settings)
    base_wm = datetime(2026, 12, 28, 10, 0, 0)
    seen_since = []

    class DummySessionCtx:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *args):
            return None

    async def fake_get_wm(*, session, tenant_id, source_table):
        return base_wm

    async def fake_fetch(*, settings, limit, updated_since):
        seen_since.append(updated_since)
        if len(seen_since) == 1:
            return [
                SourceRecord(
                    source_table="articles",
                    source_record_id="101",
                    title="A1",
                    body="B1",
                    tenant_id="rsamachar-prod",
                    metadata={"source_updated_at": "2026-12-28T10:05:00"},
                ),
                SourceRecord(
                    source_table="articles",
                    source_record_id="102",
                    title="A2",
                    body="B2",
                    tenant_id="rsamachar-prod",
                    metadata={"source_updated_at": "2026-12-28T10:10:00"},
                ),
            ]
        return [
            SourceRecord(
                source_table="articles",
                source_record_id="103",
                title="A3",
                body="B3",
                tenant_id="rsamachar-prod",
                metadata={"source_updated_at": "2026-12-28T10:15:00"},
            )
        ]

    async def fake_sync(*, session, records):
        return {"inserted": len(records), "updated": 0, "skipped": 0, "chunks_written": len(records)}

    monkeypatch.setattr("app.rag.scheduler.AsyncSessionLocal", lambda: DummySessionCtx())
    monkeypatch.setattr("app.rag.scheduler.get_mysql_sync_watermark", fake_get_wm)
    monkeypatch.setattr("app.rag.scheduler.fetch_mysql_source_records", fake_fetch)
    monkeypatch.setattr("app.rag.scheduler.sync_records_to_pgvector", fake_sync)

    result = await scheduler.run_once(trigger="cron")
    assert result["last_status"] == "ok"
    assert seen_since == [
        base_wm - timedelta(seconds=1),
        datetime(2026, 12, 28, 10, 10, 0) - timedelta(seconds=1),
    ]
    assert result["last_stats"] == {"inserted": 3, "updated": 0, "skipped": 0, "chunks_written": 3}
    assert result["last_watermark"] == "2026-12-28T10:15:00"
