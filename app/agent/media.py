"""Extract normalized video metadata (YouTube & direct video URLs) from articles or web hits."""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import parse_qs, urlparse

_IFRAME_SRC_RE = re.compile(r'<iframe[^>]+src=["\']([^"\']+)["\']', re.IGNORECASE)
_VIDEO_SRC_RE = re.compile(r'<source[^>]+src=["\']([^"\']+)["\']', re.IGNORECASE)
_URL_RE = re.compile(r'https?://[^\s"\'<>)]+', re.IGNORECASE)
_VIDEO_EXT_RE = re.compile(r"\.(mp4|webm|m3u8)(\?|$)", re.IGNORECASE)


def format_relative_time(raw_value: Any) -> str | None:
    """Convert an ISO/RFC-2822/epoch timestamp into a concise label like '6 days ago'."""
    if raw_value is None or raw_value == "":
        return None

    dt: datetime | None = None
    if isinstance(raw_value, (int, float)):
        try:
            dt = datetime.fromtimestamp(float(raw_value), tz=timezone.utc)
        except (OSError, ValueError):
            return None
    else:
        text = str(raw_value).strip()
        if not text:
            return None
        try:
            dt = datetime.fromtimestamp(float(text), tz=timezone.utc)
        except ValueError:
            try:
                dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                try:
                    dt = parsedate_to_datetime(text)
                except (TypeError, ValueError):
                    return text

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    seconds = int((datetime.now(timezone.utc) - dt).total_seconds())
    if seconds < 0:
        return dt.strftime("%d %b %Y")
    if seconds < 60:
        return "Just now"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min ago" if minutes == 1 else f"{minutes} mins ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} hour ago" if hours == 1 else f"{hours} hours ago"
    days = hours // 24
    if days < 30:
        return f"{days} day ago" if days == 1 else f"{days} days ago"
    months = days // 30
    if months < 12:
        return f"{months} month ago" if months == 1 else f"{months} months ago"
    return dt.strftime("%d %b %Y")


def extract_youtube_id(url: str) -> str | None:
    """Parse a YouTube video ID from watch, youtu.be, embed, or shorts URLs."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return None

    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid if len(vid) >= 6 else None

    if host in {"youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v", [""])[0]
            return vid if len(vid) >= 6 else None
        for prefix in ("/embed/", "/shorts/", "/live/"):
            if parsed.path.startswith(prefix):
                vid = parsed.path[len(prefix) :].split("/")[0]
                return vid if len(vid) >= 6 else None

    return None


def normalize_video_entry(
    url: str,
    *,
    title: str = "",
    source: str = "RSamachar",
    thumbnail_url: str | None = None,
    published_at: str | None = None,
    duration: str | None = None,
) -> dict[str, Any] | None:
    """Convert a candidate video URL into a structured card payload."""
    clean_url = html.unescape((url or "").strip()).rstrip(".,;)")
    if not clean_url.startswith(("http://", "https://")):
        return None

    pub_str = str(published_at).strip() if published_at else None
    pub_label = format_relative_time(pub_str)
    yt_id = extract_youtube_id(clean_url)
    if yt_id:
        return {
            "title": title or "Related Video",
            "url": f"https://www.youtube.com/watch?v={yt_id}",
            "embed_url": f"https://www.youtube.com/embed/{yt_id}",
            "thumbnail_url": thumbnail_url or f"https://img.youtube.com/vi/{yt_id}/hqdefault.jpg",
            "source": source,
            "provider": "youtube",
            "video_id": yt_id,
            "published_at": pub_str,
            "published_label": pub_label,
            "duration": duration,
        }

    if _VIDEO_EXT_RE.search(clean_url):
        return {
            "title": title or "Related Video",
            "url": clean_url,
            "embed_url": clean_url,
            "thumbnail_url": thumbnail_url,
            "source": source,
            "provider": "direct",
            "video_id": None,
            "published_at": pub_str,
            "published_label": pub_label,
            "duration": duration,
        }

    return None


def extract_videos_from_article(
    raw_article: dict[str, Any],
    *,
    source: str = "RSamachar",
    published_at: str | None = None,
) -> list[dict[str, Any]]:
    """Find related videos from explicit API fields and embedded HTML in an article."""
    title = str(raw_article.get("title") or "Related Video").strip()
    fallback_thumb = raw_article.get("thumbnail_url") or raw_article.get("image_url")
    duration = str(raw_article.get("duration") or raw_article.get("video_duration") or "").strip() or None
    pub = published_at or next(
        (str(raw_article[k]).strip() for k in ("published_at", "publish_date", "created_at", "updated_at", "date", "pub_date", "publishedAt") if raw_article.get(k)),
        None,
    )
    candidates: list[str] = []

    for field in ("video_url", "youtube_url", "embed_url"):
        val = raw_article.get(field)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())

    raw_videos = raw_article.get("videos")
    if isinstance(raw_videos, list):
        for entry in raw_videos:
            if isinstance(entry, str):
                candidates.append(entry)
            elif isinstance(entry, dict) and isinstance(entry.get("url"), str):
                candidates.append(entry["url"])

    raw_html = str(raw_article.get("description") or "")
    if raw_html:
        candidates.extend(_IFRAME_SRC_RE.findall(raw_html))
        candidates.extend(_VIDEO_SRC_RE.findall(raw_html))
        candidates.extend(_URL_RE.findall(html.unescape(raw_html)))

    return deduplicate_videos(
        [
            v
            for url in candidates
            if (
                v := normalize_video_entry(
                    url,
                    title=title,
                    source=source,
                    thumbnail_url=fallback_thumb if not extract_youtube_id(url) else None,
                    published_at=pub,
                    duration=duration,
                )
            )
            is not None
        ]
    )


def extract_videos_from_web_results(web_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract YouTube/video cards from web search hits."""
    videos: list[dict[str, Any]] = []
    for hit in web_results or []:
        url = str(hit.get("url") or "")
        if not url:
            continue
        card = normalize_video_entry(
            url,
            title=str(hit.get("title") or "Related Video"),
            source=str(hit.get("source") or "Web Video"),
            published_at=hit.get("published_date") or hit.get("published_at"),
        )
        if card is not None:
            videos.append(card)
    return deduplicate_videos(videos)


def deduplicate_videos(videos: list[dict[str, Any]], max_items: int = 6) -> list[dict[str, Any]]:
    """Deduplicate videos by YouTube ID or URL while preserving order."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for video in videos:
        key = video.get("video_id") or video.get("url")
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(video)
        if len(unique) >= max_items:
            break
    return unique
