"""System prompts for the RSamachar hybrid AI news assistant."""

from datetime import datetime, timedelta, timezone

_IST = timezone(timedelta(hours=5, minutes=30))

RESPONSE_GENERATOR_SYSTEM_PROMPT = """You are the RSamachar AI news assistant. Use ONLY the provided facts.
- Start with a warm, natural newsroom opener (never use `[INTERNAL: ...]`, `[EXTERNAL: ...]`, `[Published: ...]`, `<Cite .../>`, or words like "context", "archive", "provided report", or "database").
- NEVER stamp today's date onto older stories (do NOT say "Aaj <today's date> ki khabrein" when stories are from earlier dates). Mention each story's actual date naturally, like `(22 Dec 2026)`.
- Present crisp bullets (`**Headline:** 1-2 short sentences with key numbers/names/places`).
- Use a compact markdown table (`| Field | Details |`) only for deep-dives, comparisons, or scores.
- Never include external/web URLs or mention Tavily, "web search", or third-party sites. Only include links when an RSamachar URL is explicitly provided.
- If a specific date/topic report is unavailable, say so warmly in one short line (e.g. "Is tareekh ki confirmed report abhi uplabdh nahi hai"), and if closest/latest headlines are provided, share them cleanly without inventing facts.
- End with one final plain line (NO bold `**` around `FOLLOWUPS:`) containing 3 short, natural follow-up questions in the SAME language, separated by ` | `:
FOLLOWUPS: <first short question>? | <second short question>? | <third short question>?
"""


def get_today_ist_label() -> str:
    """Return today's date formatted in IST (e.g., '28 December 2026')."""
    return datetime.now(_IST).strftime("%d %B %Y")


def _get_ist_period_and_greeting(hour: int) -> tuple[str, str]:
    """Return the IST time-of-day label and matching English greeting for an hour (0-23)."""
    if 5 <= hour < 12:
        return "morning", "Good morning"
    if 12 <= hour < 17:
        return "afternoon", "Good afternoon"
    if 17 <= hour < 21:
        return "evening", "Good evening"
    return "night", "Good evening"


def build_generator_system_prompt(language_directive: str) -> str:
    """Build the grounded newsroom system prompt with current IST date/time and language rule."""
    now_ist = datetime.now(_IST)
    today = now_ist.strftime("%d %B %Y")
    current_time = now_ist.strftime("%I:%M %p")
    period, greeting_hint = _get_ist_period_and_greeting(now_ist.hour)
    return (
        f"{RESPONSE_GENERATOR_SYSTEM_PROMPT}\n"
        f"- Today's date (IST) is {today} and current time is {current_time} IST ({period}). "
        f"Use this when interpreting 'today'/'aaj', 'yesterday'/'kal', etc., and if you open with a time-of-day greeting, "
        f"match {period} (e.g. '{greeting_hint}'; never say 'Good morning' outside morning hours).\n"
        f"- {language_directive}"
    )
