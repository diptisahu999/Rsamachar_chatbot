# Rsamachar AI News Chatbot

A multilingual (**Hindi, English, and Hinglish**) news chatbot built on top of the Rsamachar articles API (`https://test-admin.rsamachar.com/api/v1/py-articles-list`), featuring a **FastAPI** backend, a modern **Web Chat UI**, an **embeddable Shadow-DOM chat widget** (`widget.js`), and a hybrid search + optional LLM (Gemini / OpenAI) RAG engine.

## Features

- **Live Rsamachar Feed + Offline Fallback**: Fetches live articles via `httpx` (with optional `RSAMACHAR_API_TOKEN` Bearer auth) with TTL caching (`ARTICLE_CACHE_TTL_SECONDS`) and falls back gracefully to `data/sample_articles.json` if the remote API is unreachable or unauthorized.
- **Clean HTML Extraction**: Strips raw HTML tags, `&nbsp;`, social embed URLs, and `"यह भी पढ़ें-"` promo links using BeautifulSoup.
- **Hindi, English & Hinglish Search Out-of-the-Box**: Pure-Python Devanagari-to-Latin phonetic romanization, bilingual concept expansion, char n-gram TF-IDF, and fuzzy matching — works with **zero LLM API keys** and no compiled ML DLLs.
- **Live Google News / Web Search Fallback**: When no matching Rsamachar article is found (e.g. `"today gold price"`), fetches live Google News RSS (or Bing News RSS / optional Serper Google API via `SERPER_API_KEY`) and passes those live results to the LLM (or formats them directly) with source cards.
- **Optional LLM RAG**: Supports **Anthropic Claude** (including custom `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN` routers), **Google Gemini** (`GEMINI_API_KEY`), or **OpenAI** (`OPENAI_API_KEY`) via `.env` for natural translated/summarized answers grounded strictly in Rsamachar articles or live web results.
- **Web UI + Embeddable Widget**: Full-page news assistant at `/` and a one-line `<script>` widget at `/static/widget.js`.

## Quick Start

1. Create a `.env` file from `.env.example` (optional — works without any API keys):
   ```powershell
   Copy-Item .env.example .env
   ```

2. Install dependencies (if not already installed):
   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Run the FastAPI server:
   ```powershell
   python -m uvicorn app.main:app --reload --port 8000
   ```

4. Open in browser:
   - **Web Chat UI**: `http://localhost:8000/`
   - **API Docs (Swagger)**: `http://localhost:8000/docs`

## Embed Widget on `rsamachar.com`

Paste before `</body>` on your site:

```html
<script
  src="http://localhost:8000/static/widget.js"
  data-api="http://localhost:8000"
  data-title="Rsamachar AI"
  defer
></script>
```

## API Endpoints

- `GET /health` — Service status, article count, feed source (`live_api` / `sample_fallback`), active LLM provider
- `GET /api/articles` — List/filter articles (`?category=`, `?breaking=true`, `?live=true`, `?search=` / `?q=`, `?limit=`, `?offset=`)
- `GET /api/categories` — Category list with article counts
- `POST /api/refresh` — Force-refresh articles from the Rsamachar API
- `POST /api/chat` — Multilingual chat endpoint (`message`, `history`, `language`, `category`, `use_llm`)
- `POST /api/chat/stream` — Server-Sent Events (`text/event-stream`) streaming chat endpoint (`start`, `delta`, `done`)

## Run Tests

```powershell
python -m pytest -v
```
