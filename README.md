# Rsamachar AI News Chatbot

A multilingual (**Hindi, English, and Hinglish**) news chatbot built on top of the Rsamachar articles API (`https://test-admin.rsamachar.com/api/v1/py-articles-list`), featuring a **FastAPI** backend, a modern **Web Chat UI**, an **embeddable Shadow-DOM chat widget** (`widget.js`), and a hybrid search + optional LLM (Gemini / OpenAI) RAG engine.

## Features

- **Live Rsamachar Feed + Offline Fallback**: Fetches live articles via `httpx` with TTL caching (`ARTICLE_CACHE_TTL_SECONDS`) and falls back gracefully to `data/sample_articles.json` if the remote API is unreachable.
- **Clean HTML Extraction**: Strips raw HTML tags, `&nbsp;`, social embed URLs, and `"यह भी पढ़ें-"` promo links using BeautifulSoup.
- **Hindi, English & Hinglish Search Out-of-the-Box**: Combines Devanagari-to-Latin phonetic romanization, bilingual concept expansion, TF-IDF character n-grams, and RapidFuzz matching — works with **zero LLM API keys**.
- **Optional LLM RAG**: Add `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` to enable natural translated/summarized answers grounded strictly in Rsamachar articles.
- **Web UI + Embeddable Widget**: Full-page news assistant at `/` and a one-line `<script>` widget at `/static/widget.js`.

## Quick Start

1. Create a `.env` file from `.env.example` (optional — works without any API keys):
   ```powershell
   Copy-Item .env.example .env
   ```

2. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```

3. Run the FastAPI server:
   ```powershell
   uvicorn app.main:app --reload --port 8000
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
- `GET /api/articles` — List/filter articles (`?category=`, `?breaking=true`, `?live=true`, `?q=`)
- `GET /api/categories` — Category list with article counts
- `POST /api/refresh` — Force-refresh articles from the Rsamachar API
- `POST /api/chat` — Multilingual chat endpoint (`message`, `history`, `language`, `category`, `use_llm`)

## Run Tests

```powershell
pytest -v
```
