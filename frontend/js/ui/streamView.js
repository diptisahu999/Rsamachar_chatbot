/**
 * Renders live SSE status pills, safe formatted LLM answer text, structured article cards,
 * click-to-play related video cards, follow-up suggestion chips, citations, and TTS playback.
 */

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function safeUrl(url) {
  const s = String(url ?? "").trim();
  return s.startsWith("https://") || s.startsWith("http://") ? s : "";
}

function formatAnswerHtml(rawText) {
  let html = escapeHtml(rawText);
  // Markdown links: [label](https://...)
  html = html.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_, label, href) =>
      `<a class="answer-link" href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`
  );
  // Bold text: **bold**
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  return html;
}

function createArticleCard(article) {
  const card = document.createElement("article");
  card.className = "article-card";
  const thumb = safeUrl(article.thumbnail_url || article.image_url);
  const fullUrl = safeUrl(article.full_url);
  const breakingBadge = article.is_breaking
    ? `<span class="badge badge-breaking">BREAKING</span>`
    : "";
  const liveBadge = article.is_live_blog
    ? `<span class="badge badge-live">${escapeHtml(article.live_status || "LIVE")}</span>`
    : "";
  const sourceBadge =
    article.source_type === "web_search"
      ? `<span class="badge badge-web">WEB</span>`
      : "";

  card.innerHTML = `
    ${
      thumb
        ? `<img class="article-thumb" src="${escapeHtml(thumb)}" alt="${escapeHtml(article.title)}" loading="lazy" onerror="this.style.display='none'" />`
        : ""
    }
    <div class="article-body">
      <div class="article-badges">
        <span class="badge badge-cat">${escapeHtml(article.category_name || "News")}</span>
        ${breakingBadge}
        ${liveBadge}
        ${sourceBadge}
      </div>
      <h4 class="article-title">${escapeHtml(article.title)}</h4>
      ${article.summary ? `<p class="article-summary">${escapeHtml(article.summary)}</p>` : ""}
      ${
        fullUrl
          ? `<a class="article-link" href="${escapeHtml(fullUrl)}" target="_blank" rel="noopener noreferrer">Read full story ↗</a>`
          : ""
      }
    </div>
  `;
  return card;
}

function createVideoCard(video) {
  const card = document.createElement("article");
  card.className = "video-card";
  const thumb = safeUrl(video.thumbnail_url);
  const embedUrl = safeUrl(video.embed_url);
  const pageUrl = safeUrl(video.url);

  const preview = document.createElement("div");
  preview.className = "video-preview";
  if (thumb) {
    preview.innerHTML = `
      <img class="video-thumb" src="${escapeHtml(thumb)}" alt="${escapeHtml(video.title)}" loading="lazy" />
      <button type="button" class="video-play-btn" aria-label="Play video">▶</button>
    `;
  } else {
    preview.innerHTML = `<button type="button" class="video-play-btn video-play-inline">▶ Play Video</button>`;
  }

  if (embedUrl) {
    preview.querySelector(".video-play-btn")?.addEventListener("click", () => {
      if (video.provider === "youtube") {
        const sep = embedUrl.includes("?") ? "&" : "?";
        preview.innerHTML = `<iframe class="video-iframe" src="${escapeHtml(embedUrl)}${sep}autoplay=1" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen loading="lazy"></iframe>`;
      } else {
        preview.innerHTML = `<video class="video-iframe" src="${escapeHtml(embedUrl)}" controls autoplay></video>`;
      }
    });
  }

  const info = document.createElement("div");
  info.className = "video-info";
  info.innerHTML = `
    <span class="badge badge-video">${escapeHtml(video.provider === "youtube" ? "YouTube" : "Video")}</span>
    <div class="video-title">${escapeHtml(video.title || "Related Video")}</div>
    ${
      pageUrl
        ? `<a class="article-link" href="${escapeHtml(pageUrl)}" target="_blank" rel="noopener noreferrer">Open video ↗</a>`
        : ""
    }
  `;

  card.appendChild(preview);
  card.appendChild(info);
  return card;
}

export function renderStreamView(container, query, { onSuggestionClick } = {}) {
  const noop = {
    pushStatus() {},
    appendToken() {},
    setCitations() {},
    setMeta() {},
    finish() {},
    setError() {},
  };
  if (!container) return noop;

  container.innerHTML = `
    <section class="stream-card" aria-label="Agent response">
      <div class="stream-query">${escapeHtml(query)}</div>
      <div class="stream-statuses" id="stream-statuses"></div>
      <div class="stream-answer" id="stream-answer"></div>
      <div class="stream-section" id="stream-videos-section" hidden>
        <h4 class="stream-section-title">Related Videos</h4>
        <div class="video-cards-grid" id="stream-videos"></div>
      </div>
      <div class="stream-section" id="stream-articles-section" hidden>
        <h4 class="stream-section-title">Related Stories</h4>
        <div class="article-cards-grid" id="stream-articles"></div>
      </div>
      <div class="stream-citations" id="stream-citations" hidden></div>
      <div class="suggestion-chips" id="stream-suggestions" hidden></div>
      <div class="stream-footer" id="stream-footer" hidden>
        <span class="stream-meta" id="stream-meta"></span>
        ${
          "speechSynthesis" in window
            ? `<button type="button" class="speak-btn" id="speak-btn">🔊 Listen</button>`
            : ""
        }
      </div>
    </section>
  `;

  const statusesEl = container.querySelector("#stream-statuses");
  const answerEl = container.querySelector("#stream-answer");
  const videosSection = container.querySelector("#stream-videos-section");
  const videosEl = container.querySelector("#stream-videos");
  const articlesSection = container.querySelector("#stream-articles-section");
  const articlesEl = container.querySelector("#stream-articles");
  const citationsEl = container.querySelector("#stream-citations");
  const suggestionsEl = container.querySelector("#stream-suggestions");
  const footerEl = container.querySelector("#stream-footer");
  const metaEl = container.querySelector("#stream-meta");
  const speakBtn = container.querySelector("#speak-btn");

  let fullAnswer = "";
  let speaking = false;

  if (speakBtn && "speechSynthesis" in window) {
    speakBtn.addEventListener("click", () => {
      window.speechSynthesis.cancel();
      if (speaking) {
        speaking = false;
        speakBtn.textContent = "🔊 Listen";
        speakBtn.classList.remove("is-speaking");
        return;
      }
      const cleaned = fullAnswer
        .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
        .replace(/\*\*([^*]+)\*\*/g, "$1")
        .replace(/https?:\/\/\S+/g, "")
        .trim();
      if (!cleaned) return;
      const utter = new SpeechSynthesisUtterance(cleaned);
      const hasHindi = /[\u0900-\u097F]/.test(cleaned);
      utter.lang = hasHindi ? "hi-IN" : "en-IN";
      speaking = true;
      speakBtn.textContent = "⏹ Stop";
      speakBtn.classList.add("is-speaking");
      utter.onend = () => {
        speaking = false;
        speakBtn.textContent = "🔊 Listen";
        speakBtn.classList.remove("is-speaking");
      };
      utter.onerror = utter.onend;
      window.speechSynthesis.speak(utter);
    });
  }

  return {
    pushStatus(message) {
      const pill = document.createElement("span");
      pill.className = "status-pill";
      pill.textContent = message;
      statusesEl.appendChild(pill);
    },

    appendToken(token) {
      fullAnswer += token;
      answerEl.innerHTML = formatAnswerHtml(fullAnswer);
    },

    setCitations(citations = []) {
      if (!Array.isArray(citations) || !citations.length) return;
      citationsEl.hidden = false;
      citationsEl.innerHTML = `
        <strong>Sources:</strong>
        ${citations
          .slice(0, 8)
          .map((c) => {
            const label = escapeHtml(c.title || c.source || "source");
            const href = safeUrl(c.locator);
            return href
              ? `<a class="citation-chip" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${label} ↗</a>`
              : `<span class="citation-chip">${label}</span>`;
          })
          .join(" ")}
      `;
    },

    setMeta(meta = {}) {
      if (Array.isArray(meta.videos) && meta.videos.length) {
        videosSection.hidden = false;
        videosEl.innerHTML = "";
        meta.videos.forEach((v) => videosEl.appendChild(createVideoCard(v)));
      }
      if (Array.isArray(meta.articles) && meta.articles.length) {
        articlesSection.hidden = false;
        articlesEl.innerHTML = "";
        meta.articles.forEach((a) => articlesEl.appendChild(createArticleCard(a)));
      }
      if (Array.isArray(meta.citations) && meta.citations.length) {
        this.setCitations(meta.citations);
      }
      if (Array.isArray(meta.suggestions) && meta.suggestions.length) {
        suggestionsEl.hidden = false;
        suggestionsEl.innerHTML = "";
        meta.suggestions.forEach((prompt) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "prompt-chip";
          btn.textContent = prompt;
          btn.addEventListener("click", () => onSuggestionClick?.(prompt));
          suggestionsEl.appendChild(btn);
        });
      }
      const parts = [];
      if (meta.mode) parts.push(`Mode: ${meta.mode}`);
      if (meta.detected_language) parts.push(`Lang: ${meta.detected_language}`);
      if (Array.isArray(meta.sources_executed) && meta.sources_executed.length) {
        parts.push(`Sources: ${meta.sources_executed.join(", ")}`);
      }
      if (parts.length || speakBtn) {
        footerEl.hidden = false;
        metaEl.textContent = parts.join(" • ");
      }
    },

    finish() {
      const donePill = document.createElement("span");
      donePill.className = "status-pill is-done";
      donePill.textContent = "Complete";
      statusesEl.appendChild(donePill);
    },

    setError(message) {
      const errEl = document.createElement("div");
      errEl.className = "stream-error";
      errEl.textContent = `Stream error: ${message}`;
      statusesEl.appendChild(errEl);
    },
  };
}
