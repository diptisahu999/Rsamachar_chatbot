import { CONFIG } from "./config.js";

const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const languageSelect = document.getElementById("languageSelect");
const suggestionBar = document.getElementById("suggestionBar");
const categoryList = document.getElementById("categoryList");
const headlineList = document.getElementById("headlineList");
const refreshBtn = document.getElementById("refreshBtn");
const clearBtn = document.getElementById("clearBtn");
const voiceToggleBtn = document.getElementById("voiceToggleBtn");
const micBtn = document.getElementById("micBtn");
const sidebar = document.getElementById("sidebar");
const menuToggleBtn = document.getElementById("menuToggleBtn");
const sidebarCloseBtn = document.getElementById("sidebarCloseBtn");
const sidebarBackdrop = document.getElementById("sidebarBackdrop");
const navCategoryStrip = document.getElementById("navCategoryStrip");
const breakingHeadlineBtn = document.getElementById("breakingHeadlineBtn");

const history = [];
let activeCategory = null;
let autoVoiceEnabled = false;
let activeRecognition = null;
let activeSpeakButton = null;
let isSending = false;
let activeStreamController = null;
let activeStreamView = null;
const DEFAULT_SEND_LABEL = "Send / खोजें";

function setBusyState(busy) {
  isSending = busy;
  document.body.classList.toggle("is-busy", busy);
  if (busy) {
    sendBtn.disabled = false;
    sendBtn.textContent = "■ Stop";
    sendBtn.title = "Stop generating";
    chatInput.placeholder = "Processing...";
  } else {
    sendBtn.disabled = false;
    sendBtn.textContent = DEFAULT_SEND_LABEL;
    sendBtn.title = "Send query";
    chatInput.placeholder = "खबर पूछें... e.g. 'Gujarat ki latest news' or 'Cricket news'";
  }
  chatInput.disabled = busy;
  if (micBtn) micBtn.disabled = busy;
}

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

function formatInlineMarkdown(escapedLine) {
  let out = escapedLine.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_, label, href) =>
      `<a class="answer-link" href="${href}" target="_blank" rel="noopener noreferrer">${label}</a>`
  );
  return out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
}

function formatMessageText(text) {
  const cleaned = String(text ?? "").replace(/(?:^|\n)\s*FOLLOWUPS?\s*:[\s\S]*$/i, "").trim();
  const lines = cleaned.split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i];
    const isTableRow = raw.trim().startsWith("|") && raw.trim().endsWith("|");
    if (isTableRow && i + 1 < lines.length && /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())) {
      const parseCells = (line) =>
        line.trim().slice(1, -1).split("|").map((c) => formatInlineMarkdown(escapeHtml(c.trim())));
      const headers = parseCells(raw);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().startsWith("|") && lines[i].trim().endsWith("|")) {
        bodyRows.push(parseCells(lines[i]));
        i += 1;
      }
      out.push(
        `<div class="md-table-wrap"><table class="md-table"><thead><tr>${headers
          .map((h) => `<th>${h}</th>`)
          .join("")}</tr></thead><tbody>${bodyRows
          .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
          .join("")}</tbody></table></div>`
      );
      continue;
    }
    const headingMatch = raw.match(/^\s*#{1,4}\s+(.+)$/);
    if (headingMatch) {
      out.push(`<strong>${formatInlineMarkdown(escapeHtml(headingMatch[1].trim()))}</strong>`);
      i += 1;
      continue;
    }
    out.push(formatInlineMarkdown(escapeHtml(raw)));
    i += 1;
  }
  return out.join("\n");
}

function renderSuggestions(items) {
  suggestionBar.innerHTML = "";
  (items || []).forEach((label) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.textContent = label;
    btn.addEventListener("click", () => sendMessage(label));
    suggestionBar.appendChild(btn);
  });
}

function createArticleCard(article) {
  const card = document.createElement("article");
  card.className = "article-card";
  const imgUrl = safeUrl(article.thumbnail_url || article.image_url);
  const isExternalWeb = article.source_type === "web_search";
  const fullUrl = isExternalWeb ? "" : safeUrl(article.full_url);
  const imgHtml = imgUrl
    ? `<img class="article-thumb" src="${escapeHtml(imgUrl)}" alt="${escapeHtml(article.title)}" loading="lazy" onerror="this.style.display='none'" />`
    : "";
  const breakingBadge = article.is_breaking ? `<span class="badge badge-breaking">BREAKING</span>` : "";
  const liveBadge = article.is_live_blog
    ? `<span class="badge badge-live">${escapeHtml(article.live_status || "LIVE")}</span>`
    : "";

  const catLabel = isExternalWeb && article.category_name === "Web Search" ? "समाचार" : (article.category_name || "समाचार");
  const pubLabel = article.published_label ? `<div class="article-time">${escapeHtml(article.published_label)}</div>` : "";
  card.innerHTML = `
    ${imgHtml}
    <div class="article-body">
      <div class="article-badges">
        <span class="badge badge-cat">${escapeHtml(catLabel)}</span>
        ${breakingBadge}
        ${liveBadge}
      </div>
      <div class="article-title">${escapeHtml(article.title)}</div>
      <div class="article-summary">${escapeHtml(article.summary || "")}</div>
      ${pubLabel}
      ${
        fullUrl
          ? `<a class="article-link" href="${escapeHtml(fullUrl)}" target="_blank" rel="noopener noreferrer">पूरा पढ़ें / Read More ↗</a>`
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
  const isExternalVideo = video.source === "Web Video";
  const pageUrl = isExternalVideo ? "" : safeUrl(video.url);
  const durationHtml = video.duration ? `<span class="video-duration">${escapeHtml(video.duration)}</span>` : "";
  const timeText = video.published_label || video.published_at || "";
  const timeHtml = timeText ? `<span class="video-time">${escapeHtml(timeText)}</span>` : `<span></span>`;

  const preview = document.createElement("div");
  preview.className = "video-preview";
  preview.innerHTML = `
    ${thumb ? `<img class="video-thumb" src="${escapeHtml(thumb)}" alt="${escapeHtml(video.title)}" loading="lazy" />` : ""}
    ${durationHtml}
    <button type="button" class="${thumb ? "video-play-btn" : "video-play-btn video-play-inline"}" aria-label="Play video">${thumb ? "▶" : "▶ Play"}</button>
    <div class="video-overlay">
      <div class="video-overlay-title">${escapeHtml(video.title || "Related Video")}</div>
      <div class="video-overlay-footer">
        ${timeHtml}
        ${pageUrl ? `<a class="video-watch-link" href="${escapeHtml(pageUrl)}" target="_blank" rel="noopener noreferrer">Watch ↗</a>` : ""}
      </div>
    </div>
  `;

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

  card.appendChild(preview);
  return card;
}

function cleanTextForSpeech(text) {
  return String(text || "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function stopSpeech() {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  if (activeSpeakButton) {
    activeSpeakButton.classList.remove("speaking");
    activeSpeakButton.textContent = "🔊 Listen";
    activeSpeakButton = null;
  }
}

function speakText(text, btn = null) {
  if (!("speechSynthesis" in window)) return;
  const wasSame = btn && activeSpeakButton === btn;
  stopSpeech();
  if (wasSame) return;

  const cleaned = cleanTextForSpeech(text);
  if (!cleaned) return;

  const utter = new SpeechSynthesisUtterance(cleaned);
  const hasHindi = /[\u0900-\u097F]/.test(cleaned);
  utter.lang = hasHindi ? "hi-IN" : "en-IN";
  const voices = window.speechSynthesis.getVoices();
  const preferred =
    voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(hasHindi ? "hi" : "en-in")) ||
    voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(hasHindi ? "hi" : "en"));
  if (preferred) utter.voice = preferred;

  if (btn) {
    activeSpeakButton = btn;
    btn.classList.add("speaking");
    btn.textContent = "⏹ Stop";
  }
  utter.onend = () => {
    if (btn && activeSpeakButton === btn) {
      btn.classList.remove("speaking");
      btn.textContent = "🔊 Listen";
      activeSpeakButton = null;
    }
  };
  utter.onerror = utter.onend;
  window.speechSynthesis.speak(utter);
}

function createSpeakButton(getTextFn) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "speak-btn";
  btn.textContent = "🔊 Listen";
  btn.addEventListener("click", () => speakText(getTextFn(), btn));
  return btn;
}

function appendMessage(role, text, meta = "") {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.innerHTML = formatMessageText(text);
  row.appendChild(bubble);

  if (meta || role === "assistant") {
    const metaEl = document.createElement("div");
    metaEl.className = "msg-meta";
    if (meta) {
      const span = document.createElement("span");
      span.textContent = meta;
      metaEl.appendChild(span);
    }
    if (role === "assistant" && "speechSynthesis" in window) {
      metaEl.appendChild(createSpeakButton(() => text));
    }
    row.appendChild(metaEl);
  }
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendTypingIndicator() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.id = "typingRow";
  row.innerHTML = `<div class="msg-bubble typing-indicator"><span></span><span></span><span></span></div>`;
  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function removeTypingIndicator() {
  document.getElementById("typingRow")?.remove();
}

function createStreamingMessage() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";

  const statusPill = document.createElement("div");
  statusPill.className = "msg-status-line";
  statusPill.hidden = true;
  row.appendChild(statusPill);

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble streaming-cursor";
  row.appendChild(bubble);

  const videosContainer = document.createElement("div");
  videosContainer.className = "media-section";
  videosContainer.hidden = true;
  row.appendChild(videosContainer);

  const cardsContainer = document.createElement("div");
  cardsContainer.className = "media-section";
  cardsContainer.hidden = true;
  row.appendChild(cardsContainer);

  const citationsContainer = document.createElement("div");
  citationsContainer.className = "citation-strip";
  citationsContainer.hidden = true;
  row.appendChild(citationsContainer);

  const metaEl = document.createElement("div");
  metaEl.className = "msg-meta";
  row.appendChild(metaEl);

  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;

  let displayedText = "";
  let pendingMeta = null;
  let finished = false;

  const renderFinalExtras = () => {
    bubble.classList.remove("streaming-cursor");
    statusPill.hidden = true;

    if (pendingMeta && typeof pendingMeta.final_response === "string" && pendingMeta.final_response.trim()) {
      // Snap cleanly to the backend-sanitized final answer (removes any proxy stream duplication/tags)
      displayedText = pendingMeta.final_response.trim();
      bubble.innerHTML = formatMessageText(displayedText);
    } else if (!displayedText.trim() && pendingMeta && (pendingMeta.articles || []).length > 0) {
      displayedText = "यहाँ इस विषय से जुड़ी नवीनतम जानकारी नीचे दी गई है:";
      bubble.innerHTML = formatMessageText(displayedText);
    }

    if (pendingMeta) {
      const videos = pendingMeta.videos || [];
      if (videos.length > 0) {
        videosContainer.hidden = false;
        videosContainer.innerHTML = `<div class="media-section-title">Related Videos • वीडियो</div>`;
        const vgrid = document.createElement("div");
        vgrid.className = "video-grid";
        videos.forEach((v) => vgrid.appendChild(createVideoCard(v)));
        videosContainer.appendChild(vgrid);
      }

      const articles = pendingMeta.articles || [];
      if (articles.length > 0) {
        cardsContainer.hidden = false;
        cardsContainer.innerHTML = `<div class="media-section-title">Related Stories • संबंधित खबरें</div>`;
        const grid = document.createElement("div");
        grid.className = "cards-grid";
        articles.forEach((art) => grid.appendChild(createArticleCard(art)));
        cardsContainer.appendChild(grid);
      }

      const citations = (pendingMeta.citations || []).filter((c) => c.source !== "web_search");
      if (citations.length > 0) {
        citationsContainer.hidden = false;
        citationsContainer.innerHTML = `<strong>Sources:</strong>`;
        citations.slice(0, 8).forEach((c) => {
          const href = safeUrl(c.locator);
          const el = document.createElement(href ? "a" : "span");
          el.className = "citation-chip";
          el.textContent = c.title || c.source || "source";
          if (href) {
            el.href = href;
            el.target = "_blank";
            el.rel = "noopener noreferrer";
          }
          citationsContainer.appendChild(el);
        });
      }

      const metaParts = [];
      if (pendingMeta.mode) metaParts.push(`Mode: ${pendingMeta.mode}`);
      if (pendingMeta.category) metaParts.push(`Intent: ${pendingMeta.category}`);
      if (pendingMeta.detected_language) metaParts.push(`Lang: ${pendingMeta.detected_language}`);
      if (Array.isArray(pendingMeta.sources_executed) && pendingMeta.sources_executed.length) {
        metaParts.push(`Sources: ${pendingMeta.sources_executed.join(", ")}`);
      }
      if (metaParts.length) {
        const span = document.createElement("span");
        span.textContent = metaParts.join(" • ");
        metaEl.appendChild(span);
      }
    }

    let speakBtn = null;
    if ("speechSynthesis" in window && displayedText.trim()) {
      speakBtn = createSpeakButton(() => displayedText);
      metaEl.appendChild(speakBtn);
    }

    chatMessages.scrollTop = chatMessages.scrollHeight;
    if (autoVoiceEnabled && displayedText.trim()) speakText(displayedText, speakBtn);
  };

  return {
    setStatus(msg) {
      statusPill.hidden = false;
      statusPill.textContent = msg;
    },
    pushText(chunk) {
      statusPill.hidden = true;
      displayedText += chunk;
      bubble.innerHTML = formatMessageText(displayedText);
      chatMessages.scrollTop = chatMessages.scrollHeight;
    },
    setMeta(meta) {
      pendingMeta = meta;
    },
    finish() {
      if (finished) return Promise.resolve();
      finished = true;
      renderFinalExtras();
      return Promise.resolve();
    },
    cancel() {
      finished = true;
      bubble.classList.remove("streaming-cursor");
      statusPill.hidden = true;
    },
  };
}

async function sendMessage(text) {
  if (isSending) return;
  const trimmed = (text || "").trim();
  if (!trimmed) return;

  if (activeRecognition) activeRecognition.stop();
  stopSpeech();
  closeMobileSidebar();
  appendMessage("user", trimmed);
  chatInput.value = "";
  setBusyState(true);
  appendTypingIndicator();

  let streamView = null;
  let fullReply = "";
  let finalMeta = null;
  const controller = new AbortController();
  activeStreamController = controller;

  try {
    const res = await fetch(`${CONFIG.apiBaseUrl}${CONFIG.streamEndpoint}`, {
      method: "POST",
      headers: CONFIG.defaultHeaders,
      signal: controller.signal,
      body: JSON.stringify({
        query: trimmed,
        history: history.slice(-10),
        language: languageSelect.value,
      }),
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

    removeTypingIndicator();
    streamView = createStreamingMessage();
    activeStreamView = streamView;

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const handleEventBlock = (block) => {
      const lines = block.split("\n");
      let eventName = "message";
      const dataLines = [];
      for (const line of lines) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      const payload = JSON.parse(dataLines.join("\n"));

      if (eventName === "status") {
        streamView.setStatus(payload.message || "Working...");
      } else if (eventName === "token") {
        const chunk = payload.token || "";
        fullReply += chunk;
        streamView.pushText(chunk);
      } else if (eventName === "meta") {
        finalMeta = payload;
        streamView.setMeta(payload);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replaceAll("\r\n", "\n");
      let sepIdx;
      while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, sepIdx).trim();
        buffer = buffer.slice(sepIdx + 2);
        if (block) handleEventBlock(block);
      }
    }
    if (buffer.trim()) handleEventBlock(buffer.trim());

    if (finalMeta && typeof finalMeta.final_response === "string" && finalMeta.final_response.trim()) {
      fullReply = finalMeta.final_response.trim();
    }
    if (fullReply.trim()) {
      history.push({ role: "user", content: trimmed.slice(0, 2000) });
      history.push({ role: "assistant", content: fullReply.slice(0, 2000) });
    }

    await streamView.finish();
    renderSuggestions((finalMeta && finalMeta.suggestions) || []);
  } catch (err) {
    removeTypingIndicator();
    if (err && err.name === "AbortError") {
      if (streamView) streamView.cancel();
    } else if (streamView) {
      await streamView.finish();
    } else {
      appendMessage("assistant", `माफ़ कीजिए, अनुरोध पूरा नहीं हो सका (${err.message}). कृपया पुनः प्रयास करें।`);
    }
  } finally {
    if (activeStreamController === controller) activeStreamController = null;
    if (activeStreamView === streamView) activeStreamView = null;
    setBusyState(false);
    chatInput.focus();
  }
}

async function loadStatusAndSidebar() {
  try {
    const [catRes, artRes] = await Promise.all([
      fetch(`${CONFIG.apiBaseUrl}${CONFIG.categoriesEndpoint}`),
      fetch(`${CONFIG.apiBaseUrl}${CONFIG.articlesEndpoint}?limit=12`),
    ]);

    if (catRes.ok) {
      const categories = await catRes.json();
      categoryList.innerHTML = "";
      if (navCategoryStrip) navCategoryStrip.innerHTML = "";

      const allBtn = document.createElement("button");
      allBtn.className = `chip ${activeCategory === null ? "active" : ""}`;
      allBtn.textContent = "सभी / All";
      allBtn.addEventListener("click", () => {
        if (isSending) return;
        activeCategory = null;
        loadStatusAndSidebar();
      });
      categoryList.appendChild(allBtn);

      if (navCategoryStrip) {
        const homeNav = document.createElement("button");
        homeNav.className = `rs-nav-btn ${activeCategory === null ? "active" : ""}`;
        homeNav.textContent = "होम";
        homeNav.addEventListener("click", () => {
          if (isSending) return;
          activeCategory = null;
          loadStatusAndSidebar();
          sendMessage("ताज़ा खबरें दिखाओ");
        });
        navCategoryStrip.appendChild(homeNav);

        const latestNav = document.createElement("button");
        latestNav.className = "rs-nav-btn";
        latestNav.textContent = "ताजा खबर";
        latestNav.addEventListener("click", () => {
          if (!isSending) sendMessage("ताज़ा खबरें दिखाओ");
        });
        navCategoryStrip.appendChild(latestNav);
      }

      categories.forEach((cat) => {
        const btn = document.createElement("button");
        btn.className = `chip ${activeCategory === cat.slug ? "active" : ""}`;
        btn.textContent = `${cat.name} (${cat.count})`;
        btn.addEventListener("click", () => {
          if (isSending) return;
          activeCategory = cat.slug;
          loadStatusAndSidebar();
          sendMessage(`${cat.name} की खबरें दिखाओ`);
        });
        categoryList.appendChild(btn);

        if (navCategoryStrip) {
          const navBtn = document.createElement("button");
          navBtn.className = `rs-nav-btn ${activeCategory === cat.slug ? "active" : ""}`;
          navBtn.textContent = cat.name;
          navBtn.addEventListener("click", () => {
            if (isSending) return;
            activeCategory = cat.slug;
            loadStatusAndSidebar();
            sendMessage(`${cat.name} की खबरें दिखाओ`);
          });
          navCategoryStrip.appendChild(navBtn);
        }
      });
    }

    if (artRes.ok) {
      const articles = await artRes.json();
      headlineList.innerHTML = "";
      if (!articles.length) {
        headlineList.innerHTML = `<div class="headline-empty">Live feed currently unavailable. Click ↻ Refresh once the RSamachar API is reachable.</div>`;
        return;
      }
      const breakingArt = articles.find((a) => a.is_breaking) || articles[0];
      if (breakingHeadlineBtn && breakingArt) {
        breakingHeadlineBtn.textContent = breakingArt.title;
        breakingHeadlineBtn.onclick = () => sendMessage(breakingArt.title);
      }
      articles.forEach((art) => {
        const btn = document.createElement("button");
        btn.className = "headline-item";
        const badges = [
          `<span class="badge badge-cat">${escapeHtml(art.category_name || "समाचार")}</span>`,
          art.is_breaking ? `<span class="badge badge-breaking">BREAKING</span>` : "",
          art.is_live_blog ? `<span class="badge badge-live">LIVE</span>` : "",
        ].join("");
        btn.innerHTML = `
          <div class="headline-meta">${badges}</div>
          <div>${escapeHtml(art.title)}</div>
        `;
        btn.addEventListener("click", () => sendMessage(art.title));
        headlineList.appendChild(btn);
      });
    }
  } catch {
    headlineList.innerHTML = `<div class="headline-empty">Unable to reach backend feed endpoints.</div>`;
  }
}

function resetWelcome() {
  chatMessages.innerHTML = "";
  history.length = 0;
  appendMessage(
    "assistant",
    "नमस्ते! मैं RSamachar समाचार सहायक हूँ।\nआप मुझसे ताज़ा खबरों, ब्रेकिंग न्यूज़, लाइव अपडेट या किसी भी खबर के बारे में हिंदी, English या Hinglish में पूछ सकते हैं।",
    "Ready • Hindi / English / Hinglish"
  );
  renderSuggestions([
    "ब्रेकिंग न्यूज़ क्या है?",
    "Gujarat ki latest news batao",
    "Show latest RSamachar headlines",
    "Politics news updates",
  ]);
}

sendBtn.addEventListener("click", (e) => {
  if (!isSending) return;
  e.preventDefault();
  activeStreamController?.abort();
  activeStreamController = null;
  activeStreamView?.cancel();
  activeStreamView = null;
  removeTypingIndicator();
  setBusyState(false);
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  if (isSending) return;
  sendMessage(chatInput.value);
});

document.querySelectorAll(".quick-filter-row .chip").forEach((btn) => {
  btn.addEventListener("click", () => sendMessage(btn.dataset.prompt));
});

refreshBtn.addEventListener("click", async () => {
  refreshBtn.disabled = true;
  refreshBtn.textContent = "Refreshing...";
  try {
    await fetch(`${CONFIG.apiBaseUrl}${CONFIG.refreshEndpoint}`, { method: "POST" });
    await loadStatusAndSidebar();
  } finally {
    refreshBtn.disabled = false;
    refreshBtn.textContent = "↻ Refresh";
  }
});

function closeMobileSidebar() {
  sidebar.classList.remove("open");
  sidebarBackdrop?.classList.remove("open");
}

function toggleMobileSidebar() {
  const isOpen = sidebar.classList.toggle("open");
  sidebarBackdrop?.classList.toggle("open", isOpen);
}

clearBtn.addEventListener("click", () => {
  activeStreamController?.abort();
  activeStreamController = null;
  activeStreamView?.cancel();
  activeStreamView = null;
  removeTypingIndicator();
  setBusyState(false);
  stopSpeech();
  resetWelcome();
});

menuToggleBtn.addEventListener("click", toggleMobileSidebar);
sidebarCloseBtn?.addEventListener("click", closeMobileSidebar);
sidebarBackdrop?.addEventListener("click", closeMobileSidebar);

if (voiceToggleBtn) {
  if (!("speechSynthesis" in window)) {
    voiceToggleBtn.style.display = "none";
  } else {
    voiceToggleBtn.addEventListener("click", () => {
      autoVoiceEnabled = !autoVoiceEnabled;
      voiceToggleBtn.classList.toggle("active", autoVoiceEnabled);
      voiceToggleBtn.setAttribute("aria-pressed", String(autoVoiceEnabled));
      voiceToggleBtn.textContent = autoVoiceEnabled ? "🔊 Voice On" : "🔇 Voice";
      if (!autoVoiceEnabled) stopSpeech();
    });
  }
}

if (micBtn) {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    micBtn.style.display = "none";
  } else {
    micBtn.addEventListener("click", () => {
      if (isSending) return;
      if (activeRecognition) {
        activeRecognition.stop();
        return;
      }
      stopSpeech();
      const recognition = new SpeechRecognition();
      recognition.lang = languageSelect.value === "en" ? "en-IN" : "hi-IN";
      recognition.interimResults = true;
      recognition.maxAlternatives = 1;

      let finalTranscript = "";
      let heardSpeech = false;
      activeRecognition = recognition;
      micBtn.classList.add("listening");
      const prevPlaceholder = chatInput.placeholder;
      chatInput.placeholder = "Listening... बोलें (Speak now)";

      recognition.onresult = (event) => {
        let interim = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const piece = event.results[i][0].transcript;
          if (piece && piece.trim()) heardSpeech = true;
          if (event.results[i].isFinal) finalTranscript += piece;
          else interim += piece;
        }
        chatInput.value = (finalTranscript || interim).trim();
      };

      recognition.onerror = (event) => {
        if (event.error === "not-allowed") {
          appendMessage("assistant", "Microphone permission was denied. Please allow mic access in browser settings.");
        }
      };

      recognition.onend = () => {
        activeRecognition = null;
        micBtn.classList.remove("listening");
        chatInput.placeholder = prevPlaceholder;
        const text = chatInput.value.trim();
        if (heardSpeech && text) sendMessage(text);
      };

      recognition.start();
    });
  }
}

resetWelcome();
loadStatusAndSidebar();
