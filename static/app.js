const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const chatInput = document.getElementById("chatInput");
const sendBtn = document.getElementById("sendBtn");
const languageSelect = document.getElementById("languageSelect");
const suggestionBar = document.getElementById("suggestionBar");
const categoryList = document.getElementById("categoryList");
const headlineList = document.getElementById("headlineList");
const feedDot = document.getElementById("feedDot");
const feedStatusText = document.getElementById("feedStatusText");
const engineStatusText = document.getElementById("engineStatusText");
const refreshBtn = document.getElementById("refreshBtn");
const clearBtn = document.getElementById("clearBtn");
const sidebar = document.getElementById("sidebar");
const menuToggleBtn = document.getElementById("menuToggleBtn");

const embedModal = document.getElementById("embedModal");
const embedGuideBtn = document.getElementById("embedGuideBtn");
const closeModalBtn = document.getElementById("closeModalBtn");
const embedSnippet = document.getElementById("embedSnippet");
const copySnippetBtn = document.getElementById("copySnippetBtn");
const previewWidgetBtn = document.getElementById("previewWidgetBtn");

const history = [];
let activeCategory = null;
let widgetLoaded = false;

function escapeHtml(text) {
  return String(text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatMessageText(text) {
  const escaped = escapeHtml(text);
  return escaped.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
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

  const imgUrl = article.thumbnail_url || article.image_url;
  const imgHtml = imgUrl
    ? `<img class="article-thumb" src="${escapeHtml(imgUrl)}" alt="${escapeHtml(article.title)}" loading="lazy" onerror="this.style.display='none'" />`
    : "";

  const breakingBadge = article.is_breaking
    ? `<span class="badge badge-breaking">BREAKING</span>`
    : "";
  const liveBadge = article.is_live_blog
    ? `<span class="badge badge-live">${escapeHtml(article.live_status || "LIVE")}</span>`
    : "";

  card.innerHTML = `
    ${imgHtml}
    <div class="article-body">
      <div class="article-badges">
        <span class="badge badge-cat">${escapeHtml(article.category_name)}</span>
        ${breakingBadge}
        ${liveBadge}
      </div>
      <div class="article-title">${escapeHtml(article.title)}</div>
      <div class="article-summary">${escapeHtml(article.summary)}</div>
      <a class="article-link" href="${escapeHtml(article.full_url)}" target="_blank" rel="noopener noreferrer">
        पूरा पढ़ें / Read More ↗
      </a>
    </div>
  `;
  return card;
}

function appendMessage(role, text, articles = [], meta = "") {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.innerHTML = formatMessageText(text);
  row.appendChild(bubble);

  if (articles && articles.length > 0) {
    const grid = document.createElement("div");
    grid.className = "cards-grid";
    articles.forEach((art) => grid.appendChild(createArticleCard(art)));
    row.appendChild(grid);
  }

  if (meta) {
    const metaEl = document.createElement("div");
    metaEl.className = "msg-meta";
    metaEl.textContent = meta;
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
  const el = document.getElementById("typingRow");
  if (el) el.remove();
}

async function sendMessage(text) {
  const trimmed = (text || "").trim();
  if (!trimmed) return;

  sidebar.classList.remove("open");
  appendMessage("user", trimmed);
  chatInput.value = "";
  sendBtn.disabled = true;
  appendTypingIndicator();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: trimmed,
        history: history.slice(-10),
        language: languageSelect.value,
        category: activeCategory,
        use_llm: true,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    removeTypingIndicator();

    history.push({ role: "user", content: trimmed });
    history.push({ role: "assistant", content: data.reply });

    const meta = `Mode: ${data.mode} • Intent: ${data.intent} • Lang: ${data.detected_language}`;
    appendMessage("assistant", data.reply, data.articles || [], meta);
    renderSuggestions(data.suggestions || []);
  } catch (err) {
    removeTypingIndicator();
    appendMessage("assistant", `माफ़ कीजिए, अनुरोध पूरा नहीं हो सका (${err.message}). कृपया पुनः प्रयास करें।`);
  } finally {
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

async function loadStatusAndSidebar() {
  try {
    const [healthRes, catRes, artRes] = await Promise.all([
      fetch("/health"),
      fetch("/api/categories"),
      fetch("/api/articles?limit=12"),
    ]);

    if (healthRes.ok) {
      const health = await healthRes.json();
      feedDot.className = `status-dot ${health.feed_source === "live_api" ? "" : "fallback"}`;
      feedStatusText.textContent = `${health.article_count} articles (${health.feed_source})`;
      const llmText = health.llm_active_provider
        ? `AI: ${health.llm_active_provider.toUpperCase()} + Hybrid Search`
        : "AI: Hybrid Multilingual Search";
      engineStatusText.textContent = llmText;
    }

    if (catRes.ok) {
      const categories = await catRes.json();
      categoryList.innerHTML = "";
      const allBtn = document.createElement("button");
      allBtn.className = `chip ${activeCategory === null ? "active" : ""}`;
      allBtn.textContent = "सभी / All";
      allBtn.addEventListener("click", () => {
        activeCategory = null;
        loadStatusAndSidebar();
      });
      categoryList.appendChild(allBtn);

      categories.forEach((cat) => {
        const btn = document.createElement("button");
        btn.className = `chip ${activeCategory === cat.slug ? "active" : ""}`;
        btn.textContent = `${cat.name} (${cat.count})`;
        btn.addEventListener("click", () => {
          activeCategory = cat.slug;
          loadStatusAndSidebar();
          sendMessage(`${cat.name} की खबरें दिखाओ`);
        });
        categoryList.appendChild(btn);
      });
    }

    if (artRes.ok) {
      const articles = await artRes.json();
      headlineList.innerHTML = "";
      articles.forEach((art) => {
        const btn = document.createElement("button");
        btn.className = "headline-item";
        const badges = [
          `<span class="badge badge-cat">${escapeHtml(art.category_name)}</span>`,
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
  } catch (err) {
    feedStatusText.textContent = "Feed status unavailable";
  }
}

function resetWelcome() {
  chatMessages.innerHTML = "";
  history.length = 0;
  appendMessage(
    "assistant",
    "नमस्ते! मैं Rsamachar समाचार सहायक हूँ।\nआप मुझसे ताज़ा खबरों, ब्रेकिंग न्यूज़, लाइव अपडेट या किसी भी खबर के बारे में हिंदी, English या Hinglish में पूछ सकते हैं।",
    [],
    "Ready • Hindi / English / Hinglish"
  );
  renderSuggestions([
    "ब्रेकिंग न्यूज़ क्या है?",
    "Bihar mein nayi train kaun si aayi?",
    "Who won Bigg Boss 20?",
    "Sensex Nifty ka kya haal hai?",
    "Calcutta High Court divorce verdict",
  ]);
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(chatInput.value);
});

document.querySelectorAll(".quick-filter-row .chip").forEach((btn) => {
  btn.addEventListener("click", () => sendMessage(btn.dataset.prompt));
});

refreshBtn.addEventListener("click", async () => {
  refreshBtn.disabled = true;
  refreshBtn.textContent = "Refreshing...";
  try {
    await fetch("/api/refresh", { method: "POST" });
    await loadStatusAndSidebar();
  } finally {
    refreshBtn.disabled = false;
    refreshBtn.textContent = "↻ Refresh";
  }
});

clearBtn.addEventListener("click", resetWelcome);
menuToggleBtn.addEventListener("click", () => sidebar.classList.toggle("open"));

embedGuideBtn.addEventListener("click", () => {
  const origin = window.location.origin;
  embedSnippet.textContent = `<script\n  src="${origin}/static/widget.js"\n  data-api="${origin}"\n  data-title="Rsamachar AI"\n  defer\n></script>`;
  embedModal.classList.remove("hidden");
});

closeModalBtn.addEventListener("click", () => embedModal.classList.add("hidden"));
embedModal.addEventListener("click", (e) => {
  if (e.target === embedModal) embedModal.classList.add("hidden");
});

copySnippetBtn.addEventListener("click", async () => {
  await navigator.clipboard.writeText(embedSnippet.textContent);
  copySnippetBtn.textContent = "Copied!";
  setTimeout(() => (copySnippetBtn.textContent = "Copy Code"), 1500);
});

previewWidgetBtn.addEventListener("click", () => {
  embedModal.classList.add("hidden");
  if (!widgetLoaded) {
    const s = document.createElement("script");
    s.src = "/static/widget.js";
    s.dataset.api = window.location.origin;
    s.dataset.title = "Rsamachar AI";
    s.dataset.open = "true";
    document.body.appendChild(s);
    widgetLoaded = true;
  }
});

resetWelcome();
loadStatusAndSidebar();
