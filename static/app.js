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
  sendBtn.disabled = busy;
  sendBtn.textContent = busy ? "Waiting..." : DEFAULT_SEND_LABEL;
  chatInput.disabled = busy;
  if (micBtn) micBtn.disabled = busy;
}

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

function cleanTextForSpeech(text) {
  return String(text || "")
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/📰|🔴|🟢/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function stopSpeech() {
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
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
  utter.rate = 1.0;

  const voices = window.speechSynthesis.getVoices();
  const preferred = voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(hasHindi ? "hi" : "en-in"))
    || voices.find((v) => v.lang && v.lang.toLowerCase().startsWith(hasHindi ? "hi" : "en"));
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
  const el = document.getElementById("typingRow");
  if (el) el.remove();
}

function createStreamingMessage() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble streaming-cursor";
  row.appendChild(bubble);

  const cardsContainer = document.createElement("div");
  row.appendChild(cardsContainer);

  const metaEl = document.createElement("div");
  metaEl.className = "msg-meta";
  row.appendChild(metaEl);

  chatMessages.appendChild(row);
  chatMessages.scrollTop = chatMessages.scrollHeight;

  let displayedText = "";
  let pendingQueue = "";
  let streamEnded = false;
  let pendingMeta = "";
  let pendingCards = [];
  let onDrainComplete = null;

  const timer = setInterval(() => {
    if (pendingQueue.length > 0) {
      // Reveal 3 chars per tick (~150 chars/sec) so bursts still animate smoothly.
      const step = pendingQueue.length > 180 ? 8 : 3;
      displayedText += pendingQueue.slice(0, step);
      pendingQueue = pendingQueue.slice(step);
      bubble.innerHTML = formatMessageText(displayedText);
      chatMessages.scrollTop = chatMessages.scrollHeight;
    } else if (streamEnded) {
      clearInterval(timer);
      bubble.classList.remove("streaming-cursor");
      if (pendingMeta) {
        const span = document.createElement("span");
        span.textContent = pendingMeta;
        metaEl.appendChild(span);
      }
      let speakBtn = null;
      if ("speechSynthesis" in window && displayedText.trim()) {
        speakBtn = createSpeakButton(() => displayedText);
        metaEl.appendChild(speakBtn);
      }
      if (pendingCards && pendingCards.length > 0) {
        const grid = document.createElement("div");
        grid.className = "cards-grid";
        pendingCards.forEach((art) => grid.appendChild(createArticleCard(art)));
        cardsContainer.appendChild(grid);
      }
      chatMessages.scrollTop = chatMessages.scrollHeight;
      if (autoVoiceEnabled && displayedText.trim()) {
        speakText(displayedText, speakBtn);
      }
      if (onDrainComplete) onDrainComplete();
    }
  }, 18);

  return {
    pushText(chunk) {
      pendingQueue += chunk;
    },
    setCards(articles) {
      pendingCards = articles || [];
    },
    finish(meta) {
      pendingMeta = meta || "";
      streamEnded = true;
      return new Promise((resolve) => {
        if (!pendingQueue.length && !bubble.classList.contains("streaming-cursor")) {
          resolve();
        } else {
          onDrainComplete = resolve;
        }
      });
    },
    cancel() {
      clearInterval(timer);
      bubble.classList.remove("streaming-cursor");
      if (onDrainComplete) onDrainComplete();
    },
  };
}

async function sendMessage(text) {
  if (isSending) return;
  const trimmed = (text || "").trim();
  if (!trimmed) return;

  if (activeRecognition) {
    activeRecognition.stop();
  }
  stopSpeech();
  closeMobileSidebar();
  appendMessage("user", trimmed);
  chatInput.value = "";
  setBusyState(true);
  appendTypingIndicator();

  let streamView = null;
  let fullReply = "";
  const controller = new AbortController();
  activeStreamController = controller;

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        message: trimmed,
        history: history.slice(-10),
        language: languageSelect.value,
        category: activeCategory,
        use_llm: true,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    if (!res.body) throw new Error("Streaming body unavailable");

    removeTypingIndicator();
    streamView = createStreamingMessage();
    activeStreamView = streamView;

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalMeta = null;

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

      if (eventName === "start") {
        streamView.setCards(payload.articles || []);
      } else if (eventName === "delta") {
        const chunk = payload.text || "";
        fullReply += chunk;
        streamView.pushText(chunk);
      } else if (eventName === "done") {
        finalMeta = payload;
        streamView.setCards(payload.articles || []);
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

    history.push({ role: "user", content: trimmed });
    history.push({ role: "assistant", content: fullReply });

    const metaStr = finalMeta
      ? `Mode: ${finalMeta.mode} • Intent: ${finalMeta.intent} • Lang: ${finalMeta.detected_language}`
      : "";
    await streamView.finish(metaStr);
    renderSuggestions((finalMeta && finalMeta.suggestions) || []);
  } catch (err) {
    removeTypingIndicator();
    if (err && err.name === "AbortError") {
      if (streamView) streamView.cancel();
    } else if (streamView) {
      await streamView.finish("");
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
      fetch("/api/categories"),
      fetch("/api/articles?limit=12"),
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
          if (isSending) return;
          sendMessage("ताज़ा खबरें दिखाओ");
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
      const breakingArt = articles.find((a) => a.is_breaking) || articles[0];
      if (breakingHeadlineBtn && breakingArt) {
        breakingHeadlineBtn.textContent = breakingArt.title;
        breakingHeadlineBtn.onclick = () => sendMessage(breakingArt.title);
      }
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
    // Ignore transient sidebar refresh errors.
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

function closeMobileSidebar() {
  sidebar.classList.remove("open");
  if (sidebarBackdrop) sidebarBackdrop.classList.remove("open");
}

function toggleMobileSidebar() {
  const isOpen = sidebar.classList.toggle("open");
  if (sidebarBackdrop) sidebarBackdrop.classList.toggle("open", isOpen);
}

clearBtn.addEventListener("click", () => {
  if (activeStreamController) {
    activeStreamController.abort();
    activeStreamController = null;
  }
  if (activeStreamView) {
    activeStreamView.cancel();
    activeStreamView = null;
  }
  removeTypingIndicator();
  setBusyState(false);
  stopSpeech();
  resetWelcome();
});
menuToggleBtn.addEventListener("click", toggleMobileSidebar);
if (sidebarCloseBtn) sidebarCloseBtn.addEventListener("click", closeMobileSidebar);
if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeMobileSidebar);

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
      const langChoice = languageSelect.value;
      recognition.lang = langChoice === "en" ? "en-IN" : "hi-IN";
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
          appendMessage("assistant", "Microphone permission was denied. Please allow mic access in browser settings to use voice input.");
        }
      };

      recognition.onend = () => {
        activeRecognition = null;
        micBtn.classList.remove("listening");
        chatInput.placeholder = prevPlaceholder;
        const text = chatInput.value.trim();
        if (heardSpeech && text) {
          sendMessage(text);
        }
      };

      recognition.start();
    });
  }
}

resetWelcome();
loadStatusAndSidebar();
