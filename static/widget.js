(function () {
  if (window.__rsamacharWidgetLoaded) return;
  window.__rsamacharWidgetLoaded = true;

  const currentScript = document.currentScript || document.querySelector('script[src*="widget.js"]');
  const apiBase = (currentScript?.dataset?.api || window.location.origin).replace(/\/+$/, "");
  const widgetTitle = currentScript?.dataset?.title || "राष्ट्रीय समाचार AI";
  const accent = currentScript?.dataset?.accent || "#0b3366";
  const gold = "#f4b400";
  const red = "#c40000";
  const startOpen = currentScript?.dataset?.open === "true";

  const host = document.createElement("div");
  host.id = "rsamachar-chat-widget-root";
  document.body.appendChild(host);

  const shadow = host.attachShadow({ mode: "open" });
  const style = document.createElement("style");
  style.textContent = `
    :host {
      all: initial;
      font-family: "Inter", "Noto Sans Devanagari", system-ui, -apple-system, sans-serif;
    }
    .launcher {
      position: fixed;
      right: 20px;
      bottom: 20px;
      z-index: 2147483000;
      display: flex;
      align-items: center;
      gap: 8px;
      background: ${accent};
      color: #fff;
      border: none;
      border-radius: 999px;
      padding: 12px 18px;
      font-size: 14px;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 10px 26px rgba(0, 0, 0, 0.22);
      font-family: inherit;
    }
    .panel {
      position: fixed;
      right: 20px;
      bottom: 78px;
      width: 380px;
      max-width: calc(100vw - 24px);
      height: 540px;
      max-height: calc(100dvh - 104px);
      background: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 16px;
      box-shadow: 0 18px 48px rgba(15, 23, 42, 0.22);
      display: none;
      flex-direction: column;
      overflow: hidden;
      z-index: 2147483000;
    }
    @media (max-width: 480px) {
      .launcher {
        right: 12px;
        bottom: 12px;
        padding: 10px 14px;
        font-size: 13px;
      }
      .panel {
        left: 10px;
        right: 10px;
        bottom: 66px;
        width: auto;
        max-width: none;
        height: min(76dvh, 520px);
      }
      .form input {
        font-size: 16px;
      }
    }
    .panel.open {
      display: flex;
    }
    .header {
      background: ${accent};
      color: #fff;
      padding: 12px 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .header-title {
      font-weight: 700;
      font-size: 15px;
    }
    .header-sub {
      font-size: 11px;
      opacity: 0.9;
    }
    .close-btn {
      background: rgba(255,255,255,0.18);
      color: #fff;
      border: none;
      border-radius: 8px;
      width: 28px;
      height: 28px;
      cursor: pointer;
      font-size: 14px;
    }
    .messages {
      flex: 1;
      overflow-y: auto;
      padding: 12px;
      background: #f8f7f4;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .msg {
      max-width: 90%;
      padding: 9px 12px;
      border-radius: 12px;
      font-size: 13px;
      line-height: 1.5;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .msg.user {
      align-self: flex-end;
      background: ${accent};
      color: #fff;
      border-bottom-right-radius: 4px;
    }
    .msg.bot {
      align-self: flex-start;
      background: #fff;
      color: #111827;
      border: 1px solid #e5e7eb;
      border-bottom-left-radius: 4px;
    }
    .card {
      background: #fff;
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      padding: 9px;
      margin-top: 6px;
      font-size: 12px;
    }
    .card-title {
      font-weight: 700;
      color: #111827;
      margin-bottom: 4px;
    }
    .card a {
      color: ${red};
      font-weight: 700;
      text-decoration: none;
    }
    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      padding: 8px 12px;
      background: #fff;
      border-top: 1px solid #f1f5f9;
    }
    .chip {
      border: 1px solid #e5e7eb;
      background: #f8fafc;
      border-radius: 999px;
      padding: 4px 9px;
      font-size: 11.5px;
      cursor: pointer;
      font-family: inherit;
    }
    .form {
      display: flex;
      gap: 6px;
      padding: 10px;
      background: #fff;
      border-top: 1px solid #e5e7eb;
    }
    .form input {
      flex: 1;
      border: 1px solid #d1d5db;
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 13px;
      font-family: inherit;
      outline: none;
    }
    .form button.send-btn {
      background: ${gold};
      color: ${accent};
      border: none;
      border-radius: 8px;
      padding: 8px 12px;
      font-weight: 700;
      cursor: pointer;
      font-family: inherit;
    }
    .form button.mic-btn {
      background: #e8f1fb;
      color: ${accent};
      border: 1px solid #c9dcf3;
      border-radius: 8px;
      padding: 8px 10px;
      cursor: pointer;
      font-size: 14px;
    }
    .form button.mic-btn.listening {
      background: ${red};
      color: #fff;
      border-color: ${red};
    }
  `;
  shadow.appendChild(style);

  const wrapper = document.createElement("div");
  wrapper.innerHTML = `
    <div class="panel ${startOpen ? "open" : ""}" id="panel">
      <div class="header">
        <div>
          <div class="header-title">${widgetTitle}</div>
          <div class="header-sub">हिंदी • English • Hinglish News Bot</div>
        </div>
        <button class="close-btn" id="closeBtn" aria-label="Close">✕</button>
      </div>
      <div class="messages" id="messages"></div>
      <div class="chips" id="chips"></div>
      <form class="form" id="form">
        <input id="input" type="text" placeholder="Ask news in Hindi / English..." required />
        <button type="button" class="mic-btn" id="micBtn" title="Voice input">🎤</button>
        <button type="submit" class="send-btn">Send</button>
      </form>
    </div>
    <button class="launcher" id="launcher">📰 ${widgetTitle}</button>
  `;
  shadow.appendChild(wrapper);

  const panel = shadow.getElementById("panel");
  const launcher = shadow.getElementById("launcher");
  const closeBtn = shadow.getElementById("closeBtn");
  const messagesEl = shadow.getElementById("messages");
  const chipsEl = shadow.getElementById("chips");
  const form = shadow.getElementById("form");
  const input = shadow.getElementById("input");
  const micBtn = shadow.getElementById("micBtn");
  const history = [];
  let recognitionRef = null;
  let isWidgetSending = false;
  const sendButtonEl = shadow.querySelector(".send-btn");

  if (micBtn) {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      micBtn.style.display = "none";
    } else {
      micBtn.addEventListener("click", () => {
        if (recognitionRef) {
          recognitionRef.stop();
          return;
        }
        const rec = new SpeechRec();
        rec.lang = "hi-IN";
        rec.interimResults = true;
        let finalText = "";
        let heardSpeech = false;
        recognitionRef = rec;
        micBtn.classList.add("listening");
        rec.onresult = (ev) => {
          let interim = "";
          for (let i = ev.resultIndex; i < ev.results.length; i++) {
            const t = ev.results[i][0].transcript;
            if (t && t.trim()) heardSpeech = true;
            if (ev.results[i].isFinal) finalText += t;
            else interim += t;
          }
          input.value = (finalText || interim).trim();
        };
        rec.onend = () => {
          recognitionRef = null;
          micBtn.classList.remove("listening");
          const spoken = input.value.trim();
          if (heardSpeech && spoken) send(spoken);
        };
        rec.start();
      });
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function addMessage(role, text, articles = []) {
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.textContent = text;
    if (role === "bot" && articles.length > 0) {
      articles.slice(0, 2).forEach((art) => {
        const card = document.createElement("div");
        card.className = "card";
        card.innerHTML = `
          <div class="card-title">${escapeHtml(art.title)}</div>
          <a href="${escapeHtml(art.full_url)}" target="_blank" rel="noopener noreferrer">Read full story ↗</a>
        `;
        div.appendChild(card);
      });
    }
    messagesEl.appendChild(div);
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function setChips(items) {
    chipsEl.innerHTML = "";
    (items || []).slice(0, 3).forEach((label) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = label;
      b.addEventListener("click", () => send(label));
      chipsEl.appendChild(b);
    });
  }

  async function send(text) {
    if (isWidgetSending) return;
    const msg = (text || "").trim();
    if (!msg) return;
    isWidgetSending = true;
    input.disabled = true;
    if (sendButtonEl) sendButtonEl.disabled = true;
    if (micBtn) micBtn.disabled = true;
    addMessage("user", msg);
    input.value = "";

    const botDiv = document.createElement("div");
    botDiv.className = "msg bot";
    const textSpan = document.createElement("div");
    botDiv.appendChild(textSpan);
    const cardsWrap = document.createElement("div");
    botDiv.appendChild(cardsWrap);
    messagesEl.appendChild(botDiv);
    messagesEl.scrollTop = messagesEl.scrollHeight;

    let fullReply = "";
    let displayed = "";
    let queue = "";
    let ended = false;
    let pendingArticles = [];
    let finalMeta = null;
    let doneResolver = null;

    const renderCards = (articles) => {
      cardsWrap.innerHTML = "";
      (articles || []).slice(0, 2).forEach((art) => {
        const card = document.createElement("div");
        card.className = "card";
        card.innerHTML = `
          <div class="card-title">${escapeHtml(art.title)}</div>
          <a href="${escapeHtml(art.full_url)}" target="_blank" rel="noopener noreferrer">Read full story ↗</a>
        `;
        cardsWrap.appendChild(card);
      });
    };

    const timer = setInterval(() => {
      if (queue.length > 0) {
        const step = queue.length > 160 ? 8 : 3;
        displayed += queue.slice(0, step);
        queue = queue.slice(step);
        textSpan.textContent = displayed;
        messagesEl.scrollTop = messagesEl.scrollHeight;
      } else if (ended) {
        clearInterval(timer);
        renderCards(pendingArticles);
        messagesEl.scrollTop = messagesEl.scrollHeight;
        if (doneResolver) doneResolver();
      }
    }, 18);

    try {
      const res = await fetch(`${apiBase}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg, history: history.slice(-6), language: "auto", use_llm: true }),
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      const handleBlock = (block) => {
        const lines = block.split("\n");
        let ev = "message";
        const dataLines = [];
        for (const line of lines) {
          if (line.startsWith("event:")) ev = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
        }
        if (!dataLines.length) return;
        const payload = JSON.parse(dataLines.join("\n"));
        if (ev === "start") {
          pendingArticles = payload.articles || [];
        } else if (ev === "delta") {
          const chunk = payload.text || "";
          fullReply += chunk;
          queue += chunk;
        } else if (ev === "done") {
          finalMeta = payload;
          pendingArticles = payload.articles || [];
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replaceAll("\r\n", "\n");
        let idx;
        while ((idx = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, idx).trim();
          buffer = buffer.slice(idx + 2);
          if (block) handleBlock(block);
        }
      }
      if (buffer.trim()) handleBlock(buffer.trim());

      await new Promise((resolve) => {
        doneResolver = resolve;
        ended = true;
      });

      history.push({ role: "user", content: msg }, { role: "assistant", content: fullReply });
      setChips((finalMeta && finalMeta.suggestions) || []);
    } catch (err) {
      clearInterval(timer);
      textSpan.textContent = "Unable to reach Rsamachar chatbot server.";
    } finally {
      isWidgetSending = false;
      input.disabled = false;
      if (sendButtonEl) sendButtonEl.disabled = false;
      if (micBtn) micBtn.disabled = false;
    }
  }

  launcher.addEventListener("click", () => panel.classList.toggle("open"));
  closeBtn.addEventListener("click", () => panel.classList.remove("open"));
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    send(input.value);
  });

  addMessage("bot", "नमस्ते! Rsamachar से जुड़ी कोई भी खबर हिंदी, English या Hinglish में पूछें।");
  setChips(["ब्रेकिंग न्यूज़", "Bihar train news", "Bigg Boss 20 winner"]);
})();
