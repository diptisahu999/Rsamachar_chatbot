/**
 * Renders the bottom prompt composer with language selector, submit handling,
 * and optional Web Speech voice input.
 */

export function renderComposer(container, onSubmit, { placeholder = "Ask anything about RSamachar..." } = {}) {
  if (!container) return { getLanguage: () => "auto" };

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

  container.innerHTML = `
    <form class="composer-form" id="composer-form">
      <select id="composer-lang" class="lang-select" aria-label="Reply language" title="Reply language">
        <option value="auto" selected>Auto</option>
        <option value="hi">हिंदी</option>
        <option value="hinglish">Hinglish</option>
        <option value="en">English</option>
      </select>
      <input
        type="text"
        id="composer-input"
        class="composer-input"
        placeholder="${placeholder}"
        autocomplete="off"
        required
      />
      ${
        SpeechRecognition
          ? `<button type="button" id="voice-btn" class="voice-btn" title="Voice input" aria-label="Voice input">🎙</button>`
          : ""
      }
      <button type="submit" id="composer-submit" class="composer-submit">Ask</button>
    </form>
    <p class="composer-disclaimer">
      Responses are AI-generated from RSamachar APIs, pgvector RAG, and web search. Verify critical facts.
    </p>
  `;

  const form = container.querySelector("#composer-form");
  const input = container.querySelector("#composer-input");
  const langSelect = container.querySelector("#composer-lang");
  const voiceBtn = container.querySelector("#voice-btn");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = input.value.trim();
    if (!query) return;
    input.value = "";
    input.disabled = true;
    try {
      await onSubmit?.(query, { language: langSelect.value });
    } finally {
      input.disabled = false;
      input.focus();
    }
  });

  if (voiceBtn && SpeechRecognition) {
    const recognition = new SpeechRecognition();
    recognition.interimResults = false;

    voiceBtn.addEventListener("click", () => {
      recognition.lang = langSelect.value === "en" ? "en-IN" : "hi-IN";
      voiceBtn.classList.add("is-listening");
      recognition.start();
    });

    recognition.addEventListener("result", (event) => {
      const transcript = event.results?.[0]?.[0]?.transcript || "";
      if (transcript) {
        input.value = transcript;
        input.focus();
      }
    });

    recognition.addEventListener("end", () => voiceBtn.classList.remove("is-listening"));
    recognition.addEventListener("error", () => voiceBtn.classList.remove("is-listening"));
  }

  return {
    getLanguage: () => langSelect?.value || "auto",
  };
}
