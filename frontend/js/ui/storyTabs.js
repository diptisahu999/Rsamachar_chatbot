/**
 * Renders trending RSamachar story tabs and the featured brief card with follow-up prompts.
 */

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function renderStoryTabs(container, stories = [], onSelectStory) {
  if (!container) return;

  container.innerHTML = `
    <div class="story-tabs-bar" role="tablist" aria-label="Trending RSamachar topics">
      ${stories
        .map(
          (story, i) => `
            <button
              type="button"
              role="tab"
              class="story-tab ${i === 0 ? "is-active" : ""}"
              aria-selected="${i === 0}"
              data-story-id="${escapeHtml(story.id)}"
            >
              ${escapeHtml(story.tabLabel || story.title)}
            </button>
          `
        )
        .join("")}
    </div>
  `;

  const buttons = Array.from(container.querySelectorAll(".story-tab"));
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      const selected = stories.find((s) => s.id === btn.dataset.storyId);
      if (selected) onSelectStory?.(selected);
    });
  });
}

export function renderBriefCard(container, story, onAskPrompt) {
  if (!container || !story) return;

  const prompts = Array.isArray(story.prompts) ? story.prompts : [];

  container.innerHTML = `
    <article class="brief-card">
      <div class="brief-media">
        ${
          story.imageUrl
            ? `<img src="${escapeHtml(story.imageUrl)}" alt="${escapeHtml(story.title)}" loading="lazy" />`
            : `<div class="brief-media-placeholder">${escapeHtml(story.category || "RSAMACHAR")}</div>`
        }
      </div>
      <div class="brief-body">
        <p class="brief-kicker">IN BRIEF · ${escapeHtml(story.sourceTier || "API + RAG")}</p>
        <h2 class="brief-title">${escapeHtml(story.title)}</h2>
        <p class="brief-summary">${escapeHtml(story.summary)}</p>
        <p class="brief-kicker">TRY ASKING</p>
        <div class="brief-prompts">
          ${prompts
            .map(
              (prompt) => `
                <button type="button" class="prompt-chip" data-prompt="${escapeHtml(prompt)}">
                  ✦ ${escapeHtml(prompt)}
                </button>
              `
            )
            .join("")}
        </div>
      </div>
    </article>
  `;

  container.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => onAskPrompt?.(chip.dataset.prompt));
  });
}
