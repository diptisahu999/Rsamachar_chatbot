/**
 * Renders the left navigation rail (New session, History popover, Inspector toggle, Login modal).
 */
import { state, clearHistory } from "../state.js";

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function renderSidebar(container, { onNewSession, onSelectHistory, onToggleDrawer } = {}) {
  if (!container) return;

  container.innerHTML = `
    <nav class="rail-nav" aria-label="Primary workspace navigation">
      <div class="rail-brand">
        <img src="./assets/rsamachar-mark.svg" alt="askRSamachar" class="rail-logo" />
      </div>

      <button type="button" class="rail-btn" id="rail-new-btn" title="New conversation">
        <span class="rail-icon" aria-hidden="true">+</span>
        <span class="rail-label">New</span>
      </button>

      <button type="button" class="rail-btn" id="rail-history-btn" title="Recent searches & cache">
        <span class="rail-icon" aria-hidden="true">◷</span>
        <span class="rail-label">History</span>
      </button>

      <button type="button" class="rail-btn" id="rail-inspector-btn" title="LangGraph & API Inspector">
        <span class="rail-icon" aria-hidden="true">◈</span>
        <span class="rail-label">Graph</span>
      </button>

      <div class="rail-spacer"></div>

      <button type="button" class="rail-btn" id="rail-login-btn" title="Editor / Tenant context">
        <span class="rail-icon" aria-hidden="true">◉</span>
        <span class="rail-label">Login</span>
      </button>
    </nav>

    <div class="rail-popover" id="history-popover" hidden>
      <div class="popover-header">
        <strong>Recent Searches</strong>
        <button type="button" class="link-btn" id="clear-history-btn">Clear</button>
      </div>
      <ul class="history-list" id="history-list"></ul>
    </div>

    <dialog class="auth-dialog" id="auth-dialog">
      <form method="dialog" class="auth-form" id="auth-form">
        <h3>Tenant &amp; Editor Context</h3>
        <label>
          User ID
          <input type="text" name="userId" id="auth-user-id" required />
        </label>
        <label>
          Tenant ID
          <input type="text" name="tenantId" id="auth-tenant-id" required />
        </label>
        <menu class="dialog-actions">
          <button type="button" id="auth-cancel-btn">Cancel</button>
          <button type="submit">Save</button>
        </menu>
      </form>
    </dialog>
  `;

  const popover = container.querySelector("#history-popover");
  const historyList = container.querySelector("#history-list");
  const dialog = container.querySelector("#auth-dialog");

  function refreshHistoryList() {
    const items = state.history || [];
    if (!items.length) {
      historyList.innerHTML = `<li class="history-empty">No queries in this session yet.</li>`;
      return;
    }
    historyList.innerHTML = items
      .slice()
      .reverse()
      .map(
        (item, idx) => `
          <li>
            <button type="button" class="history-item-btn" data-index="${idx}">
              <span class="history-q">${escapeHtml(item.query)}</span>
            </button>
          </li>
        `
      )
      .join("");

    historyList.querySelectorAll(".history-item-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const reversed = (state.history || []).slice().reverse();
        const chosen = reversed[Number(btn.dataset.index)];
        popover.hidden = true;
        if (chosen) onSelectHistory?.(chosen);
      });
    });
  }

  container.querySelector("#rail-new-btn")?.addEventListener("click", () => {
    popover.hidden = true;
    onNewSession?.();
  });

  container.querySelector("#rail-history-btn")?.addEventListener("click", () => {
    refreshHistoryList();
    popover.hidden = !popover.hidden;
  });

  container.querySelector("#clear-history-btn")?.addEventListener("click", () => {
    clearHistory();
    refreshHistoryList();
  });

  container.querySelector("#rail-inspector-btn")?.addEventListener("click", () => {
    popover.hidden = true;
    onToggleDrawer?.();
  });

  container.querySelector("#rail-login-btn")?.addEventListener("click", () => {
    container.querySelector("#auth-user-id").value = state.userId || "desk-editor-1";
    container.querySelector("#auth-tenant-id").value = state.tenantId || "rsamachar-prod";
    dialog.showModal();
  });

  container.querySelector("#auth-cancel-btn")?.addEventListener("click", () => dialog.close());

  container.querySelector("#auth-form")?.addEventListener("submit", (e) => {
    e.preventDefault();
    state.userId = container.querySelector("#auth-user-id").value.trim() || "desk-editor-1";
    state.tenantId = container.querySelector("#auth-tenant-id").value.trim() || "rsamachar-prod";
    dialog.close();
  });
}
