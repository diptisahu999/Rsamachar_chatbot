/**
 * Renders the collapsible right-hand inspector showing the 9-node LangGraph pipeline,
 * active API/tenant config, and Phase 2 pgvector + MCP-hold status.
 */

const GRAPH_NODES = [
  "query_analyzer",
  "source_router",
  "api_executor",
  "database_retriever",
  "rag_retriever",
  "web_search",
  "evidence_evaluator",
  "fallback_router",
  "response_generator",
];

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function renderInspectorDrawer(container, config = {}) {
  if (!container) return;

  container.innerHTML = `
    <div class="drawer-header">
      <h3>Agent Pipeline Inspector</h3>
      <button type="button" id="drawer-close-btn" aria-label="Close inspector">✕</button>
    </div>

    <div class="drawer-section">
      <h4>Connection</h4>
      <dl class="meta-grid">
        <dt>Backend</dt><dd>${escapeHtml(config.apiBaseUrl || "http://localhost:8000")}</dd>
        <dt>Stream</dt><dd>${escapeHtml(config.streamEndpoint || "/api/v1/chat/stream")}</dd>
        <dt>MCP</dt><dd>On hold (blank placeholders)</dd>
      </dl>
    </div>

    <div class="drawer-section">
      <h4>LangGraph Nodes (9)</h4>
      <ol class="node-list">
        ${GRAPH_NODES.map((node) => `<li class="node-pill">${escapeHtml(node)}</li>`).join("")}
      </ol>
    </div>

    <div class="drawer-section">
      <h4>Retrieval Order</h4>
      <p class="drawer-note">
        Semantic cache check → Query analysis → Parallel/conditional API, DB, RAG (pgvector),
        and Tavily fallback → Evidence grading → Grounded citations.
      </p>
    </div>
  `;

  container.querySelector("#drawer-close-btn")?.addEventListener("click", () => {
    container.classList.remove("open");
    container.setAttribute("aria-hidden", "true");
  });
}
