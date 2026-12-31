import { CONFIG } from "./config.js";
import { state, addHistoryItem } from "./state.js";
import { TRENDING_STORIES } from "./data/trendingStories.js";
import { streamAgentQuery } from "./services/sseClient.js";
import { renderSidebar } from "./ui/sidebar.js";
import { renderStoryTabs, renderBriefCard } from "./ui/storyTabs.js";
import { renderComposer } from "./ui/composer.js";
import { renderStreamView } from "./ui/streamView.js";
import { renderInspectorDrawer } from "./ui/inspectorDrawer.js";

const chatHistory = [];
let composerApi = { getLanguage: () => "auto" };

async function handleQuerySubmit(query, opts = {}) {
  const language = opts.language || composerApi.getLanguage() || "auto";
  const streamApi = renderStreamView(document.getElementById("stream-output-section"), query, {
    onSuggestionClick: (nextQuery) => handleQuerySubmit(nextQuery, { language }),
  });
  let answer = "";

  await streamAgentQuery({
    url: `${CONFIG.apiBaseUrl}${CONFIG.streamEndpoint}`,
    headers: CONFIG.defaultHeaders,
    payload: {
      query,
      session_id: state.sessionId,
      language,
      history: chatHistory.slice(-10),
    },
    onStatus: (s) => streamApi.pushStatus(s.message || "Routing..."),
    onToken: (tok) => {
      answer += tok;
      streamApi.appendToken(tok);
    },
    onMeta: (meta) => streamApi.setMeta(meta),
    onDone: () => {
      if (answer.trim()) {
        chatHistory.push({ role: "user", content: query });
        chatHistory.push({ role: "assistant", content: answer });
      }
      addHistoryItem({ query, answer, ts: Date.now() });
      streamApi.finish();
    },
    onError: (e) => streamApi.setError(e.message),
    fallbackMock: async ({ onStatus, onToken, onMeta, onDone }) => {
      onStatus({ message: "Offline mock: backend unreachable" });
      for (const word of `Brief for "${query}": backend could not be reached.`.split(" ")) {
        await new Promise((r) => setTimeout(r, 35));
        onToken(word + " ");
      }
      onMeta?.({ mode: "offline-mock", detected_language: "en", sources_executed: [] });
      onDone({});
    },
  });
}

function init() {
  renderSidebar(document.getElementById("sidebar-rail"), {
    onToggleDrawer: () => document.getElementById("inspector-drawer").classList.toggle("open"),
  });
  renderStoryTabs(document.getElementById("story-tabs-section"), TRENDING_STORIES, (story) => {
    renderBriefCard(document.getElementById("brief-card-section"), story, handleQuerySubmit);
  });
  renderBriefCard(document.getElementById("brief-card-section"), TRENDING_STORIES[0], handleQuerySubmit);
  composerApi = renderComposer(document.getElementById("composer-bar"), handleQuerySubmit);
  renderInspectorDrawer(document.getElementById("inspector-drawer"), CONFIG);
}

init();
