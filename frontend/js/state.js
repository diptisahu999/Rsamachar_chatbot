/**
 * Shared client-side session state and recent-search history helpers.
 */
export const state = {
  sessionId: "rsamachar-session-1",
  userId: "desk-editor-1",
  tenantId: "rsamachar-prod",
  history: [],
};

export function addHistoryItem(item) {
  state.history.push(item);
}

export function clearHistory() {
  state.history.length = 0;
}
