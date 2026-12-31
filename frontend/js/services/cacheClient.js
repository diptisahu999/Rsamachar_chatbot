/**
 * Lightweight browser-side query history/cache helper for instant UI recalls.
 */
const STORAGE_KEY = "askrsamachar_recent_queries_v1";

export function loadLocalCache() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveLocalCache(entries) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries.slice(-50)));
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export function findExactLocalMatch(query) {
  const normalized = String(query || "").trim().toLowerCase();
  if (!normalized) return null;
  return loadLocalCache().find((entry) => entry.query.trim().toLowerCase() === normalized) || null;
}
