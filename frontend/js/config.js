const isProdFrontend = window.location.hostname === "rsamacharagent.frontend.techvizor.in";

export const CONFIG = {
  apiBaseUrl: isProdFrontend
    ? "https://rsamacharagent.backend.techvizor.in"
    : `http://${window.location.hostname}:8000`,
  streamEndpoint: "/api/v1/chat/stream",
  articlesEndpoint: "/api/v1/articles",
  categoriesEndpoint: "/api/v1/categories",
  refreshEndpoint: "/api/v1/refresh",
  defaultHeaders: {
    "Content-Type": "application/json",
    "X-User-Id": "desk-editor-1",
    "X-Tenant-Id": "rsamachar-prod",
  },
  enableMockFallback: false,
};
