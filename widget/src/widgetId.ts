// The widget_id resolver.
//
// The iframe URL is `/widget/{widget_id}` (path) plus an optional
// `?widget_id=...` query string. We accept either so the loader can
// switch later without breaking the React side.

export function resolveWidgetId(): string | null {
  // Query string takes precedence (explicit > implicit).
  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get("widget_id");
  if (fromQuery) return fromQuery;

  // Fall back to the last non-empty path segment of /widget/<id>.
  const segments = window.location.pathname.split("/").filter(Boolean);
  if (segments.length >= 2 && segments[0] === "widget") {
    return segments[1];
  }
  return null;
}
