import { useCallback, useEffect, useState } from "react";
import {
  WidgetPublicConfig,
  clearToken,
  fetchWidgetConfig,
  getToken,
  setToken,
} from "./api";
import { Chat } from "./components/Chat";
import { Login } from "./components/Login";
import { postResize } from "./postMessage";
import { resolveWidgetId } from "./widgetId";

type LoadState =
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "ready"; config: WidgetPublicConfig };

export function App() {
  const [loadState, setLoadState] = useState<LoadState>({ kind: "loading" });
  const [token, setTokenState] = useState<string | null>(getToken());
  const [expanded, setExpanded] = useState(false);

  // Boot: fetch config from the backend keyed by the URL.
  useEffect(() => {
    const widgetId = resolveWidgetId();
    if (!widgetId) {
      setLoadState({
        kind: "error",
        message: "Missing widget_id in URL.",
      });
      return;
    }
    fetchWidgetConfig(widgetId)
      .then((config) => setLoadState({ kind: "ready", config }))
      .catch((err: unknown) =>
        setLoadState({
          kind: "error",
          message: err instanceof Error ? err.message : "Failed to load.",
        }),
      );
  }, []);

  // Apply primary color as a CSS variable so deep children pick it up
  // without prop-drilling.
  useEffect(() => {
    if (loadState.kind === "ready") {
      document.documentElement.style.setProperty(
        "--mcopilot-primary",
        loadState.config.theme.primary_color,
      );
    }
  }, [loadState]);

  // Tell the parent to resize the iframe whenever the open state flips.
  useEffect(() => {
    postResize(expanded);
  }, [expanded]);

  const onLoggedIn = useCallback((newToken: string) => {
    setToken(newToken);
    setTokenState(newToken);
  }, []);

  const onSignOut = useCallback(() => {
    clearToken();
    setTokenState(null);
  }, []);

  if (loadState.kind === "loading") {
    return (
      <div className="mcopilot-root mcopilot-bubble-collapsed">
        <div className="mcopilot-spinner" />
      </div>
    );
  }

  if (loadState.kind === "error") {
    return (
      <div className="mcopilot-root mcopilot-bubble-collapsed">
        <div className="mcopilot-error">⚠ {loadState.message}</div>
      </div>
    );
  }

  const { theme, greeting } = loadState.config;
  const primary = theme.primary_color;

  // Collapsed: a clickable bubble. The host page's iframe is sized
  // down by the loader when expanded=false.
  if (!expanded) {
    return (
      <div className="mcopilot-root">
        <button
          type="button"
          className="mcopilot-trigger"
          style={{ backgroundColor: primary }}
          onClick={() => setExpanded(true)}
          aria-label="Open chat"
        >
          💬
        </button>
      </div>
    );
  }

  return (
    <div className="mcopilot-root mcopilot-panel">
      <header className="mcopilot-header" style={{ backgroundColor: primary }}>
        <span>Maintainer's Copilot</span>
        <div className="mcopilot-header-actions">
          {token && (
            <button
              type="button"
              className="mcopilot-iconbtn"
              onClick={onSignOut}
              aria-label="Sign out"
              title="Sign out"
            >
              ⎋
            </button>
          )}
          <button
            type="button"
            className="mcopilot-iconbtn"
            onClick={() => setExpanded(false)}
            aria-label="Close chat"
          >
            ✕
          </button>
        </div>
      </header>
      <div className="mcopilot-body">
        {token ? (
          <Chat
            token={token}
            greeting={greeting}
            primaryColor={primary}
            onSignOut={onSignOut}
          />
        ) : (
          <Login primaryColor={primary} onLoggedIn={onLoggedIn} />
        )}
      </div>
    </div>
  );
}
