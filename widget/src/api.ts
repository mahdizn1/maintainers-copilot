// Tiny HTTP client. All calls hit the FastAPI host that served this
// iframe — the loader builds the iframe src from that host, so a
// relative URL resolves correctly without us hard-coding origins.

export interface WidgetTheme {
  primary_color: string;
  position: string;
}

export interface WidgetPublicConfig {
  widget_id: string;
  theme: WidgetTheme;
  greeting: string;
  enabled_tools: string[];
}

export interface ChatReply {
  response: string;
  tools_used?: string[];
}

const TOKEN_KEY = "mcopilot.jwt";

export function getToken(): string | null {
  try {
    return window.localStorage.getItem(TOKEN_KEY);
  } catch {
    // Some iframes have storage access denied (e.g. Safari ITP). The
    // user just has to log in again per session — not catastrophic.
    return null;
  }
}

export function setToken(token: string): void {
  try {
    window.localStorage.setItem(TOKEN_KEY, token);
  } catch {
    /* no-op — see getToken */
  }
}

export function clearToken(): void {
  try {
    window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* no-op */
  }
}

async function jsonFetch<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init.headers || {}),
    },
  });
  if (!res.ok) {
    // Surface the backend's curated public_message when available
    // (the FastAPI handler always returns { error: { message } }).
    let message = `Request failed: ${res.status}`;
    try {
      const body = await res.json();
      message = body?.error?.message ?? message;
    } catch {
      /* response wasn't JSON — keep the generic message */
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function fetchWidgetConfig(
  widgetId: string,
): Promise<WidgetPublicConfig> {
  return jsonFetch<WidgetPublicConfig>(
    `/api/widgets/${encodeURIComponent(widgetId)}`,
  );
}

export async function login(
  email: string,
  password: string,
): Promise<string> {
  const body = await jsonFetch<{ access_token: string }>("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
  return body.access_token;
}

export async function sendChat(
  token: string,
  conversationId: string,
  message: string,
): Promise<ChatReply> {
  return jsonFetch<ChatReply>("/api/chat/", {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
    body: JSON.stringify({ conversation_id: conversationId, message }),
  });
}
