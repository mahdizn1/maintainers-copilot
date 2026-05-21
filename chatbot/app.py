"""Streamlit internal admin / chat UI for Maintainer's Copilot.

This is a *client* of the FastAPI service. It talks over HTTP only — it
must not import `app.*`, must not touch the DB, and must not read
secrets beyond the API base URL. Three views: Chat Test, Widget Config,
Memory Inspector.
"""
from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import streamlit as st


API_BASE_URL = os.environ.get("COPILOT_API_URL", "http://localhost:8000").rstrip("/")
HTTP_TIMEOUT = httpx.Timeout(30.0, connect=5.0)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _auth_headers() -> dict[str, str]:
    token = st.session_state.get("access_token")
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def api_post(
    path: str,
    json: dict[str, Any] | None = None,
    *,
    authed: bool = True,
) -> httpx.Response | None:
    url = f"{API_BASE_URL}{path}"
    headers = _auth_headers() if authed else {}
    try:
        return httpx.post(url, json=json, headers=headers, timeout=HTTP_TIMEOUT)
    except httpx.ConnectError:
        st.error(f"Could not reach the Copilot API at {API_BASE_URL}. Is it running?")
    except httpx.HTTPError as exc:
        st.error(f"HTTP error talking to {url}: {exc}")
    return None


def api_get(path: str) -> httpx.Response | None:
    url = f"{API_BASE_URL}{path}"
    try:
        return httpx.get(url, headers=_auth_headers(), timeout=HTTP_TIMEOUT)
    except httpx.ConnectError:
        st.error(f"Could not reach the Copilot API at {API_BASE_URL}. Is it running?")
    except httpx.HTTPError as exc:
        st.error(f"HTTP error talking to {url}: {exc}")
    return None


def _extract_error_message(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
    except ValueError:
        return resp.text or f"HTTP {resp.status_code}"
    if isinstance(payload, dict):
        for key in ("public_message", "detail", "message", "error"):
            val = payload.get(key)
            if isinstance(val, str) and val:
                return val
    return f"HTTP {resp.status_code}"


# ---------------------------------------------------------------------------
# Session bootstrap & auth
# ---------------------------------------------------------------------------

def _init_session_state() -> None:
    st.session_state.setdefault("access_token", None)
    st.session_state.setdefault("user_email", None)
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("conversation_id", None)
    st.session_state.setdefault("active_view", "💬 Chat Test")


def render_login() -> None:
    st.title("Maintainer's Copilot")
    st.caption("Internal admin console — sign in to continue.")

    with st.form("login_form", clear_on_submit=False):
        email = st.text_input("Email", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", type="primary")

    if not submitted:
        return
    if not email or not password:
        st.warning("Email and password are required.")
        return

    resp = api_post("/auth/login", json={"email": email, "password": password}, authed=False)
    if resp is None:
        return
    if resp.status_code >= 400:
        st.error(f"Sign-in failed: {_extract_error_message(resp)}")
        return

    data = resp.json()
    token = data.get("access_token")
    if not token:
        st.error("Login response missing `access_token`.")
        return

    st.session_state["access_token"] = token
    st.session_state["user_email"] = email
    st.rerun()


def logout() -> None:
    st.session_state["access_token"] = None
    st.session_state["user_email"] = None
    st.session_state["chat_messages"] = []
    st.session_state["conversation_id"] = None
    st.rerun()


# ---------------------------------------------------------------------------
# View: Chat Test
# ---------------------------------------------------------------------------

def view_chat() -> None:
    st.header("💬 Chat Test")
    st.caption(
        "Drives the ReAct agent through `/api/chat`. Tool calls (RAG, memory, "
        "classifier) appear under each assistant reply."
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.session_state["conversation_id"]:
            st.code(f"conversation_id: {st.session_state['conversation_id']}", language="text")
        else:
            st.info("No active conversation — a new ID will be minted on your first message.")
    with col2:
        if st.button("New conversation", use_container_width=True):
            st.session_state["chat_messages"] = []
            st.session_state["conversation_id"] = None
            st.rerun()

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            tools = msg.get("tools_used") or []
            if tools:
                st.caption("🛠  tools used: " + "  ·  ".join(f"`{t}`" for t in tools))

    user_input = st.chat_input("Ask the Copilot something…")
    if not user_input:
        return

    if st.session_state["conversation_id"] is None:
        st.session_state["conversation_id"] = str(uuid.uuid4())

    st.session_state["chat_messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            resp = api_post(
                "/api/chat/",
                json={
                    "conversation_id": st.session_state["conversation_id"],
                    "message": user_input,
                },
            )
        if resp is None:
            return
        if resp.status_code == 401:
            st.error("Session expired. Please sign in again.")
            logout()
            return
        if resp.status_code >= 400:
            st.error(_extract_error_message(resp))
            return

        data = resp.json()
        reply = data.get("reply") or data.get("response") or "(empty reply)"
        tools_used = data.get("tools_used") or []
        returned_cid = data.get("conversation_id")
        if returned_cid:
            st.session_state["conversation_id"] = returned_cid

        st.markdown(reply)
        if tools_used:
            st.caption("🛠  tools used: " + "  ·  ".join(f"`{t}`" for t in tools_used))

    st.session_state["chat_messages"].append(
        {"role": "assistant", "content": reply, "tools_used": tools_used}
    )


# ---------------------------------------------------------------------------
# View: Widget Config
# ---------------------------------------------------------------------------

def _render_snippet(widget_id: str) -> str:
    return (
        f'<script src="{API_BASE_URL}/widget.js" '
        f'data-widget-id="{widget_id}"></script>'
    )


def view_widget_config() -> None:
    st.header("⚙️ Widget Config")
    st.caption("Generate embeddable chat widgets for your docs site.")

    with st.form("widget_form", clear_on_submit=True):
        st.subheader("New widget")
        origins_raw = st.text_input(
            "Allowed origins (comma-separated)",
            placeholder="https://docs.example.com, https://example.com",
        )
        primary_color = st.color_picker("Primary color", value="#00ADB5")
        greeting = st.text_input(
            "Greeting", value="Hi! How can I help you with the docs?"
        )
        enabled_tools = st.multiselect(
            "Enabled tools",
            options=["rag", "write_memory", "classifier", "ner"],
            default=["rag"],
        )
        submitted = st.form_submit_button("Create widget", type="primary")

    if submitted:
        origins = [o.strip() for o in origins_raw.split(",") if o.strip()]
        if not origins:
            st.warning("At least one allowed origin is required.")
        else:
            payload = {
                "allowed_origins": origins,
                "theme": {"primary_color": primary_color},
                "greeting": greeting,
                "enabled_tools": enabled_tools,
            }
            resp = api_post("/api/widgets", json=payload)
            if resp is not None:
                if resp.status_code >= 400:
                    st.error(_extract_error_message(resp))
                else:
                    st.success("Widget created.")

    st.divider()
    st.subheader("Existing widgets")

    resp = api_get("/api/widgets")
    if resp is None:
        return
    if resp.status_code == 401:
        st.error("Session expired. Please sign in again.")
        logout()
        return
    if resp.status_code >= 400:
        st.error(_extract_error_message(resp))
        return

    widgets = resp.json()
    if not isinstance(widgets, list) or not widgets:
        st.info("No widgets configured yet.")
        return

    for w in widgets:
        widget_id = w.get("id") or w.get("widget_id") or "(unknown)"
        label = w.get("greeting") or str(widget_id)
        with st.expander(f"🔗 {label}  —  `{widget_id}`"):
            st.json(w)
            st.markdown("**Embed snippet**")
            st.code(_render_snippet(str(widget_id)), language="html")


# ---------------------------------------------------------------------------
# View: Memory Inspector
# ---------------------------------------------------------------------------

def view_memory() -> None:
    st.header("🧠 Memory Inspector")
    st.caption("Long-term semantic memories the Copilot has saved about you.")

    resp = api_get("/api/memory")
    if resp is None:
        return
    if resp.status_code == 401:
        st.error("Session expired. Please sign in again.")
        logout()
        return
    if resp.status_code >= 400:
        st.error(_extract_error_message(resp))
        return

    memories = resp.json()
    if not isinstance(memories, list) or not memories:
        st.info("No memories saved yet — chat with the Copilot and it will start learning.")
        return

    tab_table, tab_cards = st.tabs(["Table", "Cards"])
    with tab_table:
        st.dataframe(memories, use_container_width=True)
    with tab_cards:
        for m in memories:
            mtype = m.get("memory_type", "semantic")
            content = m.get("content", "")
            created = m.get("created_at", "")
            mid = m.get("id", "")
            st.markdown(
                f"**`{mtype}`** &nbsp; · &nbsp; *{created}*\n\n"
                f"{content}\n\n"
                f"<sub>id: `{mid}`</sub>",
                unsafe_allow_html=True,
            )
            st.divider()


# ---------------------------------------------------------------------------
# Shell
# ---------------------------------------------------------------------------

VIEWS = {
    "💬 Chat Test": view_chat,
    "⚙️ Widget Config": view_widget_config,
    "🧠 Memory Inspector": view_memory,
}


def render_app() -> None:
    with st.sidebar:
        st.markdown("### Maintainer's Copilot")
        st.caption(f"Signed in as `{st.session_state['user_email']}`")
        choice = st.radio("View", list(VIEWS.keys()), key="active_view")
        st.divider()
        st.caption(f"API: `{API_BASE_URL}`")
        if st.button("Logout", use_container_width=True):
            logout()

    VIEWS[choice]()


def main() -> None:
    st.set_page_config(
        page_title="Maintainer's Copilot — Admin",
        page_icon="🧭",
        layout="wide",
    )
    _init_session_state()

    if not st.session_state["access_token"]:
        render_login()
    else:
        render_app()


main()
