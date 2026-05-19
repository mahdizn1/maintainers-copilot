#!/usr/bin/env python
"""End-to-end smoke test against a running docker-compose stack.

What it does:
  1. Register a dedicated smoke user (tolerates "already exists").
  2. Log in to obtain a short-lived JWT.
  3. Open a fresh conversation with a greeting.
  4. Send a follow-up asking the agent to remember a fact.
  5. Verify a 2xx + valid JSON response at every step.

How to run (from the repo root, with the stack already up):
  ```
  .venv/bin/python scripts/smoke_test.py
  ```

Override the base URL via env var if you're not on localhost:8000:
  ```
  COPILOT_URL=http://staging.internal:8000 .venv/bin/python scripts/smoke_test.py
  ```

Exit code is 0 on full success, non-zero on the first failed step. The
script prints what it sent and what it got at each step so the failure
mode is obvious from the terminal output.
"""
from __future__ import annotations

import os
import sys
import uuid
from typing import Any

import httpx


BASE_URL: str = os.getenv("COPILOT_URL", "http://localhost:8000")
EMAIL: str = os.getenv("COPILOT_SMOKE_EMAIL", "smoke@example.com")
PASSWORD: str = os.getenv("COPILOT_SMOKE_PASSWORD", "smoke-test-password-1234")
TIMEOUT_SECONDS: float = 60.0


def _expect_json(label: str, response: httpx.Response) -> dict[str, Any]:
    """Print + validate one HTTP step. Raises on non-2xx or non-JSON body."""
    print(f"--> {label}")
    print(f"    status: {response.status_code}")
    if response.status_code >= 400:
        # Show the body so the failure is debuggable from terminal output.
        print(f"    body  : {response.text[:300]}")
        response.raise_for_status()
    try:
        body = response.json()
    except ValueError as exc:
        raise AssertionError(
            f"{label}: response body was not valid JSON: {response.text[:200]}"
        ) from exc
    return body


def main() -> int:
    print(f"smoke target: {BASE_URL}")
    print(f"smoke user  : {EMAIL}")
    conversation_id = f"smoke-{uuid.uuid4()}"
    print(f"conversation: {conversation_id}\n")

    with httpx.Client(base_url=BASE_URL, timeout=TIMEOUT_SECONDS) as client:
        # ---- 1. Register (tolerate "email already registered") ----
        register_resp = client.post(
            "/auth/register", json={"email": EMAIL, "password": PASSWORD}
        )
        if register_resp.status_code == 201:
            _expect_json("register (new user)", register_resp)
        elif register_resp.status_code == 422:
            print("--> register: user already exists (422) — continuing")
        else:
            # Any other status is a failure we want to surface.
            _expect_json("register", register_resp)

        # ---- 2. Login ----
        login_body = _expect_json(
            "login",
            client.post(
                "/auth/login", json={"email": EMAIL, "password": PASSWORD}
            ),
        )
        assert "access_token" in login_body, "login response missing access_token"
        assert "expires_in" in login_body, "login response missing expires_in"
        token: str = login_body["access_token"]
        print(f"    token length: {len(token)} (expires in {login_body['expires_in']}s)")
        auth_header = {"Authorization": f"Bearer {token}"}

        # ---- 3. Greeting — initializes the conversation_id ----
        greet_body = _expect_json(
            "chat (greeting)",
            client.post(
                "/api/chat/",
                headers=auth_header,
                json={
                    "conversation_id": conversation_id,
                    "message": "Hi! Reply briefly in one sentence.",
                },
            ),
        )
        assert "response" in greet_body, "chat response missing 'response' key"
        print(f"    reply : {greet_body['response'][:120]!r}")

        # ---- 4. Ask the agent to remember a fact ----
        remember_body = _expect_json(
            "chat (remember favorite language)",
            client.post(
                "/api/chat/",
                headers=auth_header,
                json={
                    "conversation_id": conversation_id,
                    "message": "Remember that my favorite language is Python.",
                },
            ),
        )
        assert "response" in remember_body, "chat response missing 'response' key"
        print(f"    reply : {remember_body['response'][:120]!r}")

    print("\nall steps passed")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (httpx.HTTPError, AssertionError) as exc:
        print(f"\nsmoke test FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
