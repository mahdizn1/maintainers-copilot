"""Streamlit internal admin / chat UI.

Talks to the FastAPI service over HTTP — never imports `app.*` directly,
so it can run as its own container.
"""
import streamlit as st

st.set_page_config(page_title="Maintainer's Copilot — Admin", layout="wide")
st.title("Maintainer's Copilot")
st.caption("Internal admin & chat UI — Day 1 scaffold")
