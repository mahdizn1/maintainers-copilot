"""Authentication HTTP endpoints (login, token refresh, etc.)."""
from fastapi import APIRouter

router = APIRouter(prefix="/auth", tags=["auth"])
