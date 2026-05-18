"""Widget configuration HTTP endpoints (admin surface)."""
from fastapi import APIRouter

router = APIRouter(prefix="/widget", tags=["widget"])
