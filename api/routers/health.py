from fastapi import APIRouter, Request
from sqlalchemy import text

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request):
    """Unauthenticated liveness check. Exposes no versions, paths or data."""
    try:
        with request.app.state.session_factory() as db:
            db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    model_ok = request.app.state.resources is not None

    return {
        "status": "ok" if db_ok and model_ok else "degraded",
        "database": db_ok,
        "model_loaded": model_ok,
    }