
import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select

from api.deps import get_db, get_resources
from api.schemas import DocumentOut
from db.models import Document

router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger("machinemind.api")


@router.get("", response_model=list[DocumentOut])
def list_documents(db=Depends(get_db)):
    return db.scalars(
        select(Document).order_by(Document.doc_id)
    ).all()



@router.get("/search")
def search_documents(
    q: str = Query(..., min_length=2, max_length=300),
    machine_type: str | None = Query(
        None,
        pattern="^(machining|general)$",
    ),
    k: int = Query(4, ge=1, le=10),
    res=Depends(get_resources),
):
    try:
        r = res.retriever.retrieve(
            q,
            top_k=k,
            machine_type=machine_type,
        )
    except Exception:
        logger.exception("document search failed")
        raise HTTPException(
            503,
            "The document index is unavailable. Run scripts/build_index.py.",
        ) from None

    return {
        "query": r["query"],
        "results": r["results"],
        "best_similarity": r["best_similarity"],
        "sufficient": r["sufficient"],
    }
