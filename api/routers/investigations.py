
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Path,
    Query,
    Request,
)
from fastapi.responses import PlainTextResponse
from sqlalchemy import func, select

from api import services
from api.deps import get_db, get_resources
from api.schemas import (
    ID_PATTERN,
    MACHINE_ID_PATTERN,
    InvestigationCreate,
    InvestigationListItem,
    InvestigationOut,
    ReportOut,
)
from db.models import Investigation, Machine, Report, Upload

router = APIRouter(tags=["investigations"])
IdPath = Annotated[str, Path(pattern=ID_PATTERN)]


def _inv_out(inv: Investigation) -> dict:
    return {
        "id": inv.id,
        "upload_id": inv.upload_id,
        "machine_id": inv.machine.machine_id if inv.machine else None,
        "row_index": inv.row_index,
        "use_llm": inv.use_llm,
        "status": inv.status,
        "error": inv.error,
        "trace": inv.trace,
        "timings": inv.timings,
        "created_at": inv.created_at,
        "started_at": inv.started_at,
        "finished_at": inv.finished_at,
        "report_id": inv.report.id if inv.report else None,
    }


@router.post(
    "/investigations",
    response_model=InvestigationOut,
    status_code=202,
)
def create_investigation(
    body: InvestigationCreate,
    request: Request,
    background: BackgroundTasks,
    db=Depends(get_db),
    res=Depends(get_resources),
):
    """Queue an investigation. Poll GET /investigations/{id} for its status."""
    up = db.get(Upload, body.upload_id)

    if not up:
        raise HTTPException(404, "Upload not found.")

    if body.row_index is not None and body.row_index >= up.n_rows:
        raise HTTPException(
            422,
            f"row_index must be below {up.n_rows} (0-based).",
        )

    pending = db.scalar(
        select(func.count())
        .select_from(Investigation)
        .where(Investigation.status.in_(["queued", "running"]))
    )

    if pending >= request.app.state.settings.max_pending_investigations:
        raise HTTPException(
            429,
            "Too many investigations are pending. Try again shortly.",
        )

    inv = Investigation(
        upload_id=up.id,
        machine_pk=up.machine_pk,
        row_index=body.row_index,
        use_llm=body.use_llm,
        status="queued",
    )

    db.add(inv)
    db.commit()

    background.add_task(
        services.execute_investigation,
        request.app.state,
        inv.id,
    )

    return _inv_out(inv)


@router.get(
    "/investigations/{investigation_id}",
    response_model=InvestigationOut,
)
def get_investigation(
    investigation_id: IdPath,
    db=Depends(get_db),
):
    inv = db.get(Investigation, investigation_id)

    if not inv:
        raise HTTPException(404, "Investigation not found.")

    return _inv_out(inv)


@router.get(
    "/investigations",
    response_model=list[InvestigationListItem],
)
def list_investigations(
    machine_id: str | None = Query(
        None,
        pattern=MACHINE_ID_PATTERN,
    ),
    status: str | None = Query(
        None,
        pattern="^(queued|running|succeeded|failed)$",
    ),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db=Depends(get_db),
):
    """Historical analyses, newest first."""

    stmt = (
        select(Investigation, Report, Machine.machine_id)
        .outerjoin(
            Report,
            Report.investigation_id == Investigation.id,
        )
        .outerjoin(
            Machine,
            Machine.id == Investigation.machine_pk,
        )
        .order_by(Investigation.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    if machine_id:
        stmt = stmt.where(Machine.machine_id == machine_id)

    if status:
        stmt = stmt.where(Investigation.status == status)

    return [
        {
            "id": inv.id,
            "upload_id": inv.upload_id,
            "machine_id": mid,
            "status": inv.status,
            "created_at": inv.created_at,
            "report_id": report.id if report else None,
            "risk_category": report.risk_category if report else None,
            "risk_score": report.risk_score if report else None,
            "evidence_level": report.evidence_level if report else None,
            "generation_mode": report.generation_mode if report else None,
        }
        for inv, report, mid in db.execute(stmt).all()
    ]


def _report(db, report_id: str) -> Report:
    report = db.get(Report, report_id)

    if not report:
        raise HTTPException(404, "Report not found.")

    return report


@router.get(
    "/reports/{report_id}",
    response_model=ReportOut,
)
def get_report(
    report_id: IdPath,
    db=Depends(get_db),
):
    report = _report(db, report_id)

    return {
        "id": report.id,
        "investigation_id": report.investigation_id,
        "created_at": report.created_at,
        "risk_category": report.risk_category,
        "risk_score": report.risk_score,
        "evidence_level": report.evidence_level,
        "generation_mode": report.generation_mode,
        "n_sources": report.n_sources,
        "report": report.report,
    }


@router.get(
    "/reports/{report_id}/markdown",
    response_class=PlainTextResponse,
)
def get_report_markdown(
    report_id: IdPath,
    db=Depends(get_db),
):
    return PlainTextResponse(
        _report(db, report_id).markdown,
        media_type="text/markdown; charset=utf-8",
    )
