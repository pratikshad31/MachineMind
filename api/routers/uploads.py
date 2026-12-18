
import re
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import Response
from sqlalchemy import select

from api import services
from api.deps import get_db, get_resources
from api.schemas import (
    ID_PATTERN,
    MACHINE_ID_PATTERN,
    UploadOut,
    ValidationOut,
)
from db.models import PredictionResult, Upload
from machinemind.tools import validate_sensor_frame
from machinemind.tools.csv_io import parse_csv_bytes, sanitize_frame

router = APIRouter(tags=["uploads"])
IdPath = Annotated[str, Path(pattern=ID_PATTERN)]


def read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    buf = bytearray()

    while chunk := upload.file.read(65536):
        buf += chunk
        if len(buf) > max_bytes:
            raise HTTPException(
                413,
                f"File too large (limit {max_bytes // (1024 * 1024)} MB).",
            )

    return bytes(buf)


def _check_upload_args(
    file: UploadFile,
    machine_id: str | None,
) -> None:
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(415, "Only .csv files are accepted.")

    if machine_id is not None and not re.match(
        MACHINE_ID_PATTERN, machine_id
    ):
        raise HTTPException(
            422,
            "machine_id must be 1-64 characters: letters, digits, space, _ . -",
        )


def _upload_out(up: Upload) -> dict:
    return {
        "id": up.id,
        "machine_id": up.machine.machine_id if up.machine else None,
        "filename": up.original_filename,
        "size_bytes": up.size_bytes,
        "sha256": up.sha256,
        "n_rows": up.n_rows,
        "warnings": up.warnings or [],
        "created_at": up.created_at,
    }


def _get_upload(db, upload_id: str) -> Upload:
    up = db.get(Upload, upload_id)

    if not up:
        raise HTTPException(404, "Upload not found.")

    return up


@router.post("/validate", response_model=ValidationOut)
def validate_only(
    request: Request,
    file: UploadFile = File(...),
):
    """Check a file without storing it."""
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(415, "Only .csv files are accepted.")

    data = read_limited(
        file,
        request.app.state.settings.max_upload_mb * 1024 * 1024,
    )

    try:
        v = validate_sensor_frame(parse_csv_bytes(data))
    except ValueError as exc:
        return ValidationOut(ok=False, errors=[str(exc)])

    return ValidationOut(
        ok=v.ok,
        n_rows=len(v.clean) if v.ok else None,
        errors=v.errors,
        warnings=v.warnings,
    )


@router.post("/uploads", response_model=UploadOut, status_code=201)
def create_upload(
    request: Request,
    file: UploadFile = File(...),
    machine_id: str | None = Form(None),
    db=Depends(get_db),
):
    _check_upload_args(file, machine_id)

    settings = request.app.state.settings
    data = read_limited(
        file,
        settings.max_upload_mb * 1024 * 1024,
    )

    try:
        up = services.store_upload(
            db,
            settings,
            data,
            file.filename,
            machine_id,
        )
    except services.UploadRejected as exc:
        raise HTTPException(
            422,
            detail={
                "message": "The file was rejected.",
                "errors": exc.errors,
            },
        ) from None

    return _upload_out(up)


@router.get("/uploads", response_model=list[UploadOut])
def list_uploads(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db=Depends(get_db),
):
    ups = db.scalars(
        select(Upload)
        .order_by(Upload.created_at.desc())
        .limit(limit)
        .offset(offset)
    ).all()

    return [_upload_out(u) for u in ups]


@router.get("/uploads/{upload_id}", response_model=UploadOut)
def get_upload(
    upload_id: IdPath,
    db=Depends(get_db),
):
    return _upload_out(_get_upload(db, upload_id))


def _scored(request, db, upload_id, res):
    up = _get_upload(db, upload_id)

    df = services.load_upload_frame(
        request.app.state.settings,
        up,
    )

    return up, services.score_frame(df, res)


@router.get("/uploads/{upload_id}/predictions")
def predictions(
    upload_id: IdPath,
    request: Request,
    limit: int = Query(50, ge=1, le=500),
    db=Depends(get_db),
    res=Depends(get_resources),
):
    """Failure prediction summary and highest-risk rows."""
    up, out = _scored(request, db, upload_id, res)

    top = out.sort_values(
        "risk_probability",
        ascending=False,
    ).head(limit)

    return {
        "upload_id": up.id,
        "n_rows": len(out),
        "n_above_threshold": int(out["above_threshold"].sum()),
        "threshold": res.meta["threshold"],
        "calibrated": res.meta["calibration"] != "none",
        "rows": services.rows_json(top),
    }


@router.get("/uploads/{upload_id}/anomalies")
def anomalies(
    upload_id: IdPath,
    request: Request,
    limit: int = Query(50, ge=1, le=500),
    db=Depends(get_db),
    res=Depends(get_resources),
):
    """Anomaly counts and the most unusual rows."""
    up, out = _scored(request, db, upload_id, res)

    top = out.sort_values(
        "anomaly_score",
        ascending=False,
    ).head(limit)

    return {
        "upload_id": up.id,
        "n_rows": len(out),
        "n_flagged": int(out["is_anomaly"].sum()),
        "flag_threshold": float(res.anomaly["threshold"]),
        "rows": services.rows_json(top),
    }


@router.post("/uploads/{upload_id}/analysis", status_code=201)
def analysis(
    upload_id: IdPath,
    request: Request,
    db=Depends(get_db),
    res=Depends(get_resources),
):
    """Run prediction and anomaly detection and store the summary."""
    up, out = _scored(request, db, upload_id, res)

    top = out.sort_values(
        "risk_probability",
        ascending=False,
    ).head(20)

    rec = PredictionResult(
        upload_id=up.id,
        n_rows=len(out),
        n_above_threshold=int(out["above_threshold"].sum()),
        n_anomalies=int(out["is_anomaly"].sum()),
        max_risk_score=float(out["risk_probability"].max()),
        model_name=res.meta["model"],
        threshold=float(res.meta["threshold"]),
        calibration=res.meta["calibration"],
        top_rows=services.rows_json(top),
    )

    db.add(rec)
    db.commit()

    return {
        "id": rec.id,
        "upload_id": up.id,
        "n_rows": rec.n_rows,
        "n_above_threshold": rec.n_above_threshold,
        "n_anomalies": rec.n_anomalies,
        "max_risk_score": rec.max_risk_score,
        "top_rows": rec.top_rows,
    }


@router.get("/uploads/{upload_id}/results.csv")
def results_csv(
    upload_id: IdPath,
    request: Request,
    db=Depends(get_db),
    res=Depends(get_resources),
):
    up, out = _scored(request, db, upload_id, res)

    out = out.assign(row=out["row"] + 1).rename(
        columns={"row": "row_number"}
    )

    body = sanitize_frame(out).to_csv(index=False)

    return Response(
        body,
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                f'attachment; filename="results_{up.id}.csv"'
            ),
            "X-Content-Type-Options": "nosniff",
    },
)
