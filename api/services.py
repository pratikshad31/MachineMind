
"""Service functions: upload storage, scoring, and background investigation."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from db.models import Investigation, Machine, Report, Upload, utcnow
from machinemind.agent.report import InvestigationReport, render_markdown
from machinemind.agent.run import run_investigation
from machinemind.tools import (
    detect_anomalies,
    predict_machine_failure,
    validate_sensor_frame,
)
from machinemind.tools.csv_io import parse_csv_bytes

logger = logging.getLogger("machinemind.api")


class UploadRejected(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors


class InvestigationInputError(Exception):
    pass


def safe_filename(name: str) -> str:
    return (
        re.sub(
            r"[^A-Za-z0-9._-]",
            "_",
            Path(name or "upload.csv").name,
        )[:100]
        or "upload.csv"
    )


def get_or_create_machine(db, machine_id: str) -> Machine:
    m = db.scalar(
        select(Machine).where(Machine.machine_id == machine_id)
    )
    if m:
        return m

    try:
        m = Machine(machine_id=machine_id)
        db.add(m)
        db.commit()
    except IntegrityError:
        db.rollback()
        m = db.scalar(
            select(Machine).where(Machine.machine_id == machine_id)
        )

    return m


def store_upload(db, settings, data: bytes, filename: str, machine_id: str | None) -> Upload:
    try:
        df = parse_csv_bytes(data)
    except ValueError as exc:
        raise UploadRejected([str(exc)]) from None

    v = validate_sensor_frame(df)
    if not v.ok:
        raise UploadRejected(v.errors)

    uid = uuid4().hex
    path = settings.upload_dir / f"{uid}.csv"

    # Store only cleaned sensor columns and Type.
    v.clean.to_csv(path, index=False)

    try:
        machine = (
            get_or_create_machine(db, machine_id)
            if machine_id
            else None
        )

        up = Upload(
            id=uid,
            machine_pk=machine.id if machine else None,
            original_filename=safe_filename(filename),
            stored_name=path.name,
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            n_rows=len(v.clean),
            warnings=v.warnings,
        )

        db.add(up)
        db.commit()

    except Exception:
        db.rollback()
        path.unlink(missing_ok=True)
        raise

    return up


def load_upload_frame(settings, upload: Upload) -> pd.DataFrame:
    return pd.read_csv(settings.upload_dir / upload.stored_name)


def score_frame(df: pd.DataFrame, res) -> pd.DataFrame:
    out = pd.concat(
        [
            df,
            predict_machine_failure(df, res),
            detect_anomalies(df, res),
        ],
        axis=1,
    )
    out.insert(0, "row", np.arange(len(out)))
    return out


def rows_json(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def to_jsonable(obj):
    """Convert NumPy values and non-finite floats into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]

    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()

    if isinstance(obj, float) and not math.isfinite(obj):
        return None

    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    return str(obj)


def _fail(db, inv: Investigation, message: str) -> None:
    db.rollback()
    inv = db.get(Investigation, inv.id)
    inv.status = "failed"
    inv.error = message[:500]
    inv.finished_at = utcnow()
    db.commit()


def execute_investigation(state, inv_id: str) -> None:
    """Run a background investigation and store its result or failure."""
    with state.session_factory() as db:
        inv = db.get(Investigation, inv_id)

        if inv is None:
            return

        inv.status = "running"
        inv.started_at = utcnow()
        db.commit()

        try:
            upload = db.get(Upload, inv.upload_id)
            machine = (
                db.get(Machine, inv.machine_pk)
                if inv.machine_pk
                else None
            )

            df = load_upload_frame(state.settings, upload)

            # Run one heavy investigation at a time.
            with state.run_lock:
                out = run_investigation(
                    df,
                    state.resources,
                    machine_id=(
                        machine.machine_id
                        if machine
                        else "unspecified"
                    ),
                    machine_type=(
                        machine.machine_type
                        if machine
                        else "machining"
                    ),
                    row_index=inv.row_index,
                    use_llm=inv.use_llm,
                    llm=state.llm if inv.use_llm else None,
                )

            if out["status"] != "ok":
                raise InvestigationInputError(
                    "; ".join(out["errors"])
                )

            rep = out["report"]
            markdown = render_markdown(
                InvestigationReport(**rep)
            )

            db.add(
                Report(
                    investigation_id=inv.id,
                    risk_category=rep["prediction"]["risk_category"],
                    risk_score=float(
                        rep["prediction"]["risk_score"]
                    ),
                    evidence_level=rep["uncertainty"]["evidence_level"],
                    generation_mode=rep["generation"]["mode"],
                    n_sources=len(rep["sources"]),
                    report=to_jsonable(rep),
                    markdown=markdown,
                )
            )

            inv.status = "succeeded"
            inv.finished_at = utcnow()
            inv.trace = to_jsonable(out["trace"])
            inv.timings = to_jsonable(out["timings"])
            db.commit()

        except InvestigationInputError as exc:
            _fail(db, inv, f"Input rejected: {exc}")

        except Exception:
            logger.exception(
                "investigation %s failed",
                inv_id,
            )
            _fail(
                db,
                inv,
                "Internal error while running the investigation. "
                "See the server log.",
            )
