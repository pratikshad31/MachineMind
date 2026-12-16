from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from api.deps import get_db
from api.schemas import (
    MACHINE_ID_PATTERN,
    MachineCreate,
    MachineOut,
    MachineUpdate,
)
from db.models import Machine

router = APIRouter(prefix="/machines", tags=["machines"])

MachineIdPath = Annotated[str, Path(pattern=MACHINE_ID_PATTERN)]


def _get(db, machine_id: str) -> Machine:
    m = db.scalar(
        select(Machine).where(Machine.machine_id == machine_id)
    )

    if not m:
        raise HTTPException(404, "Machine not found.")

    return m


@router.post("", response_model=MachineOut, status_code=201)
def create_machine(body: MachineCreate, db=Depends(get_db)):
    m = Machine(**body.model_dump())
    db.add(m)

    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            409, "A machine with this ID already exists."
        ) from None

    return m


@router.get("", response_model=list[MachineOut])
def list_machines(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db=Depends(get_db),
):
    return db.scalars(
        select(Machine)
        .order_by(Machine.machine_id)
        .limit(limit)
        .offset(offset)
    ).all()


@router.get("/{machine_id}", response_model=MachineOut)
def get_machine(machine_id: MachineIdPath, db=Depends(get_db)):
    return _get(db, machine_id)


@router.patch("/{machine_id}", response_model=MachineOut)
def update_machine(
    machine_id: MachineIdPath,
    body: MachineUpdate,
    db=Depends(get_db),
):
    m = _get(db, machine_id)

    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(m, k, v)

    db.commit()
    return m