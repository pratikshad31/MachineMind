from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MACHINE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$"
ID_PATTERN = r"^[0-9a-f]{32}$"
MachineType = Literal["machining", "general"]


class MachineCreate(BaseModel):
    machine_id: str = Field(pattern=MACHINE_ID_PATTERN)
    machine_type: MachineType = "machining"
    description: str | None = Field(default=None, max_length=200)


class MachineUpdate(BaseModel):
    machine_type: MachineType | None = None
    description: str | None = Field(default=None, max_length=200)


class MachineOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    machine_id: str
    machine_type: str
    description: str | None
    created_at: datetime


class UploadOut(BaseModel):
    id: str
    machine_id: str | None
    filename: str
    size_bytes: int
    sha256: str
    n_rows: int
    warnings: list[str]
    created_at: datetime


class ValidationOut(BaseModel):
    ok: bool
    n_rows: int | None = None
    errors: list[str] = []
    warnings: list[str] = []


class InvestigationCreate(BaseModel):
    upload_id: str = Field(pattern=ID_PATTERN)
    row_index: int | None = Field(default=None, ge=0)
    use_llm: bool = False


class InvestigationOut(BaseModel):
    id: str
    upload_id: str
    machine_id: str | None
    row_index: int | None
    use_llm: bool
    status: str
    error: str | None
    trace: list[str] | None
    timings: dict | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    report_id: str | None


class InvestigationListItem(BaseModel):
    id: str
    upload_id: str
    machine_id: str | None
    status: str
    created_at: datetime
    report_id: str | None = None
    risk_category: str | None = None
    risk_score: float | None = None
    evidence_level: str | None = None
    generation_mode: str | None = None

class ReportOut(BaseModel):
    id: str
    investigation_id: str
    created_at: datetime
    risk_category: str
    risk_score: float
    evidence_level: str
    generation_mode: str
    n_sources: int
    report: dict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    doc_id: str
    title: str
    source: str
    license: str
    url: str
    version: str
    machine_type: str
    doc_type: str
    n_chunks: int