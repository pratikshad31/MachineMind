
"""SQLAlchemy 2.0 models. Vectors live in ChromaDB, not here."""
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JsonType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


class Machine(Base):
    __tablename__ = "machines"
    id: Mapped[int] = mapped_column(primary_key=True)
    machine_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    machine_type: Mapped[str] = mapped_column(String(32), default="machining")
    description: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Upload(Base):
    __tablename__ = "uploads"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    machine_pk: Mapped[int | None] = mapped_column(ForeignKey("machines.id"), nullable=True, index=True)
    original_filename: Mapped[str] = mapped_column(String(120))
    stored_name: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    n_rows: Mapped[int] = mapped_column(Integer)
    warnings: Mapped[list] = mapped_column(JsonType, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    machine: Mapped["Machine | None"] = relationship()


class PredictionResult(Base):
    __tablename__ = "prediction_results"
    id: Mapped[int] = mapped_column(primary_key=True)
    upload_id: Mapped[str] = mapped_column(ForeignKey("uploads.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    n_rows: Mapped[int] = mapped_column(Integer)
    n_above_threshold: Mapped[int] = mapped_column(Integer)
    n_anomalies: Mapped[int] = mapped_column(Integer)
    max_risk_score: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str] = mapped_column(String(32))
    threshold: Mapped[float] = mapped_column(Float)
    calibration: Mapped[str] = mapped_column(String(16))
    top_rows: Mapped[list] = mapped_column(JsonType, default=list)


class Investigation(Base):
    __tablename__ = "investigations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    upload_id: Mapped[str] = mapped_column(ForeignKey("uploads.id"), index=True)
    machine_pk: Mapped[int | None] = mapped_column(ForeignKey("machines.id"), nullable=True, index=True)
    row_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    use_llm: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), index=True, default="queued")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    trace: Mapped[list | None] = mapped_column(JsonType, nullable=True)
    timings: Mapped[dict | None] = mapped_column(JsonType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    machine: Mapped["Machine | None"] = relationship()
    report: Mapped["Report | None"] = relationship(back_populates="investigation", uselist=False)


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    investigation_id: Mapped[str] = mapped_column(ForeignKey("investigations.id"), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    risk_category: Mapped[str] = mapped_column(String(16))
    risk_score: Mapped[float] = mapped_column(Float)
    evidence_level: Mapped[str] = mapped_column(String(24))
    generation_mode: Mapped[str] = mapped_column(String(16))
    n_sources: Mapped[int] = mapped_column(Integer)
    report: Mapped[dict] = mapped_column(JsonType)
    markdown: Mapped[str] = mapped_column(Text)
    investigation: Mapped["Investigation"] = relationship(back_populates="report")


class Document(Base):
    """Metadata of indexed documents (the chunks and vectors live in ChromaDB)."""
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    doc_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(300))
    license: Mapped[str] = mapped_column(String(300))
    url: Mapped[str] = mapped_column(String(500))
    version: Mapped[str] = mapped_column(String(64))
    machine_type: Mapped[str] = mapped_column(String(32))
    doc_type: Mapped[str] = mapped_column(String(32))
    n_chunks: Mapped[int] = mapped_column(Integer, default=0)
    synced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
