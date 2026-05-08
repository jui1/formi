import enum
import uuid

from sqlalchemy import Column, DateTime, Enum, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID

from src.models.base import Base


class PostCallTaskStatus(str, enum.Enum):
    PENDING = "PENDING"
    ENQUEUE_FAILED = "ENQUEUE_FAILED"
    ENQUEUED = "ENQUEUED"
    RUNNING = "RUNNING"
    RETRYING = "RETRYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    DEAD_LETTER = "DEAD_LETTER"


class PostCallTask(Base):
    # Durable task state model for post-call orchestration and replay/recovery.
    __tablename__ = "postcall_tasks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    interaction_id = Column(String(64), nullable=False, index=True)
    session_id = Column(String(64), nullable=False, index=True)
    customer_id = Column(String(64), nullable=False, index=True)
    campaign_id = Column(String(64), nullable=False, index=True)
    status = Column(
        Enum(PostCallTaskStatus, native_enum=False),
        default=PostCallTaskStatus.PENDING,
        nullable=False,
    )
    queue_name = Column(String(128), nullable=False, default="postcall_processing")
    payload = Column(JSONB, nullable=False)
    retry_count = Column(Integer, nullable=False, default=0)
    last_error = Column(Text, nullable=True)
    idempotency_key = Column(String(255), nullable=False, unique=True, index=True)
    celery_task_id = Column(String(255), nullable=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class PostCallTaskAuditEvent(Base):
    # Immutable audit trail of lifecycle transitions for operational debugging.
    __tablename__ = "postcall_task_audit_events"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    interaction_id = Column(String(64), nullable=False, index=True)
    event_type = Column(String(64), nullable=False, index=True)
    from_status = Column(String(32), nullable=True)
    to_status = Column(String(32), nullable=True)
    event_metadata = Column(JSONB, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
