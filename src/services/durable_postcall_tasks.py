import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select

from src.models.postcall_task import (
    PostCallTask,
    PostCallTaskAuditEvent,
    PostCallTaskStatus,
)
from src.utils.db import async_session_factory
from src.services.audit_logger import log_audit_event

logger = logging.getLogger(__name__)


@dataclass
class DurableTaskRecord:
    task_id: str
    payload: Dict[str, Any]
    status: PostCallTaskStatus


class DurablePostCallTaskStore:
    # Durable state store for task lifecycle, retries, and audit-event history.
    async def create_task(self, payload: Dict[str, Any], queue_name: str) -> DurableTaskRecord:
        idempotency_key = f"postcall:{payload['interaction_id']}"
        async with async_session_factory() as session:
            existing = await session.execute(
                select(PostCallTask).where(PostCallTask.idempotency_key == idempotency_key)
            )
            task = existing.scalar_one_or_none()
            if task:
                await self._append_audit(
                    session=session,
                    task_id=task.id,
                    interaction_id=task.interaction_id,
                    event_type="task_reused",
                    from_status=task.status.value,
                    to_status=task.status.value,
                    metadata={"idempotency_key": idempotency_key},
                customer_id=task.customer_id,
                campaign_id=task.campaign_id,
                )
                await session.commit()
                return DurableTaskRecord(
                    task_id=str(task.id),
                    payload=task.payload,
                    status=task.status,
                )

            task = PostCallTask(
                interaction_id=payload["interaction_id"],
                session_id=payload["session_id"],
                customer_id=payload["customer_id"],
                campaign_id=payload["campaign_id"],
                queue_name=queue_name,
                payload=payload,
                status=PostCallTaskStatus.PENDING,
                idempotency_key=idempotency_key,
            )
            session.add(task)
            await session.flush()
            await self._append_audit(
                session=session,
                task_id=task.id,
                interaction_id=task.interaction_id,
                event_type="task_created",
                from_status=None,
                to_status=task.status.value,
                metadata={"queue_name": queue_name},
                customer_id=task.customer_id,
                campaign_id=task.campaign_id,
            )
            await session.commit()
            return DurableTaskRecord(
                task_id=str(task.id),
                payload=payload,
                status=task.status,
            )

    async def mark_enqueued(self, task_id: str, celery_task_id: str) -> None:
        await self._transition(
            task_id=task_id,
            to_status=PostCallTaskStatus.ENQUEUED,
            event_type="task_enqueued",
            metadata={"celery_task_id": celery_task_id},
            celery_task_id=celery_task_id,
        )

    async def mark_enqueue_failed(self, task_id: str, error: str) -> None:
        await self._transition(
            task_id=task_id,
            to_status=PostCallTaskStatus.ENQUEUE_FAILED,
            event_type="enqueue_failed",
            metadata={"error": error},
            last_error=error,
        )

    async def mark_running(self, task_id: str, celery_task_id: str) -> None:
        await self._transition(
            task_id=task_id,
            to_status=PostCallTaskStatus.RUNNING,
            event_type="execution_started",
            metadata={"celery_task_id": celery_task_id},
            celery_task_id=celery_task_id,
        )

    async def mark_retrying(self, task_id: str, error: str, retry_count: int) -> None:
        await self._transition(
            task_id=task_id,
            to_status=PostCallTaskStatus.RETRYING,
            event_type="execution_retry",
            metadata={"error": error, "retry_count": retry_count},
            last_error=error,
            retry_count=retry_count,
        )

    async def mark_completed(self, task_id: str) -> None:
        await self._transition(
            task_id=task_id,
            to_status=PostCallTaskStatus.COMPLETED,
            event_type="execution_completed",
            metadata={},
        )

    async def mark_dead_letter(self, task_id: str, error: str, retry_count: int) -> None:
        await self._transition(
            task_id=task_id,
            to_status=PostCallTaskStatus.DEAD_LETTER,
            event_type="execution_dead_lettered",
            metadata={"error": error, "retry_count": retry_count},
            last_error=error,
            retry_count=retry_count,
        )

    async def fetch_task(self, task_id: str) -> Optional[PostCallTask]:
        async with async_session_factory() as session:
            result = await session.execute(
                select(PostCallTask).where(PostCallTask.id == UUID(task_id))
            )
            return result.scalar_one_or_none()

    async def list_pending_for_recovery(self, limit: int = 100) -> List[PostCallTask]:
        async with async_session_factory() as session:
            result = await session.execute(
                select(PostCallTask)
                .where(
                    PostCallTask.status.in_(
                        [PostCallTaskStatus.PENDING, PostCallTaskStatus.ENQUEUE_FAILED]
                    )
                )
                .limit(limit)
            )
            return list(result.scalars().all())

    async def _transition(
        self,
        task_id: str,
        to_status: PostCallTaskStatus,
        event_type: str,
        metadata: Dict[str, Any],
        celery_task_id: Optional[str] = None,
        last_error: Optional[str] = None,
        retry_count: Optional[int] = None,
    ) -> None:
        # Every lifecycle update is recorded as an auditable state transition.
        async with async_session_factory() as session:
            result = await session.execute(
                select(PostCallTask).where(PostCallTask.id == UUID(task_id))
            )
            task = result.scalar_one_or_none()
            if not task:
                logger.error("durable_task_missing", extra={"task_id": task_id})
                return

            previous = task.status.value
            task.status = to_status
            if celery_task_id is not None:
                task.celery_task_id = celery_task_id
            if last_error is not None:
                task.last_error = last_error
            if retry_count is not None:
                task.retry_count = retry_count

            await self._append_audit(
                session=session,
                task_id=task.id,
                interaction_id=task.interaction_id,
                event_type=event_type,
                from_status=previous,
                to_status=to_status.value,
                metadata=metadata,
                customer_id=task.customer_id,
                campaign_id=task.campaign_id,
            )
            await session.commit()

    async def _append_audit(
        self,
        session,
        task_id: UUID,
        interaction_id: str,
        event_type: str,
        from_status: Optional[str],
        to_status: Optional[str],
        metadata: Dict[str, Any],
        customer_id: str,
        campaign_id: str,
    ) -> None:
        session.add(
            PostCallTaskAuditEvent(
                task_id=task_id,
                interaction_id=interaction_id,
                event_type=event_type,
                from_status=from_status,
                to_status=to_status,
                event_metadata=metadata,
            )
        )
        log_audit_event(
            logger,
            level="info",
            event_name="task_audit_event",
            interaction_id=interaction_id,
            customer_id=customer_id,
            campaign_id=campaign_id,
            processing_stage="durable_task",
            status=to_status or "unknown",
            retry_count=int(metadata.get("retry_count", 0)),
            correlation_id=str(metadata.get("correlation_id", "unknown-correlation")),
            task_id=str(task_id),
            from_status=from_status,
            to_status=to_status,
            event_type=event_type,
            metadata=metadata,
        )


durable_postcall_task_store = DurablePostCallTaskStore()
