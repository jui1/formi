"""
FastAPI endpoint for ending an interaction.

POST /session/{session_id}/interaction/{interaction_id}/end

Called by Exotel (telephony provider) when a call disconnects. This webhook
must respond fast — Exotel has a 5-second timeout and will retry if we don't.

Current design: respond immediately, hand off to Celery for the heavy work.
That part is fine. The problems are in what happens next.

A few things to notice as you read this file:

1. We check transcript length here (< 4 turns = "short"). Short calls skip
   the LLM entirely. That's the right idea. But the check only lives here —
   the Celery task doesn't know about it, so if a task gets requeued after
   a crash, it will re-run without the short-transcript gate.

2. For long transcripts, signal_jobs and lead_stage fire from asyncio.create_task
   BEFORE Celery has run the LLM. The analysis_result passed to signal_jobs
   is literally an empty dict {}. Downstream systems receive an empty payload
   and silently do nothing useful.

3. There is no correlation ID threaded through this endpoint. If something
   fails downstream, you know the interaction_id but not which step failed,
   when, or why.
"""

import logging
from datetime import datetime
from typing import Any, Dict, Optional
from uuid import UUID
import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from src.services.durable_postcall_tasks import durable_postcall_task_store
from src.tasks.celery_tasks import process_interaction_end_background_task_v2
from src.config import settings
from src.services.audit_logger import log_audit_event

logger = logging.getLogger(__name__)
router = APIRouter()


class InteractionEndRequest(BaseModel):
    call_sid: Optional[str] = None
    duration_seconds: Optional[int] = None
    call_status: Optional[str] = None
    # Arbitrary metadata from the telephony provider / dialler.
    # In practice contains things like: dialler_campaign_id, lead_phone,
    # call_attempt_number, agent_script_id. Passed through to the LLM prompt.
    additional_data: Optional[Dict[str, Any]] = None


class InteractionEndResponse(BaseModel):
    status: str
    interaction_id: str
    message: str


@router.post(
    "/session/{session_id}/interaction/{interaction_id}/end",
    response_model=InteractionEndResponse,
)
async def end_interaction(
    session_id: UUID,
    interaction_id: UUID,
    request: InteractionEndRequest,
    background_tasks: BackgroundTasks,
):
    # Updated flow: persist a durable task record before enqueueing background work.
    """
    End an interaction and trigger post-call processing.

    Current flow:
    1. Load interaction from DB
    2. Mark status ENDED
    3. Decide short vs long transcript
       - Short (< 4 turns): fire signal jobs inline, skip LLM
       - Long: dump everything into Celery, fire signal jobs anyway (empty payload)
    4. Return 200 before anything actually processes
    """
    try:
        # Correlation ID links webhook, queueing, worker execution, and audit logs.
        correlation_id = str(uuid.uuid4())
        interaction = await _load_interaction(interaction_id)

        if not interaction:
            raise HTTPException(status_code=404, detail="Interaction not found")

        await _update_interaction_status(
            interaction_id=str(interaction_id),
            status="ENDED",
            ended_at=datetime.utcnow(),
            duration=request.duration_seconds,
            call_sid=request.call_sid,
        )
        log_audit_event(
            logger,
            level="info",
            event_name="webhook_received",
            interaction_id=str(interaction_id),
            customer_id=interaction["customer_id"],
            campaign_id=interaction["campaign_id"],
            processing_stage="webhook",
            status="received",
            retry_count=0,
            correlation_id=correlation_id,
            call_status=request.call_status or "unknown",
        )

        transcript = interaction.get("conversation_data", {}).get("transcript", [])
        is_short = len(transcript) < 4

        transcript_text = "\n".join(
            f"{turn.get('role', 'unknown')}: {turn.get('content', '')}" for turn in transcript
        )
        celery_payload = {
            "interaction_id": str(interaction_id),
            "session_id": str(session_id),
            "lead_id": interaction["lead_id"],
            "campaign_id": interaction["campaign_id"],
            "customer_id": interaction["customer_id"],
            "agent_id": interaction["agent_id"],
            "call_sid": request.call_sid,
            "transcript_text": transcript_text,
            "conversation_data": interaction.get("conversation_data", {}),
            "additional_data": request.additional_data or {},
            "ended_at": datetime.utcnow().isoformat(),
            "exotel_account_id": interaction.get("exotel_account_id"),
            "skip_llm": is_short,
            "correlation_id": correlation_id,
        }
        # Durable task creation prevents fire-and-forget loss on API/process restart.
        durable_task = await durable_postcall_task_store.create_task(
            payload=celery_payload,
            queue_name=settings.POSTCALL_CELERY_QUEUE,
        )

        try:
            task = process_interaction_end_background_task_v2.apply_async(
                args=[celery_payload, durable_task.task_id],
                queue=settings.POSTCALL_CELERY_QUEUE,
            )
            await durable_postcall_task_store.mark_enqueued(
                task_id=durable_task.task_id,
                celery_task_id=task.id,
            )
            log_audit_event(
                logger,
                level="info",
                event_name="task_queued",
                interaction_id=str(interaction_id),
                customer_id=interaction["customer_id"],
                campaign_id=interaction["campaign_id"],
                processing_stage="queue",
                status="queued",
                retry_count=0,
                correlation_id=correlation_id,
                durable_task_id=durable_task.task_id,
                celery_task_id=task.id,
                skip_llm=is_short,
            )
        except Exception as enqueue_error:
            await durable_postcall_task_store.mark_enqueue_failed(
                task_id=durable_task.task_id, error=str(enqueue_error)
            )
            log_audit_event(
                logger,
                level="error",
                event_name="task_queue_failed",
                interaction_id=str(interaction_id),
                customer_id=interaction["customer_id"],
                campaign_id=interaction["campaign_id"],
                processing_stage="queue",
                status="failed",
                retry_count=0,
                correlation_id=correlation_id,
                error=str(enqueue_error),
            )
            raise

        logger.info(
            "postcall_enqueued",
            extra={
                "interaction_id": str(interaction_id),
                "durable_task_id": durable_task.task_id,
                "celery_task_id": task.id,
                "skip_llm": is_short,
            },
        )

        return InteractionEndResponse(
            status="ok",
            interaction_id=str(interaction_id),
            message="Interaction ended, processing enqueued",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(
            "end_interaction_failed",
            extra={"interaction_id": str(interaction_id), "error": str(e)},
        )
        raise HTTPException(status_code=500, detail="Internal server error")


async def _load_interaction(interaction_id: UUID) -> Optional[Dict[str, Any]]:
    """
    Load interaction from the database.

    In production: SELECT * FROM interactions WHERE id = $1.
    The conversation_data JSONB column holds the full transcript as:
        {"transcript": [{"role": "agent"|"customer", "content": "..."}]}

    The interaction_metadata column is the dashboard's hot cache —
    the UI reads from here, not from a separate analysis table.
    Worth thinking about whether that's the right separation of concerns.
    """
    # Mock — returns a realistic sample for local development
    return {
        "id": str(interaction_id),
        "lead_id": "mock-lead-id",
        "campaign_id": "mock-campaign-id",
        "customer_id": "mock-customer-id",
        "agent_id": "mock-agent-id",
        "exotel_account_id": "mock-exotel-account",
        "conversation_data": {
            "transcript": [
                {"role": "agent", "content": "Hello, am I speaking with Mr. Sharma?"},
                {"role": "customer", "content": "Yes, speaking."},
                {"role": "agent", "content": "I'm calling from XYZ about your recent inquiry."},
                {"role": "customer", "content": "Oh yes, I was looking at the product."},
                {"role": "agent", "content": "Would you like to schedule a demo?"},
                {"role": "customer", "content": "Sure, let's do tomorrow at 3 PM."},
                {"role": "agent", "content": "Perfect, I've booked a demo for tomorrow at 3 PM."},
                {"role": "customer", "content": "Thank you, bye."},
            ]
        },
    }


async def _update_interaction_status(
    interaction_id: str,
    status: str,
    ended_at: datetime,
    duration: Optional[int],
    call_sid: Optional[str],
) -> None:
    """
    Update interaction status in the database.

    In production:
        UPDATE interactions
        SET status = $2, ended_at = $3, duration_seconds = $4, call_sid = $5
        WHERE id = $1
    """
    logger.info(
        "interaction_status_updated",
        extra={
            "interaction_id": interaction_id,
            "status": status,
            "ended_at": ended_at.isoformat(),
        },
    )
