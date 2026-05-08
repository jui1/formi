"""
Celery tasks for post-call processing.

This is the main background processing pipeline. Every completed interaction
with a long transcript ends up here.

The task runs five steps sequentially:
    1. Wait 45s, try to fetch recording from Exotel → upload to S3
    2. Run full LLM analysis on the transcript
    3. Write result to interaction_metadata (dashboard cache)
    4. Trigger signal jobs (downstream actions: WhatsApp, callbacks, etc.)
    5. Update lead stage

A few things worth understanding before you start changing things:

WHY CELERY + REDIS?
  We needed a task queue and Celery was already in the stack. Redis was already
  in the stack. It worked fine at 1K calls/day. At 100K calls/campaign the cracks
  show: broker restarts lose tasks, queue depth is invisible, and there's no way
  to see which step a given interaction is stuck on.

WHY ONE QUEUE?
  Originally there was only one customer. One queue was fine. We never revisited
  it when the platform became multi-customer. Now a campaign for Customer A can
  fill the queue and delay Customer B's results by hours.

WHY DOES RECORDING BLOCK ANALYSIS?
  It shouldn't. Recording upload and LLM analysis are completely independent —
  the LLM reads the transcript, not the audio file. But they're sequential here
  because that's how the task was originally written and nobody had a reason to
  split them until the 45-second sleep became a visible SLA problem.

  Think about what "run them in parallel" would require at the infrastructure level.
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, Optional

from src.tasks.celery_app import celery_app
from src.services.post_call_processor import PostCallProcessor, PostCallContext
from src.services.recording import fetch_and_upload_recording
from src.services.signal_jobs import trigger_signal_jobs, update_lead_stage
from src.services.retry_queue import retry_queue
from src.services.metrics import metrics_tracker
from src.services.durable_postcall_tasks import durable_postcall_task_store
from src.models.postcall_task import PostCallTaskStatus
from src.config import settings
from src.services.audit_logger import log_audit_event

logger = logging.getLogger(__name__)


@celery_app.task(
    name="process_interaction_end_background_task",
    bind=True,
    max_retries=3,
    default_retry_delay=60,  # Fixed 60s — no exponential backoff
    acks_late=True,           # Task only acked after completion, not on receipt.
                              # This means a worker crash causes redelivery — good.
                              # But "redelivery" goes to the back of the queue,
                              # which at 100K depth means hours of extra wait.
    queue="postcall_processing",
)
def process_interaction_end_background_task(self, payload: Dict[str, Any]):
    # Legacy task kept for compatibility while new durable task path is active.
    """
    Main Celery task. Called for every long-transcript interaction.

    Celery workers are synchronous by default, so we spin up an event loop
    per task to run the async processing code. This means each Celery worker
    process handles one interaction at a time — no concurrency within a worker.

    At 100K interactions/campaign with ~3,500ms LLM latency per call:
        100,000 × 3.5s = 350,000 worker-seconds needed
        With 10 workers: ~9.7 hours to drain the queue

    If your campaign window is 8 hours, you're already behind before you start.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        loop.run_until_complete(_process_interaction(self, payload, durable_task_id=None))
    except Exception as e:
        logger.exception(
            "celery_task_failed",
            extra={
                "interaction_id": payload.get("interaction_id"),
                "error": str(e),
                "attempt": self.request.retries,
            },
        )
        # Failed tasks go into PostCallRetryQueue (Redis) AND Celery retries.
        # Two retry mechanisms that don't know about each other. An interaction
        # can end up being processed twice if both fire.
        loop.run_until_complete(
            retry_queue.enqueue_retry(
                interaction_id=payload["interaction_id"],
                error=str(e),
                payload=payload,
            )
        )
        raise self.retry(exc=e)
    finally:
        loop.close()


@celery_app.task(
    name="process_interaction_end_background_task_v2",
    bind=True,
    max_retries=settings.POSTCALL_MAX_RETRIES,
    default_retry_delay=settings.POSTCALL_RETRY_DELAY,
    queue=settings.POSTCALL_CELERY_QUEUE,
)
def process_interaction_end_background_task_v2(
    self, payload: Dict[str, Any], durable_task_id: str
):
    # Durable worker path: state transitions are persisted for retries/recovery visibility.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(
            _process_interaction(self, payload, durable_task_id=durable_task_id)
        )
    except Exception as e:
        correlation_id = payload.get("correlation_id", "unknown-correlation")
        retry_count = self.request.retries + 1
        loop.run_until_complete(
            durable_postcall_task_store.mark_retrying(
                task_id=durable_task_id,
                error=str(e),
                retry_count=retry_count,
            )
        )
        log_audit_event(
            logger,
            level="warning",
            event_name="task_retry_scheduled",
            interaction_id=payload["interaction_id"],
            customer_id=payload["customer_id"],
            campaign_id=payload["campaign_id"],
            processing_stage="task_execution",
            status="retrying",
            retry_count=retry_count,
            correlation_id=correlation_id,
            durable_task_id=durable_task_id,
            error=str(e),
        )
        if self.request.retries >= settings.POSTCALL_MAX_RETRIES:
            loop.run_until_complete(
                durable_postcall_task_store.mark_dead_letter(
                    task_id=durable_task_id,
                    error=str(e),
                    retry_count=retry_count,
                )
            )
            log_audit_event(
                logger,
                level="error",
                event_name="task_dead_lettered",
                interaction_id=payload["interaction_id"],
                customer_id=payload["customer_id"],
                campaign_id=payload["campaign_id"],
                processing_stage="dead_letter",
                status="dead_lettered",
                retry_count=retry_count,
                correlation_id=correlation_id,
                durable_task_id=durable_task_id,
                error=str(e),
            )
            raise
        raise self.retry(exc=e)
    finally:
        loop.close()


@celery_app.task(
    name="recover_pending_postcall_tasks",
    queue=settings.POSTCALL_CELERY_QUEUE,
)
def recover_pending_postcall_tasks():
    # Recovery task re-enqueues pending durable jobs after worker/broker interruptions.
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_recover_pending_postcall_tasks())
    finally:
        loop.close()


async def _recover_pending_postcall_tasks():
    pending = await durable_postcall_task_store.list_pending_for_recovery(limit=100)
    for task in pending:
        celery_task = process_interaction_end_background_task_v2.apply_async(
            args=[task.payload, str(task.id)],
            queue=task.queue_name or settings.POSTCALL_CELERY_QUEUE,
        )
        await durable_postcall_task_store.mark_enqueued(
            task_id=str(task.id),
            celery_task_id=celery_task.id,
        )


async def _process_interaction(task, payload: Dict[str, Any], durable_task_id: Optional[str]):
    # Unified processing pipeline with idempotency guard and stage-level audit hooks.
    interaction_id = payload["interaction_id"]
    customer_id = payload.get("customer_id", "unknown-customer")
    campaign_id = payload.get("campaign_id", "unknown-campaign")
    correlation_id = payload.get("correlation_id", "unknown-correlation")
    retry_count = int(getattr(task.request, "retries", 0))
    additional_data = dict(payload.get("additional_data", {}))
    additional_data["correlation_id"] = correlation_id
    additional_data["retry_count"] = retry_count

    await metrics_tracker.track_processing_started(interaction_id)
    if durable_task_id:
        durable_state = await durable_postcall_task_store.fetch_task(durable_task_id)
        if durable_state and durable_state.status == PostCallTaskStatus.COMPLETED:
            logger.info(
                "postcall_idempotent_skip",
                extra={
                    "interaction_id": interaction_id,
                    "durable_task_id": durable_task_id,
                },
            )
            return
        await durable_postcall_task_store.mark_running(
            task_id=durable_task_id,
            celery_task_id=task.request.id,
        )
        log_audit_event(
            logger,
            level="info",
            event_name="task_execution_started",
            interaction_id=interaction_id,
            customer_id=customer_id,
            campaign_id=campaign_id,
            processing_stage="task_execution",
            status="running",
            retry_count=retry_count,
            correlation_id=correlation_id,
            durable_task_id=durable_task_id,
            celery_task_id=task.request.id,
        )

    ctx = PostCallContext(
        interaction_id=interaction_id,
        session_id=payload["session_id"],
        lead_id=payload["lead_id"],
        campaign_id=payload["campaign_id"],
        customer_id=payload["customer_id"],
        agent_id=payload["agent_id"],
        call_sid=payload.get("call_sid", ""),
        transcript_text=payload.get("transcript_text", ""),
        conversation_data=payload.get("conversation_data", {}),
        additional_data=additional_data,
        ended_at=datetime.fromisoformat(payload["ended_at"]),
        exotel_account_id=payload.get("exotel_account_id"),
    )

    # ── Step 1: Recording ─────────────────────────────────────────────────────
    # Blocks here for ~45 seconds waiting for Exotel to make the recording
    # available. The LLM analysis (step 2) cannot start until this completes,
    # even though it has zero dependency on the recording.
    #
    # Under load, recordings often arrive in 10–15s. We wait 45s anyway.
    # Sometimes they arrive after 60s. We've already given up by then.
    recording_result = await fetch_and_upload_recording(
        interaction_id=ctx.interaction_id,
        call_sid=ctx.call_sid,
        exotel_account_id=ctx.exotel_account_id or "",
        customer_id=customer_id,
        campaign_id=campaign_id,
        correlation_id=correlation_id,
        retry_count=retry_count,
    )

    if recording_result.success and recording_result.s3_key:
        logger.info(
            "recording_uploaded",
            extra={
                "interaction_id": interaction_id,
                "s3_key": recording_result.s3_key,
                "attempts": recording_result.attempts,
            },
        )
    else:
        logger.error(
            "recording_step_failed",
            extra={
                "interaction_id": interaction_id,
                "attempts": recording_result.attempts,
                "dead_lettered": recording_result.dead_lettered,
                "error": recording_result.error or "unknown_recording_error",
            },
        )

    # ── Step 2: LLM analysis ──────────────────────────────────────────────────
    # Full analysis on every call. 1,500 tokens average. No pre-screening.
    # A call where the customer said "wrong number" after one sentence gets the
    # same treatment as a confirmed rebook.
    #
    # The LLM rate limit (settings.LLM_TOKENS_PER_MINUTE) is not checked before
    # this call. If we're over the limit, the provider returns a 429 and this
    # raises an exception, which triggers Celery retry — which goes to the back
    # of the 100K-item queue and makes the problem worse.
    skip_llm = bool(payload.get("skip_llm"))
    if skip_llm:
        result = None
    else:
        processor = PostCallProcessor()
        result = await processor.process_post_call(ctx, single_prompt=True)

    if result:
        await metrics_tracker.track_processing_completed(
            interaction_id, result.tokens_used, result.latency_ms
        )

    # ── Step 3: Signal jobs ───────────────────────────────────────────────────
    # Downstream actions: send a WhatsApp follow-up, book a callback slot,
    # push to the customer's CRM. These depend on knowing the analysis result.
    #
    # If this raises, we log a warning and continue — the lead stage still
    # updates. But the downstream action (WhatsApp, callback, CRM push) is lost.
    try:
        await trigger_signal_jobs(
            interaction_id=ctx.interaction_id,
            session_id=ctx.session_id,
            campaign_id=ctx.campaign_id,
            analysis_result=result.raw_response if result else {"call_stage": "short_call"},
            customer_id=ctx.customer_id,
            retry_count=retry_count,
            correlation_id=correlation_id,
        )
    except Exception as e:
        logger.warning("signal_jobs_failed", extra={"error": str(e)})

    # ── Step 4: Lead stage update ─────────────────────────────────────────────
    # Updates the lead's stage in the leads table based on call_stage.
    # e.g., "rebook_confirmed" → lead moves to "booked" stage.
    # Same fire-and-forget risk as signal_jobs above.
    try:
        await update_lead_stage(
            lead_id=ctx.lead_id,
            interaction_id=ctx.interaction_id,
            call_stage=result.call_stage if result else "short_call",
        )
    except Exception as e:
        logger.warning("lead_stage_update_failed", extra={"error": str(e)})

    if durable_task_id:
        await durable_postcall_task_store.mark_completed(durable_task_id)
    log_audit_event(
        logger,
        level="info",
        event_name="task_execution_completed",
        interaction_id=interaction_id,
        customer_id=customer_id,
        campaign_id=campaign_id,
        processing_stage="task_execution",
        status="completed",
        retry_count=retry_count,
        correlation_id=correlation_id,
        durable_task_id=durable_task_id,
    )
