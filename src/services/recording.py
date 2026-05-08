"""
Recording pipeline — fetches the call recording from Exotel and uploads to S3.

How Exotel works:
  After a call ends, Exotel processes the audio and makes a recording URL
  available via their REST API. The time between call-end and URL availability
  varies: typically 10–30 seconds, but can be 60–90s under load on their end.

  The URL is fetched via:
      GET /v1/Accounts/{account_sid}/Calls/{call_sid}/Recording
  Returns 200 + recording_url if ready, 404 if not yet available.

Current approach:
  Wait 45 seconds. Try once. If it's not there, give up silently.

This means:
  - Recordings ready in 10s: we waste 35 seconds of wall time
  - Recordings ready in 60s: we miss them entirely, no retry, no alert
  - We have no idea how many recordings we're silently missing

The Exotel API is poll-friendly — they don't rate-limit the status endpoint.
The information needed to fix this is already available: try, check, sleep
a bit, try again. How many times and with what interval is worth thinking about.

Note: recording upload and LLM analysis are completely independent. The LLM
reads the transcript text, not the audio. There's no reason they have to run
sequentially. What would need to change for them to run in parallel?
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Optional

import httpx

from src.config import settings
from src.services.metrics import metrics_tracker
from src.utils.redis_client import redis_client
from src.services.audit_logger import log_audit_event

logger = logging.getLogger(__name__)


@dataclass
class RecordingFetchResult:
    success: bool
    s3_key: Optional[str]
    attempts: int
    dead_lettered: bool
    error: Optional[str] = None


async def fetch_and_upload_recording(
    interaction_id: str,
    call_sid: str,
    exotel_account_id: str,
    customer_id: str = "unknown-customer",
    campaign_id: str = "unknown-campaign",
    correlation_id: str = "unknown-correlation",
    retry_count: int = 0,
) -> RecordingFetchResult:
    # Recording flow now uses retry/backoff + dead-letter semantics with structured audit hooks.
    """
    Poll Exotel for recording readiness with exponential backoff and upload to S3.
    Never fails silently: all final failures are dead-lettered.
    """
    existing_key = await _get_existing_upload(interaction_id)
    if existing_key:
        logger.info(
            "recording_upload_idempotent_hit",
            extra={"interaction_id": interaction_id, "s3_key": existing_key},
        )
        return RecordingFetchResult(
            success=True,
            s3_key=existing_key,
            attempts=0,
            dead_lettered=False,
        )

    max_retries = max(settings.RECORDING_POLL_MAX_RETRIES, 1)
    delay_seconds = max(settings.RECORDING_POLL_INITIAL_DELAY_SECONDS, 0.1)
    max_delay = max(settings.RECORDING_POLL_MAX_DELAY_SECONDS, delay_seconds)
    backoff_multiplier = max(settings.RECORDING_POLL_BACKOFF_MULTIPLIER, 1.0)

    last_error: Optional[str] = None
    for attempt in range(1, max_retries + 1):
        try:
            recording_url = await _fetch_exotel_recording_url(call_sid, exotel_account_id)
            status = "ready" if recording_url else "not_ready"
            await metrics_tracker.track_recording_poll_attempt(
                interaction_id=interaction_id,
                attempt=attempt,
                delay_seconds=delay_seconds if attempt < max_retries else 0.0,
                status=status,
            )
            logger.info(
                "recording_poll_attempt",
                extra={
                    "interaction_id": interaction_id,
                    "call_sid": call_sid,
                    "attempt": attempt,
                    "max_retries": max_retries,
                    "status": status,
                },
            )
            log_audit_event(
                logger,
                level="info",
                event_name="recording_poll_attempt",
                interaction_id=interaction_id,
                customer_id=customer_id,
                campaign_id=campaign_id,
                processing_stage="recording_polling",
                status=status,
                retry_count=retry_count,
                correlation_id=correlation_id,
                attempt=attempt,
                max_retries=max_retries,
            )

            if recording_url:
                s3_key = await _upload_to_s3(recording_url, interaction_id)
                await _mark_uploaded(interaction_id, s3_key)
                await metrics_tracker.track_recording_poll_success(
                    interaction_id=interaction_id,
                    attempt=attempt,
                    s3_key=s3_key,
                )
                log_audit_event(
                    logger,
                    level="info",
                    event_name="recording_poll_success",
                    interaction_id=interaction_id,
                    customer_id=customer_id,
                    campaign_id=campaign_id,
                    processing_stage="recording_polling",
                    status="completed",
                    retry_count=retry_count,
                    correlation_id=correlation_id,
                    attempt=attempt,
                    s3_key=s3_key,
                )
                return RecordingFetchResult(
                    success=True,
                    s3_key=s3_key,
                    attempts=attempt,
                    dead_lettered=False,
                )
        except Exception as exc:
            last_error = str(exc)
            await metrics_tracker.track_recording_poll_attempt(
                interaction_id=interaction_id,
                attempt=attempt,
                delay_seconds=delay_seconds if attempt < max_retries else 0.0,
                status="error",
            )
            logger.warning(
                "recording_poll_attempt_failed",
                extra={
                    "interaction_id": interaction_id,
                    "call_sid": call_sid,
                    "attempt": attempt,
                    "max_retries": max_retries,
                    "error": last_error,
                },
            )
            log_audit_event(
                logger,
                level="warning",
                event_name="recording_poll_error",
                interaction_id=interaction_id,
                customer_id=customer_id,
                campaign_id=campaign_id,
                processing_stage="recording_polling",
                status="retrying",
                retry_count=retry_count,
                correlation_id=correlation_id,
                attempt=attempt,
                error=last_error,
            )

        if attempt < max_retries:
            await asyncio.sleep(delay_seconds)
            delay_seconds = min(delay_seconds * backoff_multiplier, max_delay)

    terminal_error = last_error or "recording_not_available_after_retries"
    await _enqueue_recording_dead_letter(
        interaction_id=interaction_id,
        call_sid=call_sid,
        exotel_account_id=exotel_account_id,
        attempts=max_retries,
        error=terminal_error,
    )
    await metrics_tracker.track_recording_dead_lettered(
        interaction_id=interaction_id,
        attempts=max_retries,
        error=terminal_error,
    )
    await _emit_recording_alert(interaction_id=interaction_id, error=terminal_error)
    log_audit_event(
        logger,
        level="error",
        event_name="recording_dead_lettered",
        interaction_id=interaction_id,
        customer_id=customer_id,
        campaign_id=campaign_id,
        processing_stage="dead_letter",
        status="dead_lettered",
        retry_count=retry_count,
        correlation_id=correlation_id,
        attempts=max_retries,
        error=terminal_error,
    )
    return RecordingFetchResult(
        success=False,
        s3_key=None,
        attempts=max_retries,
        dead_lettered=True,
        error=terminal_error,
    )


async def _fetch_exotel_recording_url(
    call_sid: str, account_id: str
) -> Optional[str]:
    """
    Hit the Exotel API to get the recording URL for a completed call.

    Returns the recording URL if available, None if not yet ready.
    The 404 case (not yet ready) and the genuine error case (call had no
    recording, e.g., call was never connected) look the same from here —
    both return None. A retry loop would want to handle these differently.
    """
    url = f"https://api.exotel.com/v1/Accounts/{account_id}/Calls/{call_sid}/Recording"

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("recording_url")
            return None
    except httpx.HTTPError:
        return None


async def _upload_to_s3(recording_url: str, interaction_id: str) -> str:
    """
    Download the recording from Exotel's URL and upload to S3.

    In production: stream from recording_url → boto3 upload to S3_BUCKET.
    S3 key format: recordings/{interaction_id}.mp3

    The interaction's recording_s3_key column gets updated after this succeeds.
    If this crashes after the upload but before the DB write, the file is in S3
    but the interaction row doesn't know about it. Currently no reconciliation job.
    """
    s3_key = f"recordings/{interaction_id}.mp3"

    logger.info(
        "recording_uploaded",
        extra={"interaction_id": interaction_id, "s3_key": s3_key},
    )
    return s3_key


def _upload_marker_key(interaction_id: str) -> str:
    return f"postcall:recording:uploaded:{interaction_id}"


async def _get_existing_upload(interaction_id: str) -> Optional[str]:
    return await redis_client.get(_upload_marker_key(interaction_id))


async def _mark_uploaded(interaction_id: str, s3_key: str) -> None:
    await redis_client.set(_upload_marker_key(interaction_id), s3_key, ex=7 * 24 * 3600)


async def _enqueue_recording_dead_letter(
    interaction_id: str,
    call_sid: str,
    exotel_account_id: str,
    attempts: int,
    error: str,
) -> None:
    payload = {
        "interaction_id": interaction_id,
        "call_sid": call_sid,
        "exotel_account_id": exotel_account_id,
        "attempts": attempts,
        "error": error,
        "dead_lettered_at": time.time(),
    }
    await redis_client.rpush(
        settings.RECORDING_DEAD_LETTER_QUEUE_KEY,
        json.dumps(payload),
    )
    logger.error(
        "recording_dead_lettered",
        extra={
            "interaction_id": interaction_id,
            "attempts": attempts,
            "error": error,
            "dead_letter_queue": settings.RECORDING_DEAD_LETTER_QUEUE_KEY,
        },
    )


async def _emit_recording_alert(interaction_id: str, error: str) -> None:
    logger.error(
        "recording_alert_required",
        extra={
            "interaction_id": interaction_id,
            "error": error,
            "alert_hint": "hook_this_event_to_pager_or_ops_channel",
        },
    )
