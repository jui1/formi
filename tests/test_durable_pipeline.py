from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.models.postcall_task import PostCallTaskStatus
from src.tasks import celery_tasks


@pytest.mark.asyncio
async def test_process_interaction_idempotent_skip(monkeypatch):
    payload = {
        "interaction_id": "i-1",
        "session_id": "s-1",
        "lead_id": "l-1",
        "campaign_id": "c-1",
        "customer_id": "cust-1",
        "agent_id": "a-1",
        "call_sid": "call-1",
        "transcript_text": "agent: hi",
        "conversation_data": {"transcript": []},
        "additional_data": {},
        "ended_at": "2026-01-01T00:00:00",
        "exotel_account_id": "ex-1",
    }

    fetch_mock = AsyncMock(return_value=SimpleNamespace(success=True, s3_key="k", attempts=1, dead_lettered=False, error=None))
    metrics_start = AsyncMock()
    mark_running = AsyncMock()
    fetch_task = AsyncMock(return_value=SimpleNamespace(status=PostCallTaskStatus.COMPLETED))

    monkeypatch.setattr(celery_tasks, "fetch_and_upload_recording", fetch_mock)
    monkeypatch.setattr(celery_tasks.metrics_tracker, "track_processing_started", metrics_start)
    monkeypatch.setattr(celery_tasks.durable_postcall_task_store, "fetch_task", fetch_task)
    monkeypatch.setattr(celery_tasks.durable_postcall_task_store, "mark_running", mark_running)

    task = SimpleNamespace(request=SimpleNamespace(id="celery-1"))
    await celery_tasks._process_interaction(task, payload, durable_task_id="d-1")

    fetch_mock.assert_not_awaited()
    mark_running.assert_not_awaited()


@pytest.mark.asyncio
async def test_recovery_requeues_pending_tasks(monkeypatch):
    pending = [
        SimpleNamespace(id="d-1", payload={"interaction_id": "i-1"}, queue_name="postcall_processing"),
        SimpleNamespace(id="d-2", payload={"interaction_id": "i-2"}, queue_name="postcall_processing"),
    ]
    list_pending = AsyncMock(return_value=pending)
    mark_enqueued = AsyncMock()
    apply_async_mock = MagicMock(side_effect=[SimpleNamespace(id="c1"), SimpleNamespace(id="c2")])

    monkeypatch.setattr(celery_tasks.durable_postcall_task_store, "list_pending_for_recovery", list_pending)
    monkeypatch.setattr(celery_tasks.durable_postcall_task_store, "mark_enqueued", mark_enqueued)
    monkeypatch.setattr(celery_tasks.process_interaction_end_background_task_v2, "apply_async", apply_async_mock)

    await celery_tasks._recover_pending_postcall_tasks()

    assert apply_async_mock.call_count == 2
    assert mark_enqueued.await_count == 2
