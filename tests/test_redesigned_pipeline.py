import asyncio
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.llm_scheduler import LLMJobPriority, llm_scheduler, BudgetExceededError
from src.services.post_call_processor import PostCallContext, PostCallProcessor
from src.services.recording import fetch_and_upload_recording
from src.tasks import celery_tasks


@pytest.fixture(autouse=True)
async def reset_scheduler_between_tests():
    await llm_scheduler.reset_for_tests()
    yield
    await llm_scheduler.reset_for_tests()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_burst_1000_calls_queues_and_respects_capacity(requires_local_docker_services):
    # Simulate tight provider capacity and verify scheduler throttles dispatch.
    llm_scheduler._max_in_flight = 1000
    llm_scheduler._request_bucket.capacity = 50
    llm_scheduler._request_bucket.tokens = 50
    llm_scheduler._request_bucket.refill_per_second = 0
    llm_scheduler._token_bucket.capacity = 10_000_000
    llm_scheduler._token_bucket.tokens = 10_000_000
    llm_scheduler._token_bucket.refill_per_second = 0

    started = 0
    release = asyncio.Event()

    async def job():
        nonlocal started
        started += 1
        await release.wait()
        return {"usage": {"total_tokens": 100}}

    tasks = [
        asyncio.create_task(
            llm_scheduler.execute(
                customer_id=f"cust-{i % 10}",
                campaign_id=f"camp-{i % 5}",
                interaction_id=f"int-{i}",
                correlation_id=f"corr-{i}",
                retry_count=0,
                operation_name="burst",
                estimated_tokens=100,
                priority=LLMJobPriority.DEFERRABLE,
                coro_factory=job,
                token_extractor=lambda res: res["usage"]["total_tokens"],
            )
        )
        for i in range(1000)
    ]

    await asyncio.sleep(0.1)
    # No more than request bucket capacity should have started.
    assert started <= 50
    assert llm_scheduler.queue_depth() >= 900

    release.set()
    # Complete the started tasks; cancel remaining queued tasks to finish test quickly.
    await asyncio.sleep(0.05)
    pending = [t for t in tasks if not t.done()]
    for task in pending:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_customer_budget_isolation_between_a_and_b():
    llm_scheduler._max_in_flight = 10
    llm_scheduler._request_bucket.capacity = 1000
    llm_scheduler._request_bucket.tokens = 1000
    llm_scheduler._request_bucket.refill_per_second = 1000
    llm_scheduler._token_bucket.capacity = 1000
    llm_scheduler._token_bucket.tokens = 1000
    llm_scheduler._token_bucket.refill_per_second = 1000

    llm_scheduler._customer_budget = lambda customer_id: 100 if customer_id == "A" else 1000  # type: ignore[assignment]
    llm_scheduler._customer_consumed_tokens["A"] = 90

    async def ok_job():
        return {"usage": {"total_tokens": 20}}

    with pytest.raises(BudgetExceededError):
        await llm_scheduler.execute(
            customer_id="A",
            campaign_id="camp-a",
            interaction_id="ia-1",
            correlation_id="corr-a",
            retry_count=0,
            operation_name="budget-a",
            estimated_tokens=20,
            priority=LLMJobPriority.HIGH,
            coro_factory=ok_job,
            token_extractor=lambda res: res["usage"]["total_tokens"],
        )

    result_b = await llm_scheduler.execute(
        customer_id="B",
        campaign_id="camp-b",
        interaction_id="ib-1",
        correlation_id="corr-b",
        retry_count=0,
        operation_name="budget-b",
        estimated_tokens=20,
        priority=LLMJobPriority.HIGH,
        coro_factory=ok_job,
        token_extractor=lambda res: res["usage"]["total_tokens"],
    )
    assert result_b["usage"]["total_tokens"] == 20


@pytest.mark.asyncio
@pytest.mark.integration
async def test_worker_restart_recovery_requeues_pending_tasks(requires_local_docker_services):
    pending = [
        SimpleNamespace(
            id="d-1",
            payload={
                "interaction_id": "i-1",
                "customer_id": "cust-1",
                "campaign_id": "camp-1",
            },
            queue_name="postcall_processing",
        )
    ]
    list_pending = AsyncMock(return_value=pending)
    mark_enqueued = AsyncMock()
    apply_async = MagicMock(return_value=SimpleNamespace(id="celery-recovered-1"))

    celery_tasks.durable_postcall_task_store.list_pending_for_recovery = list_pending
    celery_tasks.durable_postcall_task_store.mark_enqueued = mark_enqueued
    celery_tasks.process_interaction_end_background_task_v2.apply_async = apply_async

    await celery_tasks._recover_pending_postcall_tasks()

    assert apply_async.call_count == 1
    mark_enqueued.assert_awaited_once()


@pytest.mark.asyncio
async def test_recording_polling_retries_with_backoff(monkeypatch):
    fetch_mock = AsyncMock(side_effect=[None, None, "https://example.com/file.mp3"])
    upload_mock = AsyncMock(return_value="recordings/int-1.mp3")
    sleep_mock = AsyncMock()
    monkeypatch.setattr("src.services.recording._fetch_exotel_recording_url", fetch_mock)
    monkeypatch.setattr("src.services.recording._upload_to_s3", upload_mock)
    monkeypatch.setattr("src.services.recording.asyncio.sleep", sleep_mock)
    monkeypatch.setattr("src.services.recording.redis_client.get", AsyncMock(return_value=None))
    monkeypatch.setattr("src.services.recording.redis_client.set", AsyncMock())
    monkeypatch.setattr("src.services.recording.redis_client.rpush", AsyncMock())

    result = await fetch_and_upload_recording(
        interaction_id="int-1",
        call_sid="call-1",
        exotel_account_id="acct-1",
        customer_id="cust-1",
        campaign_id="camp-1",
        correlation_id="corr-1",
        retry_count=0,
    )
    assert result.success is True
    assert result.attempts == 3
    assert sleep_mock.await_count == 2


@pytest.mark.asyncio
async def test_short_transcript_skips_llm_processing(monkeypatch):
    payload = {
        "interaction_id": "int-short",
        "session_id": "sess-1",
        "lead_id": "lead-1",
        "campaign_id": "camp-1",
        "customer_id": "cust-1",
        "agent_id": "agent-1",
        "call_sid": "call-short",
        "transcript_text": "agent: hi\ncustomer: wrong number",
        "conversation_data": {"transcript": [{"role": "agent"}, {"role": "customer"}]},
        "additional_data": {},
        "ended_at": datetime.utcnow().isoformat(),
        "exotel_account_id": "acct-1",
        "skip_llm": True,
        "correlation_id": "corr-short",
    }

    recording_mock = AsyncMock(
        return_value=SimpleNamespace(
            success=True, s3_key="recordings/int-short.mp3", attempts=1, dead_lettered=False, error=None
        )
    )
    llm_mock = AsyncMock()
    signal_mock = AsyncMock()
    lead_mock = AsyncMock()
    metrics_start_mock = AsyncMock()
    metrics_done_mock = AsyncMock()

    monkeypatch.setattr(celery_tasks, "fetch_and_upload_recording", recording_mock)
    monkeypatch.setattr(celery_tasks.PostCallProcessor, "process_post_call", llm_mock)
    monkeypatch.setattr(celery_tasks, "trigger_signal_jobs", signal_mock)
    monkeypatch.setattr(celery_tasks, "update_lead_stage", lead_mock)
    monkeypatch.setattr(celery_tasks.metrics_tracker, "track_processing_started", metrics_start_mock)
    monkeypatch.setattr(celery_tasks.metrics_tracker, "track_processing_completed", metrics_done_mock)
    monkeypatch.setattr(celery_tasks.durable_postcall_task_store, "fetch_task", AsyncMock(return_value=None))
    monkeypatch.setattr(celery_tasks.durable_postcall_task_store, "mark_running", AsyncMock())
    monkeypatch.setattr(celery_tasks.durable_postcall_task_store, "mark_completed", AsyncMock())

    fake_task = SimpleNamespace(request=SimpleNamespace(id="celery-1", retries=0))
    await celery_tasks._process_interaction(fake_task, payload, durable_task_id="durable-1")

    llm_mock.assert_not_awaited()
    signal_mock.assert_awaited_once()
    lead_mock.assert_awaited_once()
    metrics_done_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_structured_logs_emitted_for_failure_paths(caplog, assert_required_audit_fields, monkeypatch):
    # Force recording dead-letter path and inspect JSON audit logs.
    monkeypatch.setattr("src.services.recording._fetch_exotel_recording_url", AsyncMock(return_value=None))
    monkeypatch.setattr("src.services.recording.asyncio.sleep", AsyncMock())
    monkeypatch.setattr("src.services.recording.redis_client.get", AsyncMock(return_value=None))
    monkeypatch.setattr("src.services.recording.redis_client.set", AsyncMock())
    monkeypatch.setattr("src.services.recording.redis_client.rpush", AsyncMock())

    await fetch_and_upload_recording(
        interaction_id="int-fail",
        call_sid="call-fail",
        exotel_account_id="acct-fail",
        customer_id="cust-fail",
        campaign_id="camp-fail",
        correlation_id="corr-fail",
        retry_count=2,
    )

    audit_json_payloads = []
    for record in caplog.records:
        try:
            parsed = json.loads(record.getMessage())
            if isinstance(parsed, dict) and "processing_stage" in parsed:
                audit_json_payloads.append(parsed)
        except json.JSONDecodeError:
            continue

    assert audit_json_payloads, "Expected structured audit JSON logs for failure path"
    for payload in audit_json_payloads:
        assert_required_audit_fields(payload)


@pytest.mark.asyncio
async def test_priority_jobs_before_deferred_jobs():
    llm_scheduler._max_in_flight = 1
    llm_scheduler._request_bucket.capacity = 100
    llm_scheduler._request_bucket.tokens = 100
    llm_scheduler._request_bucket.refill_per_second = 100
    llm_scheduler._token_bucket.capacity = 10000
    llm_scheduler._token_bucket.tokens = 10000
    llm_scheduler._token_bucket.refill_per_second = 10000

    completion_order = []
    gate = asyncio.Event()

    async def deferred_job():
        await gate.wait()
        completion_order.append("deferred")
        return {"usage": {"total_tokens": 10}}

    async def priority_job():
        completion_order.append("priority")
        return {"usage": {"total_tokens": 10}}

    deferred_task = asyncio.create_task(
        llm_scheduler.execute(
            customer_id="cust-1",
            campaign_id="camp-1",
            interaction_id="int-deferred",
            correlation_id="corr-priority",
            retry_count=0,
            operation_name="deferred",
            estimated_tokens=10,
            priority=LLMJobPriority.DEFERRABLE,
            coro_factory=deferred_job,
            token_extractor=lambda res: res["usage"]["total_tokens"],
        )
    )
    await asyncio.sleep(0.01)
    priority_task = asyncio.create_task(
        llm_scheduler.execute(
            customer_id="cust-1",
            campaign_id="camp-1",
            interaction_id="int-priority",
            correlation_id="corr-priority",
            retry_count=0,
            operation_name="priority",
            estimated_tokens=10,
            priority=LLMJobPriority.HIGH,
            coro_factory=priority_job,
            token_extractor=lambda res: res["usage"]["total_tokens"],
        )
    )

    await asyncio.sleep(0.02)
    gate.set()
    await asyncio.gather(deferred_task, priority_task)

    assert completion_order[0] == "priority"
