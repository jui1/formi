import asyncio

import pytest

from src.services.llm_scheduler import (
    BudgetExceededError,
    LLMJobPriority,
    llm_scheduler,
)


@pytest.fixture(autouse=True)
async def reset_scheduler_state():
    await llm_scheduler.reset_for_tests()
    llm_scheduler._max_in_flight = 2
    llm_scheduler._promotion_seconds = 1
    llm_scheduler._request_bucket.capacity = 1000
    llm_scheduler._request_bucket.tokens = 1000
    llm_scheduler._request_bucket.refill_per_second = 1000
    llm_scheduler._token_bucket.capacity = 100000
    llm_scheduler._token_bucket.tokens = 100000
    llm_scheduler._token_bucket.refill_per_second = 100000
    yield
    await llm_scheduler.reset_for_tests()


@pytest.mark.asyncio
async def test_burst_traffic_queues_without_failing():
    async def make_job(index: int):
        await asyncio.sleep(0.01)
        return {"id": index, "usage": {"total_tokens": 200}}

    tasks = [
        asyncio.create_task(
            llm_scheduler.execute(
                customer_id="cust-a",
                campaign_id="camp-a",
                interaction_id=f"i-{i}",
                correlation_id="corr-burst",
                retry_count=0,
                operation_name="burst-test",
                estimated_tokens=200,
                priority=LLMJobPriority.DEFERRABLE,
                coro_factory=lambda i=i: make_job(i),
                token_extractor=lambda res: res["usage"]["total_tokens"],
            )
        )
        for i in range(20)
    ]

    results = await asyncio.gather(*tasks)
    assert len(results) == 20
    assert sorted(item["id"] for item in results) == list(range(20))


@pytest.mark.asyncio
async def test_priority_dispatches_high_before_deferrable():
    completion_order = []

    async def deferrable_job():
        await asyncio.sleep(0.01)
        completion_order.append("deferrable")
        return {"usage": {"total_tokens": 100}}

    async def high_job():
        completion_order.append("high")
        return {"usage": {"total_tokens": 100}}

    low_task = asyncio.create_task(
        llm_scheduler.execute(
            customer_id="cust-a",
            campaign_id="camp-a",
            interaction_id="low-1",
            correlation_id="corr-priority",
            retry_count=0,
            operation_name="priority-test",
            estimated_tokens=100,
            priority=LLMJobPriority.DEFERRABLE,
            coro_factory=deferrable_job,
            token_extractor=lambda res: res["usage"]["total_tokens"],
        )
    )
    high_task = asyncio.create_task(
        llm_scheduler.execute(
            customer_id="cust-a",
            campaign_id="camp-a",
            interaction_id="high-1",
            correlation_id="corr-priority",
            retry_count=0,
            operation_name="priority-test",
            estimated_tokens=100,
            priority=LLMJobPriority.HIGH,
            coro_factory=high_job,
            token_extractor=lambda res: res["usage"]["total_tokens"],
        )
    )

    await asyncio.gather(low_task, high_task)
    assert completion_order[0] == "high"


@pytest.mark.asyncio
async def test_round_robin_prevents_customer_starvation():
    completion_customers = []

    async def run(customer_id: str):
        await asyncio.sleep(0.005)
        completion_customers.append(customer_id)
        return {"usage": {"total_tokens": 120}}

    tasks = []
    for idx in range(8):
        tasks.append(
            asyncio.create_task(
                llm_scheduler.execute(
                    customer_id="cust-a",
                    campaign_id="camp-a",
                    interaction_id=f"a-{idx}",
                    correlation_id="corr-fairness-a",
                    retry_count=0,
                    operation_name="fairness-test",
                    estimated_tokens=120,
                    priority=LLMJobPriority.HIGH,
                    coro_factory=lambda customer_id="cust-a": run(customer_id),
                    token_extractor=lambda res: res["usage"]["total_tokens"],
                )
            )
        )
    for idx in range(3):
        tasks.append(
            asyncio.create_task(
                llm_scheduler.execute(
                    customer_id="cust-b",
                    campaign_id="camp-b",
                    interaction_id=f"b-{idx}",
                    correlation_id="corr-fairness-b",
                    retry_count=0,
                    operation_name="fairness-test",
                    estimated_tokens=120,
                    priority=LLMJobPriority.HIGH,
                    coro_factory=lambda customer_id="cust-b": run(customer_id),
                    token_extractor=lambda res: res["usage"]["total_tokens"],
                )
            )
        )

    await asyncio.gather(*tasks)
    # Customer B should appear early in completion order even during A burst.
    assert "cust-b" in completion_customers[:6]


@pytest.mark.asyncio
async def test_per_customer_budget_enforced():
    llm_scheduler._customer_consumed_tokens["budget-cust"] = 900

    # Monkey patch budget for deterministic unit test.
    llm_scheduler._customer_budget = lambda _customer_id: 1000  # type: ignore[assignment]

    async def job():
        return {"usage": {"total_tokens": 200}}

    with pytest.raises(BudgetExceededError):
        await llm_scheduler.execute(
            customer_id="budget-cust",
            campaign_id="camp-budget",
            interaction_id="budget-1",
            correlation_id="corr-budget",
            retry_count=0,
            operation_name="budget-test",
            estimated_tokens=200,
            priority=LLMJobPriority.HIGH,
            coro_factory=job,
            token_extractor=lambda res: res["usage"]["total_tokens"],
        )
