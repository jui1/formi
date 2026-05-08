import asyncio
import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Deque, Dict, Optional, TypeVar

from src.config import settings
from src.services.audit_logger import log_audit_event

logger = logging.getLogger(__name__)

T = TypeVar("T")


class LLMJobPriority(str, Enum):
    HIGH = "high"
    DEFERRABLE = "deferrable"


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class _Bucket:
    capacity: float
    refill_per_second: float
    tokens: float
    updated_at: float = field(default_factory=time.monotonic)

    def refill(self) -> None:
        now = time.monotonic()
        elapsed = max(now - self.updated_at, 0.0)
        self.tokens = min(self.capacity, self.tokens + (elapsed * self.refill_per_second))
        self.updated_at = now

    def can_consume(self, amount: float) -> bool:
        self.refill()
        return self.tokens >= amount

    def consume(self, amount: float) -> None:
        self.refill()
        self.tokens = max(0.0, self.tokens - amount)


@dataclass
class _QueuedJob:
    customer_id: str
    interaction_id: str
    operation_name: str
    estimated_tokens: int
    priority: LLMJobPriority
    coro_factory: Callable[[], Awaitable[Any]]
    token_extractor: Optional[Callable[[Any], int]]
    created_at: float
    future: asyncio.Future
    campaign_id: str
    correlation_id: str
    retry_count: int


class LLMScheduler:
    """
    Shared in-process admission and scheduling controller for LLM calls.

    Guarantees:
    - Enforces global RPM and TPM with token buckets before dispatch.
    - Enforces per-customer token budgets.
    - Queues excess traffic instead of failing immediately.
    - Supports high-priority and deferrable jobs.
    - Uses round-robin customer selection to avoid starvation.
    """
    # Central scheduler added to control rate limits, fairness, and customer budgets.

    def __init__(self) -> None:
        rpm = max(settings.LLM_REQUESTS_PER_MINUTE, 1)
        tpm = max(settings.LLM_TOKENS_PER_MINUTE, 1)

        self._request_bucket = _Bucket(
            capacity=float(rpm),
            refill_per_second=float(rpm) / 60.0,
            tokens=float(rpm),
        )
        self._token_bucket = _Bucket(
            capacity=float(tpm),
            refill_per_second=float(tpm) / 60.0,
            tokens=float(tpm),
        )

        self._max_in_flight = max(settings.LLM_SCHEDULER_MAX_IN_FLIGHT, 1)
        self._promotion_seconds = max(settings.LLM_DEFERRABLE_PROMOTION_SECONDS, 1)
        self._loop_sleep_seconds = max(settings.LLM_SCHEDULER_LOOP_SLEEP_MS, 10) / 1000.0

        self._high_queues: Dict[str, Deque[_QueuedJob]] = defaultdict(deque)
        self._deferrable_queues: Dict[str, Deque[_QueuedJob]] = defaultdict(deque)
        self._customer_order: Deque[str] = deque()
        self._known_customers: set[str] = set()
        self._customer_consumed_tokens: Dict[str, int] = defaultdict(int)

        self._in_flight = 0
        self._lock = asyncio.Lock()
        self._work_event = asyncio.Event()
        self._run_task: Optional[asyncio.Task] = None

    async def execute(
        self,
        *,
        customer_id: str,
        campaign_id: str,
        interaction_id: str,
        correlation_id: str,
        retry_count: int,
        operation_name: str,
        estimated_tokens: int,
        priority: LLMJobPriority,
        coro_factory: Callable[[], Awaitable[T]],
        token_extractor: Optional[Callable[[Any], int]] = None,
    ) -> T:
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        job = _QueuedJob(
            customer_id=customer_id,
            interaction_id=interaction_id,
            operation_name=operation_name,
            estimated_tokens=max(estimated_tokens, 1),
            priority=priority,
            coro_factory=coro_factory,
            token_extractor=token_extractor,
            created_at=time.monotonic(),
            future=future,
            campaign_id=campaign_id,
            correlation_id=correlation_id,
            retry_count=retry_count,
        )

        async with self._lock:
            self._enqueue(job)
            if self._run_task is None or self._run_task.done():
                self._run_task = asyncio.create_task(self._scheduler_loop())
            self._work_event.set()

        self._log_decision(
            "queued",
            job,
            queue_depth=self.queue_depth(),
            in_flight=self._in_flight,
        )
        return await future

    def queue_depth(self) -> int:
        total = 0
        for queue in self._high_queues.values():
            total += len(queue)
        for queue in self._deferrable_queues.values():
            total += len(queue)
        return total

    def get_customer_consumed_tokens(self, customer_id: str) -> int:
        return self._customer_consumed_tokens.get(customer_id, 0)

    async def reset_for_tests(self) -> None:
        async with self._lock:
            self._high_queues.clear()
            self._deferrable_queues.clear()
            self._customer_order.clear()
            self._known_customers.clear()
            self._customer_consumed_tokens.clear()
            self._in_flight = 0
            if self._run_task and not self._run_task.done():
                self._run_task.cancel()
                try:
                    await self._run_task
                except asyncio.CancelledError:
                    pass
            self._run_task = None
            rpm = max(settings.LLM_REQUESTS_PER_MINUTE, 1)
            tpm = max(settings.LLM_TOKENS_PER_MINUTE, 1)
            self._request_bucket = _Bucket(
                capacity=float(rpm),
                refill_per_second=float(rpm) / 60.0,
                tokens=float(rpm),
            )
            self._token_bucket = _Bucket(
                capacity=float(tpm),
                refill_per_second=float(tpm) / 60.0,
                tokens=float(tpm),
            )

    def _enqueue(self, job: _QueuedJob) -> None:
        if job.customer_id not in self._known_customers:
            self._known_customers.add(job.customer_id)
            self._customer_order.append(job.customer_id)

        if job.priority == LLMJobPriority.HIGH:
            self._high_queues[job.customer_id].append(job)
        else:
            self._deferrable_queues[job.customer_id].append(job)

    async def _scheduler_loop(self) -> None:
        while True:
            await self._work_event.wait()
            await self._promote_aged_jobs()
            dispatched = 0

            async with self._lock:
                while self._in_flight < self._max_in_flight:
                    job = self._pick_schedulable_job()
                    if not job:
                        break

                    if self._budget_exceeded(job.customer_id, job.estimated_tokens):
                        if not job.future.done():
                            job.future.set_exception(
                                BudgetExceededError(
                                    f"Customer {job.customer_id} exhausted LLM token budget"
                                )
                            )
                        self._log_decision(
                            "budget_rejected",
                            job,
                            customer_tokens=self.get_customer_consumed_tokens(
                                job.customer_id
                            ),
                            customer_budget=self._customer_budget(job.customer_id),
                        )
                        continue

                    self._request_bucket.consume(1.0)
                    self._token_bucket.consume(float(job.estimated_tokens))
                    self._customer_consumed_tokens[job.customer_id] += job.estimated_tokens
                    self._in_flight += 1
                    dispatched += 1
                    asyncio.create_task(self._run_job(job))

                    self._log_decision(
                        "dispatched",
                        job,
                        in_flight=self._in_flight,
                        queue_depth=self.queue_depth(),
                        request_tokens_remaining=round(self._request_bucket.tokens, 2),
                        token_tokens_remaining=round(self._token_bucket.tokens, 2),
                    )

                should_sleep = self._in_flight > 0 or self.queue_depth() > 0
                if self.queue_depth() == 0 and self._in_flight == 0:
                    self._work_event.clear()

            if dispatched == 0 and should_sleep:
                await asyncio.sleep(self._loop_sleep_seconds)

    async def _run_job(self, job: _QueuedJob) -> None:
        try:
            result = await job.coro_factory()
            actual_tokens = (
                max(job.token_extractor(result), 0)
                if job.token_extractor
                else job.estimated_tokens
            )

            if actual_tokens < job.estimated_tokens:
                self._customer_consumed_tokens[job.customer_id] -= (
                    job.estimated_tokens - actual_tokens
                )
                self._token_bucket.tokens = min(
                    self._token_bucket.capacity,
                    self._token_bucket.tokens + float(job.estimated_tokens - actual_tokens),
                )
            elif actual_tokens > job.estimated_tokens:
                delta = actual_tokens - job.estimated_tokens
                self._customer_consumed_tokens[job.customer_id] += delta

            if not job.future.done():
                job.future.set_result(result)
            self._log_decision(
                "completed",
                job,
                actual_tokens=actual_tokens,
                in_flight=max(self._in_flight - 1, 0),
            )
        except Exception as exc:
            # Refund estimated tokens for failed jobs.
            self._customer_consumed_tokens[job.customer_id] -= job.estimated_tokens
            self._token_bucket.tokens = min(
                self._token_bucket.capacity,
                self._token_bucket.tokens + float(job.estimated_tokens),
            )
            if not job.future.done():
                job.future.set_exception(exc)
            self._log_decision(
                "failed",
                job,
                error=str(exc),
                in_flight=max(self._in_flight - 1, 0),
            )
        finally:
            async with self._lock:
                self._in_flight = max(0, self._in_flight - 1)
                if self.queue_depth() > 0:
                    self._work_event.set()
                elif self._in_flight == 0:
                    self._work_event.clear()

    def _pick_schedulable_job(self) -> Optional[_QueuedJob]:
        if not self._customer_order:
            return None

        customer_count = len(self._customer_order)
        for _ in range(customer_count):
            customer_id = self._customer_order[0]
            self._customer_order.rotate(-1)

            high_queue = self._high_queues.get(customer_id)
            def_queue = self._deferrable_queues.get(customer_id)
            candidate = None
            if high_queue and len(high_queue) > 0:
                candidate = high_queue[0]
            elif def_queue and len(def_queue) > 0:
                candidate = def_queue[0]

            if not candidate:
                continue

            if not self._request_bucket.can_consume(1.0):
                return None
            if not self._token_bucket.can_consume(float(candidate.estimated_tokens)):
                continue

            if candidate.priority == LLMJobPriority.HIGH:
                return high_queue.popleft()
            return def_queue.popleft()
        return None

    async def _promote_aged_jobs(self) -> None:
        now = time.monotonic()
        for customer_id, queue in self._deferrable_queues.items():
            while queue and (now - queue[0].created_at) >= self._promotion_seconds:
                promoted = queue.popleft()
                promoted.priority = LLMJobPriority.HIGH
                self._high_queues[customer_id].append(promoted)
                self._log_decision("promoted", promoted)

    def _customer_budget(self, customer_id: str) -> int:
        custom_budget = settings.LLM_CUSTOMER_TOKEN_BUDGETS.get(customer_id)
        if isinstance(custom_budget, int) and custom_budget > 0:
            return custom_budget
        return max(settings.LLM_DEFAULT_CUSTOMER_TOKEN_BUDGET, 1)

    def _budget_exceeded(self, customer_id: str, estimated_tokens: int) -> bool:
        return (
            self.get_customer_consumed_tokens(customer_id) + estimated_tokens
            > self._customer_budget(customer_id)
        )

    def _log_decision(self, decision: str, job: _QueuedJob, **kwargs: Any) -> None:
        log_audit_event(
            logger,
            level="info",
            event_name="llm_scheduling_decision",
            interaction_id=job.interaction_id,
            customer_id=job.customer_id,
            campaign_id=job.campaign_id,
            processing_stage="llm_scheduling",
            status=decision,
            retry_count=job.retry_count,
            correlation_id=job.correlation_id,
            operation_name=job.operation_name,
            priority=job.priority.value,
            estimated_tokens=job.estimated_tokens,
            queue_age_ms=int((time.monotonic() - job.created_at) * 1000),
            **kwargs,
        )


llm_scheduler = LLMScheduler()
