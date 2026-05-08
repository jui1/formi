# Post-Call Processing Pipeline — Design Document

**Author:** Jui Mandal  
**Date:** 2026-05-07

---

## 1. Assumptions

1. Peak load is up to `100,000` completed calls per campaign window, and multiple customers can spike at the same time.
2. LLM provider limits are hard (`RPM` + `TPM`) and return `429` with optional `Retry-After`.
3. At-least-once async processing is acceptable if each stage is idempotent.
4. PostgreSQL is the durable source of truth; Redis is acceptable for transient queues/counters but not as sole durability.
5. Not all calls are equally urgent: a stage/disposition signal is enough for fast-path actions, while full extraction can be deferred.
6. Recording availability from Exotel is eventually consistent; delayed availability is normal.
7. The existing webhook contract should remain compatible to avoid dialer integration breakage.
8. SLA targets: P95 fast-stage outcome <= 2 minutes, P95 full enrichment <= 10 minutes at peak.

---

## 2. Problem Diagnosis

The original pipeline failed at scale for six reasons:

- **No rate-aware admission:** LLM calls fired directly from worker path without enforcing `RPM/TPM`, causing `429` bursts.
- **Single-queue contention:** all tenants and all call types shared one queue, causing noisy-neighbor starvation.
- **Non-durable side effects:** `asyncio.create_task` in API path could be lost on API restart.
- **Recording latency bug:** fixed `sleep(45)` caused avoidable delay for fast recordings and silent misses for late recordings.
- **Retry ambiguity:** dual retry paths (Celery + custom Redis retry queue) created duplicate execution and poor visibility.
- **Poor auditability:** no uniform correlation fields across stages made root-cause analysis slow and incomplete.

At 100k-call scale, these problems amplify each other (backlog -> retries -> quota pressure -> more retries).

---

## 3. Architecture Overview

```
POST /api/v1/session/{sid}/interaction/{iid}/end
            |
            v
   FastAPI endpoint (webhook)
   - update interaction status
   - create durable task record (Postgres)
   - enqueue Celery task with durable_task_id + correlation_id
            |
            v
   Celery worker (durable orchestration)
   - mark RUNNING in durable table
   - recording polling with exponential backoff
   - LLM scheduling via shared admission controller (RPM/TPM + budget + priority/fairness)
   - downstream CRM/signal dispatch
   - mark COMPLETED / RETRYING / DEAD_LETTER
            |
            v
   Postgres audit + task state + retry visibility
```

### Key design decisions

1. Replaced fire-and-forget API tasks with durable DB-backed task state transitions.
2. Added centralized LLM scheduler (token buckets + per-customer fairness + budgeting).
3. Added robust recording poller with retries/backoff and dead-letter path.
4. Enforced structured JSON audit events with correlation context in each critical stage.

---

## 4. Rate Limit Management

### How you track rate limit usage

- Implemented in `src/services/llm_scheduler.py`.
- Two token buckets:
  - request bucket for `LLM_REQUESTS_PER_MINUTE`
  - token bucket for `LLM_TOKENS_PER_MINUTE`
- Estimated tokens are reserved at dispatch; reconciled with actual usage on completion.

### How you decide what to process now vs. defer

- Jobs include priority (`high` vs `deferrable`).
- Scheduler dispatches high-priority first.
- Deferrable jobs can be promoted after wait threshold (`LLM_DEFERRABLE_PROMOTION_SECONDS`).
- Round-robin customer queueing prevents one customer from monopolizing dispatch slots.

### What happens when the limit is hit (recovery, not crash)

- Jobs remain queued in scheduler instead of immediate provider calls.
- Admission waits for bucket refill and dispatches when capacity is available.
- Retries use backoff and durable task status transitions (`RETRYING`) for visibility.

---

## 5. Per-Customer Token Budgeting

- Capacity is allocated by per-customer budget policy (`LLM_DEFAULT_CUSTOMER_TOKEN_BUDGET` + optional per-customer overrides).
- Guarantee: customer with reserved budget is not blocked by another customer exhausting theirs.
- If budget is exceeded:
  - scheduler raises budget-rejected decision
  - task moves through retry/dead-letter policy depending on workflow policy.
- Unallocated headroom is usable by active customers through shared global token bucket when available.

---

## 6. Differentiated Processing

- Mechanism is hybrid:
  - business-provided priority flag (`additional_data.postcall_priority`)
  - transcript-based short-call gate (`skip_llm`) for low-value calls.
- Short transcripts skip expensive LLM analysis and still execute durable downstream stage updates.
- High-priority calls are admitted sooner by scheduler; deferrable calls are processed when capacity allows.

This balances business urgency with cost/rate constraints.

---

## 7. Recording Pipeline

Replaced `asyncio.sleep(45)` with exponential polling in `src/services/recording.py`:

- Configurable:
  - max retries
  - initial delay
  - max delay
  - backoff multiplier
- Every polling attempt emits structured audit + metrics event.
- Upload is idempotent via Redis marker key (`postcall:recording:uploaded:{interaction_id}`).
- Final failure emits dead-letter event + alert hook (`recording_alert_required`) and is never silent.

On-call view of failure now includes attempt count, error, correlation id, and dead-letter record.

---

## 8. Reliability & Durability

- Added durable task model (`postcall_tasks`) with explicit states:
  `PENDING`, `ENQUEUED`, `RUNNING`, `RETRYING`, `COMPLETED`, `DEAD_LETTER`.
- Added durable audit table (`postcall_task_audit_events`) for transition history.
- Recovery task (`recover_pending_postcall_tasks`) re-enqueues `PENDING/ENQUEUE_FAILED` tasks.
- Worker enforces idempotent skip when task already marked `COMPLETED`.
- Retry and dead-letter outcomes are visible in DB and logs, not only transient queue state.

---

## 9. Auditability & Observability

### What you log (and what fields every log event includes)

Structured JSON via `src/services/audit_logger.py` with required fields:

- `interaction_id`
- `customer_id`
- `campaign_id`
- `processing_stage`
- `status`
- `retry_count`
- `correlation_id`

Key events logged: webhook received, task queued, recording polling attempts, LLM scheduling decisions, retry scheduling, CRM dispatch, failures, dead-letter.

### Alert conditions

1. Dead-letter growth above threshold per stage.
2. Recording polling failure ratio spike.
3. No successful post-call completions over rolling window.
4. Sustained scheduler queue depth / age above SLA.
5. Repeated retry exhaustion for same customer/campaign.

---

## 10. Data Model

Schema additions used by redesigned pipeline:

```sql
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS postcall_tasks (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  interaction_id VARCHAR(64) NOT NULL,
  session_id VARCHAR(64) NOT NULL,
  customer_id VARCHAR(64) NOT NULL,
  campaign_id VARCHAR(64) NOT NULL,
  status VARCHAR(32) NOT NULL,
  queue_name VARCHAR(128) NOT NULL DEFAULT 'postcall_processing',
  payload JSONB NOT NULL,
  retry_count INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  idempotency_key VARCHAR(255) NOT NULL UNIQUE,
  celery_task_id VARCHAR(255),
  created_at TIMESTAMPTZ DEFAULT NOW(),
  updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_postcall_tasks_interaction_id ON postcall_tasks(interaction_id);
CREATE INDEX IF NOT EXISTS idx_postcall_tasks_status ON postcall_tasks(status);
CREATE INDEX IF NOT EXISTS idx_postcall_tasks_celery_task_id ON postcall_tasks(celery_task_id);

CREATE TABLE IF NOT EXISTS postcall_task_audit_events (
  id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  task_id UUID NOT NULL,
  interaction_id VARCHAR(64) NOT NULL,
  event_type VARCHAR(64) NOT NULL,
  from_status VARCHAR(32),
  to_status VARCHAR(32),
  event_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ DEFAULT NOW()
);
```

---

## 11. Security

- Sensitive data: transcript text, call metadata, lead PII, recording links/keys.
- Controls:
  - TLS in transit (app/DB/Redis/provider).
  - Secrets in environment/secret manager, not source.
  - Role-based access and least-privilege service accounts.
  - Structured logs avoid raw sensitive payload dumps where possible.
  - Audit trail retained for incident and compliance investigation.

---

## 12. API Interface

The external endpoint contract remains unchanged:

- `POST /api/v1/session/{session_id}/interaction/{interaction_id}/end`

Reason: preserve compatibility with telephony provider and dialer integration while moving reliability improvements behind the API boundary.  
Internal payload now carries `correlation_id` and `skip_llm` for durable orchestration.

---

## 13. Trade-offs & Alternatives Considered

| Option | Why Considered | Why Rejected / What You Chose Instead |
|--------|---------------|--------------------------------------|
| Keep `asyncio.create_task` side effects | Fast to keep existing path | Rejected: non-durable; lost on API restart |
| Keep single queue with more workers | Simpler operationally | Rejected: noisy-neighbor starvation remains |
| Global circuit freeze model | Easy throttle | Rejected: binary and business-disruptive |
| One-shot recording fetch | Lowest complexity | Rejected: silent misses and poor reliability |
| Native DB enum for task status | Strong typing in DB | Rejected in current setup due to migration friction; used string-backed enum for compatibility |

---

## 14. Known Weaknesses

1. Durable state currently depends on manual schema creation; migrations should be automated.
2. Redis is still used for some retry/dead-letter paths; full outbox + broker durability is a next step.
3. CRM/signal dispatch is mocked; real downstream idempotency contracts need hardening.
4. Alert hooks are log-based placeholders; production paging integration still needed.

---

## 15. What I Would Do With More Time

1. Add Alembic migrations and startup migration checks to prevent schema drift.
2. Replace remaining Redis retry paths with unified durable retry/DLQ orchestration.
3. Add OpenTelemetry traces across API -> Celery -> DB -> external providers.
4. Add replay tooling for dead-letter tasks with operator-safe controls.
5. Harden budget policies (tiered quotas, burst credits, and hourly burn alerts).
