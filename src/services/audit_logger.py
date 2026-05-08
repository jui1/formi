import json
import logging
from typing import Any, Dict


def log_audit_event(
    logger: logging.Logger,
    *,
    level: str,
    event_name: str,
    interaction_id: str,
    customer_id: str,
    campaign_id: str,
    processing_stage: str,
    status: str,
    retry_count: int,
    correlation_id: str,
    **extra_fields: Any,
) -> None:
    # Shared helper to emit consistent JSON audit records across all pipeline stages.
    payload: Dict[str, Any] = {
        "event_name": event_name,
        "interaction_id": interaction_id,
        "customer_id": customer_id,
        "campaign_id": campaign_id,
        "processing_stage": processing_stage,
        "status": status,
        "retry_count": retry_count,
        "correlation_id": correlation_id,
        **extra_fields,
    }
    message = json.dumps(payload, default=str)
    log_method = getattr(logger, level.lower(), logger.info)
    log_method(message)
