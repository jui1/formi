import json
import os
import pytest
import pytest_asyncio
import socket
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from src.services.post_call_processor import PostCallContext
from datetime import datetime


FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_transcripts():
    with open(FIXTURES_DIR / "sample_transcripts.json") as f:
        return json.load(f)["transcripts"]


@pytest.fixture
def make_post_call_context(sample_transcripts):
    def _factory(transcript_key: str = "rebook_confirmed", **overrides):
        transcript_data = sample_transcripts[transcript_key]
        transcript = transcript_data["transcript"]
        transcript_text = "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in transcript
        )

        defaults = {
            "interaction_id": "test-interaction-001",
            "session_id": "test-session-001",
            "lead_id": "test-lead-001",
            "campaign_id": "test-campaign-001",
            "customer_id": "test-customer-001",
            "agent_id": "test-agent-001",
            "call_sid": "test-call-sid-001",
            "transcript_text": transcript_text,
            "conversation_data": {"transcript": transcript},
            "additional_data": {},
            "ended_at": datetime.utcnow(),
            "exotel_account_id": "test-exotel-account",
        }
        defaults.update(overrides)
        return PostCallContext(**defaults)

    return _factory


@pytest.fixture
def mock_redis():
    redis = AsyncMock()
    redis.get = AsyncMock(return_value=None)
    redis.set = AsyncMock()
    redis.incr = AsyncMock(return_value=1)
    redis.decr = AsyncMock(return_value=0)
    redis.expire = AsyncMock()
    redis.rpush = AsyncMock()
    redis.lpop = AsyncMock(return_value=None)
    redis.llen = AsyncMock(return_value=0)
    redis.hset = AsyncMock()
    redis.hget = AsyncMock(return_value=None)
    redis.pipeline = MagicMock()
    return redis


@pytest.fixture
def assert_required_audit_fields():
    required_fields = {
        "interaction_id",
        "customer_id",
        "campaign_id",
        "processing_stage",
        "status",
        "retry_count",
        "correlation_id",
    }

    def _assert(payload: dict):
        missing = required_fields - set(payload.keys())
        assert not missing, f"Missing required audit fields: {missing}"

    return _assert


def _is_port_open(host: str, port: int, timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture
def requires_local_docker_services():
    """
    Guard integration tests to local docker-compose infra (Postgres + Redis).
    """
    if not (_is_port_open("127.0.0.1", 5432) and _is_port_open("127.0.0.1", 6379)):
        pytest.skip("Local docker-compose services (Postgres/Redis) are not running")
