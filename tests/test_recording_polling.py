import pytest
from unittest.mock import AsyncMock

from src.services.recording import fetch_and_upload_recording


@pytest.mark.asyncio
async def test_recording_poll_retries_then_succeeds(monkeypatch):
    fetch_mock = AsyncMock(side_effect=[None, None, "https://example.com/rec.mp3"])
    upload_mock = AsyncMock(return_value="recordings/test-1.mp3")
    sleep_mock = AsyncMock()
    rpush_mock = AsyncMock()
    get_mock = AsyncMock(return_value=None)
    set_mock = AsyncMock()

    monkeypatch.setattr("src.services.recording._fetch_exotel_recording_url", fetch_mock)
    monkeypatch.setattr("src.services.recording._upload_to_s3", upload_mock)
    monkeypatch.setattr("src.services.recording.asyncio.sleep", sleep_mock)
    monkeypatch.setattr("src.services.recording.redis_client.rpush", rpush_mock)
    monkeypatch.setattr("src.services.recording.redis_client.get", get_mock)
    monkeypatch.setattr("src.services.recording.redis_client.set", set_mock)

    result = await fetch_and_upload_recording(
        interaction_id="test-1",
        call_sid="call-1",
        exotel_account_id="acct-1",
    )

    assert result.success is True
    assert result.s3_key == "recordings/test-1.mp3"
    assert result.attempts == 3
    assert result.dead_lettered is False
    assert fetch_mock.await_count == 3
    rpush_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_recording_poll_dead_letters_after_final_failure(monkeypatch):
    fetch_mock = AsyncMock(return_value=None)
    sleep_mock = AsyncMock()
    rpush_mock = AsyncMock()
    get_mock = AsyncMock(return_value=None)
    set_mock = AsyncMock()

    monkeypatch.setattr("src.services.recording._fetch_exotel_recording_url", fetch_mock)
    monkeypatch.setattr("src.services.recording.asyncio.sleep", sleep_mock)
    monkeypatch.setattr("src.services.recording.redis_client.rpush", rpush_mock)
    monkeypatch.setattr("src.services.recording.redis_client.get", get_mock)
    monkeypatch.setattr("src.services.recording.redis_client.set", set_mock)

    result = await fetch_and_upload_recording(
        interaction_id="test-2",
        call_sid="call-2",
        exotel_account_id="acct-2",
    )

    assert result.success is False
    assert result.dead_lettered is True
    assert result.attempts > 0
    rpush_mock.assert_awaited()


@pytest.mark.asyncio
async def test_recording_upload_is_idempotent(monkeypatch):
    get_mock = AsyncMock(return_value="recordings/test-3.mp3")
    fetch_mock = AsyncMock()
    upload_mock = AsyncMock()

    monkeypatch.setattr("src.services.recording.redis_client.get", get_mock)
    monkeypatch.setattr("src.services.recording._fetch_exotel_recording_url", fetch_mock)
    monkeypatch.setattr("src.services.recording._upload_to_s3", upload_mock)

    result = await fetch_and_upload_recording(
        interaction_id="test-3",
        call_sid="call-3",
        exotel_account_id="acct-3",
    )

    assert result.success is True
    assert result.s3_key == "recordings/test-3.mp3"
    assert result.attempts == 0
    fetch_mock.assert_not_awaited()
    upload_mock.assert_not_awaited()
