import asyncio

import pytest

from api.services.worker_sync import manager as manager_module
from api.services.worker_sync.manager import WorkerSyncManager
from api.services.worker_sync.protocol import WorkerSyncEvent


class FakePubSub:
    """Tiny Redis pub/sub test double.

    `messages` is either an exception to raise from the socket read path or a
    list of raw pub/sub messages to yield before blocking until the test
    cancels the listener task.
    """

    def __init__(self, messages):
        self.messages = messages
        self.closed = False
        self.subscriptions: list[str] = []

    async def subscribe(self, channel: str) -> None:
        self.subscriptions.append(channel)

    async def unsubscribe(self, channel: str) -> None:
        self.subscriptions.remove(channel)

    async def close(self) -> None:
        self.closed = True

    async def listen(self):
        if isinstance(self.messages, Exception):
            raise self.messages

        for message in self.messages:
            yield message

        await asyncio.Event().wait()


class FakeRedis:
    """Return a different pub/sub object on each reconnect attempt."""

    def __init__(self, pubsubs: list[FakePubSub]):
        self.pubsubs = pubsubs
        self.calls = 0

    def pubsub(self) -> FakePubSub:
        pubsub = self.pubsubs[self.calls]
        self.calls += 1
        return pubsub


@pytest.mark.asyncio
async def test_worker_sync_listener_reconnects_after_pubsub_disconnect(monkeypatch):
    event = WorkerSyncEvent(event_type="langfuse_credentials", action="update")
    first = FakePubSub(ConnectionError("Connection closed by server."))
    second = FakePubSub([{"type": "message", "data": event.to_json()}])
    received = asyncio.Event()

    async def handler(received_event: WorkerSyncEvent) -> None:
        assert received_event.event_type == event.event_type
        assert received_event.action == event.action
        received.set()

    monkeypatch.setattr(manager_module, "RECONNECT_DELAY_SECONDS", 0)

    manager = WorkerSyncManager("redis://example")
    manager._redis = FakeRedis([first, second])
    manager.register(event.event_type, handler)

    task = asyncio.create_task(manager._listen())
    try:
        await asyncio.wait_for(received.wait(), timeout=1)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert first.closed
    assert manager._redis.calls == 2
