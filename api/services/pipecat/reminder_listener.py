"""Surface Taylor scheduled reminders into a live call.

Taylor's scheduler runner (in the sibling `taylor` repo) decides where a due
reminder goes by *publishing* it to a per-user Redis channel and checking how
many subscribers received it. A live call subscribes here for its whole
duration, so:

  - if this call is up, the scheduler's PUBLISH reaches us and we inject the
    reminder (in-call delivery);
  - if no call is up, the PUBLISH reaches nobody and the scheduler falls back to
    an FCM phone alarm.

We inject with `LLMMessagesAppendFrame(run_llm=True)` rather than forcing
speech. The frame is *queued* on the pipeline, so it never interrupts whatever
the bot is currently saying — it lands at the next turn boundary and the LLM
brings the reminder up in its own voice. This mirrors the greeting path, which
already speaks before any user input, so a silent-user reminder works too.

Channel name is a wire contract with taylor's `cache.reminder_channel`; keep
the two in sync.
"""

from __future__ import annotations

import asyncio
import json

import redis.asyncio as aioredis
from loguru import logger

from api.constants import REDIS_URL
from pipecat.frames.frames import LLMMessagesAppendFrame

# Must match taylor/tool_server/cache.py `_CHANNEL_PREFIX`.
_CHANNEL_PREFIX = "taylor:reminder:"


class ReminderListener:
    """Per-call subscriber that injects due reminders into the pipeline.

    Owns its own Redis connection (pub/sub needs a dedicated connection) and a
    background listener task, both torn down in `stop()`. A missing or broken
    Redis is non-fatal: the call runs normally, only in-call reminders are lost
    (the scheduler then delivers them via FCM instead).
    """

    def __init__(self, task, user_id: int) -> None:
        self._task = task
        self._user_id = user_id
        self._channel = f"{_CHANNEL_PREFIX}{user_id}"
        self._redis: aioredis.Redis | None = None
        self._pubsub: aioredis.client.PubSub | None = None
        self._listener: asyncio.Task | None = None

    async def start(self) -> None:
        if not REDIS_URL:
            logger.debug("REDIS_URL unset; in-call reminders disabled for this call")
            return
        try:
            self._redis = aioredis.from_url(REDIS_URL, decode_responses=True)
            self._pubsub = self._redis.pubsub()
            await self._pubsub.subscribe(self._channel)
            self._listener = asyncio.create_task(self._listen())
            logger.debug(f"reminder listener subscribed to {self._channel}")
        except Exception:
            logger.exception("reminder listener failed to start")

    async def _listen(self) -> None:
        try:
            async for message in self._pubsub.listen():
                # `listen()` also yields subscribe/unsubscribe confirmations.
                if message.get("type") != "message":
                    continue
                await self._inject(message["data"])
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("reminder listener crashed")

    async def _inject(self, raw: str) -> None:
        """Append the reminder as a system turn and trigger an LLM run."""
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            logger.warning("reminder listener received a non-JSON payload")
            return
        task_text = payload.get("task") or payload.get("name") or "your reminder"
        content = (
            "A reminder you scheduled has come due: "
            f"{task_text}. Bring it up with the user now, in your own voice, "
            "then continue the conversation naturally."
        )
        try:
            # Queued (not interrupting) + run_llm so it surfaces at the next turn.
            await self._task.queue_frame(
                LLMMessagesAppendFrame(
                    messages=[{"role": "system", "content": content}],
                    run_llm=True,
                )
            )
            logger.info(f"injected scheduled reminder {payload.get('id')} into live call")
        except Exception:
            logger.exception("failed to inject reminder into pipeline")

    async def stop(self) -> None:
        if self._listener:
            self._listener.cancel()
            try:
                await self._listener
            except asyncio.CancelledError:
                pass
        try:
            if self._pubsub:
                await self._pubsub.unsubscribe(self._channel)
                await self._pubsub.close()
            if self._redis:
                await self._redis.close()
        except Exception:
            logger.exception("reminder listener cleanup failed")
