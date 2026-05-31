"""Device push-token registration proxy.

The Android app authenticates to Dograh with a JWT, but Taylor's tool-server
requires HMAC runtime-identity signing for tenant-scoped calls. This route
bridges the two: it takes the phone's FCM token, signs a runtime-identity
request as the authenticated user (reusing the same signer the LLM tool calls
use), and forwards it to the tool-server's `/devices/register`. The scheduler
then has a token to deliver out-of-call reminders via FCM.
"""

import os

import httpx
from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from api.db.models import UserModel
from api.services.auth.depends import get_user
from api.services.workflow.tools.custom_tool import _dograh_tool_signature_headers

router = APIRouter(prefix="/devices", tags=["devices"])

# Same private network address tool calls use; its netloc must also appear in
# DOGRAH_SIGNED_TOOL_HOSTS or the signer returns no headers (see below).
TAYLOR_TOOL_SERVER_URL = os.getenv(
    "TAYLOR_TOOL_SERVER_URL", "http://taylor-tool-server.internal:8080"
)
_REGISTER_TIMEOUT_SECONDS = 10


class RegisterDeviceRequest(BaseModel):
    token: str = Field(min_length=1, max_length=4096)
    platform: str = Field(default="android", pattern="^(android|ios)$")


@router.post("/register")
async def register_device(
    request: RegisterDeviceRequest,
    user: UserModel = Depends(get_user),
):
    """Forward the caller's push token to the tool-server, signed as this user.

    workflow_id/run_id are 0: registration isn't tied to a specific call, and
    the tool-server's `/devices/register` only needs the verified user_id. The
    body is re-canonicalized on both sides (sorted compact JSON), so exact wire
    bytes need not match — only the parsed content.
    """
    url = f"{TAYLOR_TOOL_SERVER_URL.rstrip('/')}/devices/register"
    body = {"token": request.token, "platform": request.platform}
    headers = _dograh_tool_signature_headers(
        method="POST",
        url=url,
        params=None,
        body=body,
        user_id=user.id,
        organization_id=user.selected_organization_id or 0,
        workflow_id=0,
        workflow_run_id=0,
    )
    if not headers:
        # Tool-server host isn't in DOGRAH_SIGNED_TOOL_HOSTS — a misconfig. Fail
        # loudly rather than send an unsigned call the tool-server will reject.
        logger.error(
            "tool-server host not in DOGRAH_SIGNED_TOOL_HOSTS; cannot sign "
            "device registration"
        )
        raise HTTPException(status_code=503, detail="device registration not configured")
    headers["Content-Type"] = "application/json"

    try:
        async with httpx.AsyncClient(timeout=_REGISTER_TIMEOUT_SECONDS) as client:
            resp = await client.post(url, headers=headers, json=body)
    except httpx.HTTPError as exc:
        logger.error(f"device registration forward failed: {exc}")
        raise HTTPException(status_code=502, detail="device registration upstream error")

    if not resp.is_success:
        logger.warning(f"tool-server rejected device registration: {resp.status_code}")
        raise HTTPException(status_code=resp.status_code, detail="device registration rejected")
    return {"registered": True}
