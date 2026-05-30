"""Custom tool execution for user-defined HTTP API tools."""

import hashlib
import hmac
import json
import os
import re
import time
from typing import Any, Dict, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx
from loguru import logger

from api.db import db_client
from api.utils.credential_auth import build_auth_header
from api.utils.template_renderer import render_template

# Map tool parameter types to JSON schema types
TYPE_MAP = {
    "string": "string",
    "number": "number",
    "boolean": "boolean",
    "array": "array",
    "object": "object",
}

SIGNED_TOOL_HEADER_PREFIX = "X-Dograh-"


def tool_to_function_schema(tool: Any) -> Dict[str, Any]:
    """Convert a ToolModel to an LLM function schema.

    Args:
        tool: ToolModel instance with name, description, and definition

    Returns:
        Function schema dict compatible with OpenAI/Anthropic function calling
    """
    definition = tool.definition or {}
    config = definition.get("config", {})
    parameters = config.get("parameters", []) or []

    # Build properties and required list from parameters
    properties = {}
    required = []

    for param in parameters:
        param_name = param.get("name", "")
        param_type = param.get("type", "string")
        param_desc = param.get("description", "")
        param_required = param.get("required", True)

        if not param_name:
            continue

        properties[param_name] = {
            "type": TYPE_MAP.get(param_type, "string"),
            "description": param_desc,
        }

        if param_required:
            required.append(param_name)

    # If this is an end_call tool with endCallReason enabled, add a required 'reason' parameter
    if definition.get("type") == "end_call" and config.get("endCallReason", False):
        default_description = (
            "The reason for ending the call (e.g., 'voicemail_detected', "
            "'issue_resolved', 'customer_requested')"
        )
        properties["reason"] = {
            "type": "string",
            "description": config.get("endCallReasonDescription")
            or default_description,
        }
        required.append("reason")

    # Sanitize tool name for function name (lowercase, underscores only)
    function_name = re.sub(r"[^a-z0-9_]", "_", tool.name.lower())
    # Remove consecutive underscores and trim
    function_name = re.sub(r"_+", "_", function_name).strip("_")

    return {
        "type": "function",
        "function": {
            "name": function_name,
            "description": tool.description or f"Execute {tool.name} tool",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
        "_tool_uuid": tool.tool_uuid,
    }


def _coerce_parameter_value(value: Any, param_type: str) -> Any:
    """Coerce a rendered preset parameter into the configured JSON type."""

    if value is None:
        return None

    if param_type == "string":
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value)
        return str(value)

    if param_type == "number":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value

        rendered = str(value).strip()
        if rendered == "":
            return None

        if re.fullmatch(r"[-+]?\d+", rendered):
            return int(rendered)

        return float(rendered)

    if param_type == "boolean":
        if isinstance(value, bool):
            return value

        if isinstance(value, (int, float)):
            return bool(value)

        rendered = str(value).strip().lower()
        if rendered in {"true", "1", "yes", "y", "on"}:
            return True
        if rendered in {"false", "0", "no", "n", "off"}:
            return False

        raise ValueError(f"Cannot convert '{value}' to boolean")

    return value


def _resolve_preset_parameters(
    config: Dict[str, Any],
    call_context_vars: Optional[Dict[str, Any]],
    gathered_context_vars: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolve fixed/template-backed parameters before executing the HTTP request."""

    preset_parameters = config.get("preset_parameters", []) or []
    if not preset_parameters:
        return {}

    initial_context = dict(call_context_vars or {})
    render_context: Dict[str, Any] = {
        **initial_context,
        "initial_context": initial_context,
        "gathered_context": dict(gathered_context_vars or {}),
    }

    resolved: Dict[str, Any] = {}
    for param in preset_parameters:
        param_name = (param.get("name") or "").strip()
        if not param_name:
            continue

        rendered = render_template(param.get("value_template", ""), render_context)
        if rendered in (None, ""):
            if param.get("required", True):
                raise ValueError(
                    f"Preset parameter '{param_name}' resolved to an empty value"
                )
            continue

        resolved[param_name] = _coerce_parameter_value(
            rendered, param.get("type", "string")
        )

    return resolved


def _signed_tool_hosts() -> set[str]:
    """Return netlocs that should receive Dograh-signed runtime identity.

    HTTP tools can point at arbitrary external APIs, so identity headers must
    be opt-in per host. Taylor config sets this to `tool-server:8080`; external
    customer tools should never receive Dograh user/workflow identity.
    """
    raw = os.environ.get("DOGRAH_SIGNED_TOOL_HOSTS", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _canonical_json_bytes(value: Any) -> bytes:
    """Return stable JSON bytes for request-body signing."""
    if value is None:
        return b""
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _canonical_query(url: str, params: Optional[Dict[str, Any]]) -> str:
    """Return a stable query string from URL query params plus runtime params."""
    pairs = parse_qsl(urlsplit(url).query, keep_blank_values=True)
    for key, value in (params or {}).items():
        if isinstance(value, (list, tuple)):
            pairs.extend((key, item) for item in value)
        else:
            pairs.append((key, value))
    return urlencode(sorted((str(key), str(value)) for key, value in pairs))


def _dograh_tool_signature_headers(
    *,
    method: str,
    url: str,
    params: Optional[Dict[str, Any]],
    body: Any,
    user_id: Optional[int],
    organization_id: Optional[int],
    workflow_id: Optional[int],
    workflow_run_id: Optional[int],
) -> Dict[str, str]:
    """Return signed identity headers for configured internal tool hosts."""
    netloc = urlsplit(url).netloc
    if netloc not in _signed_tool_hosts():
        return {}

    secret = os.environ.get("DOGRAH_TOOL_CALL_SECRET")
    if not secret:
        raise ValueError("DOGRAH_TOOL_CALL_SECRET is required for signed tool host")

    identity = {
        "user_id": user_id,
        "organization_id": organization_id,
        "workflow_id": workflow_id,
        "workflow_run_id": workflow_run_id,
    }
    missing = [key for key, value in identity.items() if value is None]
    if missing:
        raise ValueError(f"cannot sign tool request without {', '.join(missing)}")

    timestamp = str(int(time.time()))
    body_hash = hashlib.sha256(_canonical_json_bytes(body)).hexdigest()
    split = urlsplit(url)
    canonical = "\n".join(
        [
            "v1",
            method.upper(),
            split.path or "/",
            _canonical_query(url, params),
            body_hash,
            str(user_id),
            str(organization_id),
            str(workflow_id),
            str(workflow_run_id),
            timestamp,
        ]
    )
    signature = hmac.new(
        secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return {
        f"{SIGNED_TOOL_HEADER_PREFIX}User-Id": str(user_id),
        f"{SIGNED_TOOL_HEADER_PREFIX}Organization-Id": str(organization_id),
        f"{SIGNED_TOOL_HEADER_PREFIX}Workflow-Id": str(workflow_id),
        f"{SIGNED_TOOL_HEADER_PREFIX}Workflow-Run-Id": str(workflow_run_id),
        f"{SIGNED_TOOL_HEADER_PREFIX}Timestamp": timestamp,
        f"{SIGNED_TOOL_HEADER_PREFIX}Signature": f"v1={signature}",
    }


async def execute_http_tool(
    tool: Any,
    arguments: Dict[str, Any],
    call_context_vars: Optional[Dict[str, Any]] = None,
    gathered_context_vars: Optional[Dict[str, Any]] = None,
    organization_id: Optional[int] = None,
    user_id: Optional[int] = None,
    workflow_id: Optional[int] = None,
    workflow_run_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute an HTTP API tool.

    Args:
        tool: ToolModel instance
        arguments: Arguments passed by the LLM (parameter name -> value)
        call_context_vars: Initial context variables available at runtime
        gathered_context_vars: Variables extracted during the conversation
        organization_id: Organization ID for credential lookup
        user_id: Dograh user ID that owns the workflow run
        workflow_id: Dograh workflow ID being executed
        workflow_run_id: Dograh workflow run ID for this tool call

    Returns:
        Result dict with response data or error
    """
    definition = tool.definition or {}
    config = definition.get("config", {})

    # Get HTTP method and URL
    method = config.get("method", "POST").upper()
    url = config.get("url", "")

    # Get headers from config
    headers = dict(config.get("headers", {}) or {})

    # Add auth header if credential is configured
    credential_uuid = config.get("credential_uuid")
    if credential_uuid and organization_id:
        try:
            credential = await db_client.get_credential_by_uuid(
                credential_uuid, organization_id
            )
            if credential:
                auth_header = build_auth_header(credential)
                headers.update(auth_header)
                logger.debug(f"Applied credential '{credential.name}' to tool request")
            else:
                logger.warning(
                    f"Credential {credential_uuid} not found for tool '{tool.name}'"
                )
        except Exception as e:
            logger.error(f"Failed to fetch credential for tool '{tool.name}': {e}")

    # Get timeout
    timeout_ms = config.get("timeout_ms", 5000)
    timeout_seconds = timeout_ms / 1000

    try:
        preset_arguments = _resolve_preset_parameters(
            config, call_context_vars, gathered_context_vars
        )
    except ValueError as e:
        logger.error(f"Custom tool '{tool.name}' preset parameter error: {e}")
        return {"status": "error", "error": str(e)}

    resolved_arguments = {**(arguments or {}), **preset_arguments}

    # Build request: JSON body for POST/PUT/PATCH, query params for GET/DELETE
    body = None
    params = None
    if method in ("POST", "PUT", "PATCH"):
        body = resolved_arguments
    elif method in ("GET", "DELETE") and resolved_arguments:
        params = resolved_arguments

    try:
        headers.update(
            _dograh_tool_signature_headers(
                method=method,
                url=url,
                params=params,
                body=body,
                user_id=user_id,
                organization_id=organization_id,
                workflow_id=workflow_id,
                workflow_run_id=workflow_run_id,
            )
        )
    except ValueError as e:
        logger.error(f"Custom tool '{tool.name}' signing error: {e}")
        return {"status": "error", "error": str(e)}

    logger.info(
        f"Executing custom tool '{tool.name}' ({tool.tool_uuid}): {method} {url}"
    )
    if preset_arguments:
        logger.debug(
            f"Resolved preset parameters for '{tool.name}': {list(preset_arguments.keys())}"
        )
    logger.debug(f"Request body: {body}, params: {params}")

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.request(
                method=method,
                url=url,
                headers=headers,
                json=body,
                params=params,
            )

            # Try to parse JSON response
            try:
                response_data = response.json()
            except Exception:
                response_data = {"raw_response": response.text}

            result = {
                "status": "success",
                "status_code": response.status_code,
                "data": response_data,
            }

            logger.debug(
                f"Custom tool '{tool.name}' completed with status {response.status_code}"
            )
            return result

    except httpx.TimeoutException:
        logger.error(f"Custom tool '{tool.name}' timed out after {timeout_seconds}s")
        return {
            "status": "error",
            "error": f"Request timed out after {timeout_seconds} seconds",
        }
    except httpx.RequestError as e:
        logger.error(f"Custom tool '{tool.name}' request failed: {e}")
        return {
            "status": "error",
            "error": f"Request failed: {str(e)}",
        }
    except Exception as e:
        logger.error(f"Custom tool '{tool.name}' execution failed: {e}")
        return {
            "status": "error",
            "error": f"Tool execution failed: {str(e)}",
        }
