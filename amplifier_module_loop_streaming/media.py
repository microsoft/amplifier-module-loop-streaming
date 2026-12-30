"""Refs-only root tool settlement. Storage and request hydration belong to the host.

Only canonical ToolResult content and the exact reserved output member are
interpreted. JSON-looking text is never a media carrier.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from amplifier_core import HookResult, ToolResult

NAMESPACE = "experimental.media.v1"
UNAVAILABLE = (
    "[Image unavailable to this session: compatible media handling is not "
    "installed; no pixels were sent.]"
)


@dataclass
class SettledToolResult:
    tool_call_id: str
    tool_name: str
    content: str
    metadata: dict = field(default_factory=dict)
    result: Any = None
    success: bool | None = None

    def __post_init__(self):
        if (not isinstance(self.tool_call_id, str) or not isinstance(self.tool_name, str)
                or not isinstance(self.content, str) or not isinstance(self.metadata, dict)
                or (self.success is not None and type(self.success) is not bool)):
            raise ValueError("Invalid settled tool result")

    def model_dump(self, **kwargs) -> dict:
        # Fail rather than stringify pixels, handles or arbitrary runtime state.
        return json.loads(json.dumps({"version": 1, **self.__dict__}, allow_nan=False))

    @classmethod
    def from_legacy(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            value = deepcopy(dict(value))
            version = value.pop("version", 1)
            if type(version) is not int or version != 1:
                raise ValueError("Unsupported settled tool result version")
            return cls(**value)
        if isinstance(value, (list, tuple)) and len(value) == 3:
            return cls(*value)
        raise ValueError("Unsupported settled tool result")

    def message(self) -> dict:
        value = {
            "role": "tool", "name": self.tool_name,
            "tool_call_id": self.tool_call_id, "content": self.content,
        }
        if self.metadata:
            value["metadata"] = deepcopy(self.metadata)
        return value

    # Read compatibility only. Persistence must use model_dump, not list(result).
    def __iter__(self):
        return iter((self.tool_call_id, self.tool_name, self.content))

    def __getitem__(self, index):
        return (self.tool_call_id, self.tool_name, self.content)[index]


def capability(coordinator):
    getter = getattr(coordinator, "get_capability", None)
    cap = getter(NAMESPACE) if callable(getter) else None
    if type(getattr(cap, "version", None)) is not int or cap.version != 1:
        return None
    return cap if all(callable(getattr(cap, name, None)) for name in (
        "ingest", "publish", "validate", "resolve", "prepare_request", "report"
    )) else None


def tool_post_boundary(coordinator):
    getter = getattr(coordinator, "get_capability", None)
    boundary = getter("session.media.tool_post") if callable(getter) else None
    return boundary if callable(boundary) else None


@dataclass
class ToolPostResult:
    hook_result: Any
    result: Any
    complete: bool


def validate_prepared_media(request, coordinator):
    if capability(coordinator) is None and any(
        NAMESPACE in (message.metadata or {}) for message in request.messages
    ):
        raise RuntimeError("Prepared media request lost compatible handling; refit required")


def origin_for(coordinator, call):
    session_id = getattr(coordinator, "session_id", None)
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("Media requires the actual session identity")
    return {"kind": "tool", "session_id": session_id, "id": call.id}


def text_only_messages(messages, *, reason=UNAVAILABLE, images=False):
    """Request-local unavailable projection; never change canonical context."""
    projected = []
    for message in messages:
        metadata = message.get("metadata")
        has_refs = isinstance(metadata, Mapping) and NAMESPACE in metadata
        content = message.get("content")
        has_images = images and isinstance(content, list) and any(
            isinstance(block, Mapping) and block.get("type") in {"image", "image_url", "input_image"}
            for block in content
        )
        if not has_refs and not has_images:
            projected.append(message)
            continue
        message = deepcopy(message)
        if has_refs:
            message["metadata"] = {k: v for k, v in metadata.items() if k != NAMESPACE}
        if isinstance(content, list):
            message["content"] = [
                {"type": "text", "text": reason}
                if images and isinstance(block, Mapping) and block.get("type") in {"image", "image_url", "input_image"}
                else block for block in content
            ]
            if has_refs:
                message["content"].append({"type": "text", "text": reason})
        else:
            message["content"] = (content or "") + "\n" + reason
        projected.append(message)
    return projected


async def _await(value):
    return await value if inspect.isawaitable(value) else value


async def checkpoint_settled_results(coordinator, *, has_media=False):
    """Await the host's settled append; this is not a media commit receipt."""
    checkpoint = coordinator.get_capability("session.durable_checkpoint") if coordinator else None
    if checkpoint is None:
        if has_media:
            raise RuntimeError("Media tool results require a durable session checkpoint")
        return
    try:
        if not callable(checkpoint):
            raise TypeError("session.durable_checkpoint is not callable")
        result = await _await(checkpoint())
        if result is False:
            raise RuntimeError("session.durable_checkpoint returned False")
    except Exception as exc:
        raise RuntimeError(
            "Durable session checkpoint failed; refusing further provider dispatch"
        ) from exc


async def report_consumer_ready(coordinator, *, post_complete=False):
    """Legacy post observation, never initial availability or host authority."""
    cap = capability(coordinator)
    if post_complete is True and cap is not None and tool_post_boundary(coordinator) is not None:
        await _await(cap.report(
            "loop-streaming",
            event="tool-post-complete", outcome="observed", details={"contract": 1},
        ))


class MediaConsumerRegistration:
    """Availability of one actually mounted consumer, not a completed tool post.

    The host still owns source selection, the sealed construction receipt and
    enablement. Public participant identity/registration facts allow reporting
    before that seal, without requiring enabled producers to produce a witness.
    """

    def __init__(self, coordinator, consumer, component):
        self.coordinator, self.consumer, self.component = coordinator, consumer, component
        self.cap = capability(coordinator)
        self.boundary = tool_post_boundary(coordinator)
        self.closed = False

    def _ready(self):
        coordinator, boundary = self.coordinator, self.boundary
        try:
            facts = boundary.readiness()
            status = boundary.receipt_status(boundary.graph_receipt)
            return (
                not self.closed
                and self.cap is not None and capability(coordinator) is self.cap
                and tool_post_boundary(coordinator) is boundary
                and coordinator.get("orchestrator") is self.consumer
                and self.cap.session_id == coordinator.session_id
                and callable(coordinator.get_capability("session.durable_checkpoint"))
                and boundary.participant(self.component) is coordinator
                and coordinator.hooks is boundary.participant(self.component).hooks
                and isinstance(facts, Mapping) and type(facts.get("contract")) is int
                and facts["contract"] == 1
                and facts.get("registration_consistent") is True
                and facts.get("scope") == "python-loader-and-explicit-host"
                and isinstance(status, Mapping)
                and (status.get("valid") is True
                     or status.get("reason") == "construction_not_sealed")
            )
        except (AttributeError, TypeError, ValueError):
            return False

    async def refresh(self):
        ready = self._ready()
        if self.cap is not None:
            await _await(self.cap.report(
                self.component, event="consumer-ready",
                outcome="ready" if ready else "unavailable",
                details={"contract": 1, "role": "loop", "ready": ready,
                         "phase": "initialization"},
            ))
        return ready

    async def close(self):
        self.closed = True
        await self.refresh()


async def initialize_media_consumer(coordinator, consumer, component):
    """Bind once at the consumer's actual public mount, even while disabled."""
    registration = MediaConsumerRegistration(coordinator, consumer, component)
    consumer._media_consumer = registration
    cleanup = getattr(coordinator, "register_cleanup", None)
    if registration.cap is not None and callable(cleanup):
        cleanup(registration.close)
    await registration.refresh()
    return registration


def effective_result(hook_result, current):
    """Presence, not identity or truthiness, decides the effective result."""
    action = getattr(hook_result, "action", None)
    if action == "deny":
        return None
    data = getattr(hook_result, "data", None)
    if isinstance(data, Mapping):
        return data.get("result")
    return None if action == "modify" else current


def unwitnessed_result(hook_result, current, *, media_installed):
    if (media_installed and getattr(hook_result, "data", None) is None
            and getattr(hook_result, "action", None) in {"inject_context", "ask_user"}):
        # Special aggregates can hide an earlier explicit null/removal.
        return None
    return effective_result(hook_result, current)


def _refs(value):
    if not isinstance(value, Mapping):
        return []
    output = value.get("output")
    if not isinstance(output, Mapping) or NAMESPACE not in output:
        return []
    envelope = output[NAMESPACE]
    if (not isinstance(envelope, Mapping) or set(envelope) != {"refs"}
            or not isinstance(envelope["refs"], list)):
        raise ValueError("Invalid media output envelope")
    return envelope["refs"]


def without_images(value, *, strip_refs=False):
    """Sanitize known canonical positions, never recursively parse text."""
    if not isinstance(value, Mapping):
        return value
    value = deepcopy(dict(value))
    unavailable = False
    if isinstance(value.get("content"), list):
        content = []
        for block in value["content"]:
            if isinstance(block, Mapping) and block.get("type") == "image":
                content.append({"type": "text", "text": UNAVAILABLE})
                unavailable = True
            else:
                content.append(block)
        value["content"] = content
    output = value.get("output")
    if strip_refs and isinstance(output, Mapping) and NAMESPACE in output:
        value["output"] = {k: v for k, v in output.items() if k != NAMESPACE}
        unavailable = True
    if unavailable:
        if value.get("output") is None:
            texts = [block.get("text", "") for block in value.get("content", [])
                     if isinstance(block, Mapping) and block.get("type") == "text"]
            value["output"] = "\n".join(texts) or UNAVAILABLE
        elif isinstance(value["output"], str):
            value["output"] += "\n" + UNAVAILABLE
        else:
            value["output"] = {"output": value["output"], "image_status": UNAVAILABLE}
    return value


async def stage_result(result, coordinator, call):
    cap = capability(coordinator)
    if getattr(cap, "enabled", None) is False:
        cap = None
    if cap is None:
        if isinstance(result, ToolResult):
            data = result.model_dump()
            safe = without_images(data, strip_refs=True)
            if safe != data:
                result = ToolResult.model_validate(safe)
        return result, None, []
    try:
        receipt = await _await(cap.ingest(
            result, source_format="core-tool-result",
            origin=origin_for(coordinator, call), policy=None,
        ))
        normalized = receipt["value"]
        if not isinstance(normalized, ToolResult):
            raise TypeError("Media ingest must return a Core ToolResult")
        if any(getattr(block, "type", None) == "image" for block in normalized.content or []):
            raise ValueError("Media ingest left inline pixels")
        return normalized, cap, receipt["staged_refs"]
    except Exception:
        raise RuntimeError("Media staging failed; tool effects were not rolled back") from None


async def post_result(hooks, coordinator, call, data, cap, staged):
    try:
        has_media = bool(staged or _refs(data["result"]))
        boundary = (tool_post_boundary(coordinator)
                    if cap is not None and has_media else None)
        if boundary is not None:
            receipt = await _await(boundary(data, hooks=hooks, coordinator=coordinator))
            if (not isinstance(receipt, Mapping) or type(receipt.get("complete")) is not bool
                    or "result" not in receipt
                    or not isinstance(receipt.get("hook_result"), HookResult)):
                raise ValueError("Media tool post boundary did not attest the complete chain")
            post = receipt["hook_result"]
            if receipt["complete"] is False:
                return ToolPostResult(post, unwitnessed_result(
                    post, data["result"], media_installed=True), False)
            value = None if post.action == "deny" else receipt["result"]
            await report_consumer_ready(coordinator, post_complete=True)
            return ToolPostResult(post, value, True)
        post = await hooks.emit("tool:post", data)
        if coordinator:
            post = await coordinator.process_hook_result(post, "tool:post", call.name)
        return ToolPostResult(post, unwitnessed_result(
            post, data["result"], media_installed=cap is not None and has_media), False)
    except BaseException as error:
        if cap is not None and staged:
            try:
                await _await(cap.publish(staged, origin=origin_for(coordinator, call), disposition="drop"))
            except Exception:
                pass
        if cap is not None and isinstance(error, Exception):
            raise RuntimeError("Media tool post boundary failed; no media was accepted") from None
        raise


def _same_value(left: Any, right: Any) -> bool:
    """Strict structural equality preserving concrete types (e.g. bool vs int)."""
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        if math.isnan(left) and math.isnan(right):
            return True
        return left == right
    if isinstance(left, dict):
        if len(left) != len(right):
            return False
        if all(type(k) is str for k in left) and all(type(k) is str for k in right):
            return all(
                key in right and _same_value(left_val, right[key])
                for key, left_val in left.items()
            )
        right_by_typed_key = {(type(k), k): v for k, v in right.items()}
        if len(right_by_typed_key) != len(left):
            return False
        return all(
            (type(key), key) in right_by_typed_key
            and _same_value(left_val, right_by_typed_key[(type(key), key)])
            for key, left_val in left.items()
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_value(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _json_wire_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_wire_copy(value: Any) -> tuple[bool, Any]:
    """Return the JSON-roundtripped wire shape matching ToolResult serialization."""
    try:
        return True, json.loads(
            json.dumps(value, default=_json_wire_default, allow_nan=False)
        )
    except (TypeError, ValueError):
        return False, None


def _unchanged_baseline(
    value: Any, original: Any, *, allow_wire_copy: bool
) -> tuple[bool, Any]:
    if _same_value(value, original):
        return True, original
    if allow_wire_copy:
        ok, wire = _json_wire_copy(original)
        if ok and _same_value(value, wire):
            return True, wire
    return False, original


async def settle_result(call, result, current, original, post, cap, staged, coordinator):
    del current  # Native Core hook transport returns copies; compare structurally.
    value = post.result
    action = getattr(post.hook_result, "action", None)
    unchanged_text, baseline = _unchanged_baseline(
        value, original, allow_wire_copy=action != "modify"
    )
    value = without_images(value, strip_refs=cap is None or not post.complete)
    refs = _refs(value)
    metadata = {}
    if cap is not None:
        origin = origin_for(coordinator, call)
        try:
            if refs:
                receipt = await _await(cap.publish(refs, origin=origin, disposition="retain"))
                refs = receipt["refs"]
                metadata[NAMESPACE] = {"refs": deepcopy(refs)}
                value["output"][NAMESPACE] = {"refs": deepcopy(refs)}
            elif staged:
                await _await(cap.publish(staged, origin=origin, disposition="drop"))
        except Exception:
            raise RuntimeError("Media publication refused; tool effects were not rolled back") from None
    if (
        unchanged_text
        and _same_value(value, baseline)
        and hasattr(result, "get_serialized_output")
    ):
        content = result.get_serialized_output()
    elif isinstance(value, (dict, list)) or value is None:
        content = json.dumps(value)
    else:
        content = str(value)
    success = value.get("success") if isinstance(value, Mapping) else None
    return SettledToolResult(call.id, call.name, content, metadata, deepcopy(value),
                             success if isinstance(success, bool) else None)