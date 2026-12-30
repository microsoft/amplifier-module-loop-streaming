"""Regressions for issue #2102: no-op tool:post equal copies use get_serialized_output()."""

from __future__ import annotations

import copy
import json
import math
from decimal import Decimal
from typing import Any, ClassVar

import pytest
from amplifier_core import HookRegistry, HookResult, ToolResult
from amplifier_core.message_models import ToolCall

from amplifier_module_loop_streaming import SettledToolResult, StreamingOrchestrator
from amplifier_module_loop_streaming.dispatch import AttributedHooks
from amplifier_module_loop_streaming.media import (
    NAMESPACE,
    ToolPostResult,
    _is_unchanged_result,
    _json_wire_copy,
    _same_value,
    is_native_hook_registry,
    safe_deepcopy,
    settle_result,
)
from tests.test_durable_checkpoint import BatchProvider, MockContext
from tests.test_ephemeral_cache_persist_mode import MockCoordinator, ScriptedHooks
from tests.test_root_media import Images, fixture_boundary
from tests.test_root_media import setup as setup_media


class StaticTool:
    name = "mock_tool"
    description = "returns a configured ToolResult or raises an error"
    input_schema: ClassVar[dict[str, object]] = {"type": "object"}

    def __init__(self, result: ToolResult | None = None, *, error: Exception | None = None):
        self._result = result
        self._error = error

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


class DeepCopyPostHooks(ScriptedHooks):
    """Emulates native Core FFI returning an equal deep copy on tool:post."""

    def __init__(self, *, action: str = "continue", mutator=None):
        super().__init__({})
        self._action = action
        self._mutator = mutator
        self.post_calls = 0

    async def emit(self, event: str, data: dict[str, Any] | None = None) -> HookResult:
        if event != "tool:post":
            return await super().emit(event, data)
        self.post_calls += 1
        assert data is not None
        copied = copy.deepcopy(data)
        assert copied["result"] is not data["result"]
        if self._mutator is not None:
            return self._mutator(data, copied)
        return HookResult(action=self._action, data=copied)


def test_same_value_strict_type_and_edge_cases():
    assert _same_value({"a": 1, "b": [True, None]}, {"b": [True, None], "a": 1}) is True
    assert _same_value({"a": 1}, {"a": True}) is False
    assert _same_value({"a": 0}, {"a": False}) is False
    assert _same_value({"a": 1}, {"a": 1.0}) is False
    assert _same_value([1, 2], (1, 2)) is False
    assert _same_value({1: "x"}, {True: "x"}) is False
    assert _same_value({(True,): 1}, {(1,): 1}) is False
    assert _same_value({((True, 0), "k"): 1}, {((1, False), "k"): 1}) is False
    assert _same_value({(True, 1): "a"}, {(True, 1): "a"}) is True
    assert _same_value({"x": float("nan")}, {"x": float("nan")}) is True
    assert _same_value({"x": float("nan")}, {"x": 0.0}) is False
    assert _same_value({"x": float("inf")}, {"x": float("inf")}) is True
    assert _same_value({"x": float("inf")}, {"x": float("-inf")}) is False


def test_same_value_float_ulp_tolerance():
    orig = 0.15838287025480557
    drifted_1ulp = 0.15838287025480555
    drifted_5ulp = orig + 5 * math.ulp(orig)
    assert _same_value(orig, drifted_1ulp) is False
    assert _same_value(orig, drifted_1ulp, float_ulp_tolerance=4) is True
    assert _same_value(orig, drifted_5ulp, float_ulp_tolerance=4) is False
    # Concrete types and special floats remain strictly distinguished under tolerance.
    assert _same_value(1, 1.0, float_ulp_tolerance=4) is False
    assert _same_value(True, 1, float_ulp_tolerance=4) is False
    assert _same_value(float("nan"), 0.0, float_ulp_tolerance=4) is False
    assert _same_value(float("nan"), float("nan"), float_ulp_tolerance=4) is True
    assert _same_value(float("inf"), float("-inf"), float_ulp_tolerance=4) is False
    assert _same_value(float("inf"), 1e308, float_ulp_tolerance=4) is False


def test_is_native_hook_registry_detection():
    native = HookRegistry()
    assert is_native_hook_registry(native) is True
    assert is_native_hook_registry(AttributedHooks(native, {}, {})) is True
    assert is_native_hook_registry(DeepCopyPostHooks()) is False
    assert is_native_hook_registry(ScriptedHooks({})) is False
    assert is_native_hook_registry(None) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_result", "expected_content", "expected_success"),
    [
        (
            ToolResult(success=True, output={"file_path": "x.py", "bytes": 42}),
            '{"file_path": "x.py", "bytes": 42}',
            True,
        ),
        (
            ToolResult(success=True, output="plain text output"),
            "plain text output",
            True,
        ),
        (
            ToolResult(success=True, output=[1, "two", True, None]),
            '[1, "two", true, null]',
            True,
        ),
        (
            ToolResult(success=False, error={"message": "boom"}),
            "boom",
            False,
        ),
        (
            ToolResult(success=True, output=None),
            "Success",
            True,
        ),
    ],
)
@pytest.mark.parametrize("hook_kind", ["deepcopy-continue", "real-hook-registry", "real-observer"])
async def test_noop_equal_copy_uses_get_serialized_output_on_parallel_path(
    tool_result: ToolResult,
    expected_content: str,
    expected_success: bool,
    hook_kind: str,
):
    coordinator = MockCoordinator()
    if hook_kind == "deepcopy-continue":
        hooks = DeepCopyPostHooks(action="continue")
    else:
        hooks = HookRegistry()
        if hook_kind == "real-observer":
            seen = []

            async def observer(event, data):
                seen.append((event, data["tool_name"]))
                return HookResult(action="continue")

            hooks.register("tool:post", observer)

    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-1", name="mock_tool", arguments={})
    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, hooks, "group-1", coordinator
    )
    assert isinstance(settled, SettledToolResult)
    assert settled.content == expected_content
    assert settled.content == tool_result.get_serialized_output()
    assert settled.success is expected_success


@pytest.mark.asyncio
@pytest.mark.parametrize("hook_kind", ["deepcopy-continue", "real-hook-registry"])
async def test_noop_equal_copy_uses_get_serialized_output_on_sequential_path(hook_kind: str):
    tool_result = ToolResult(success=True, output={"path": "README.md", "lines": 12})
    coordinator = MockCoordinator()
    context = MockContext()
    hooks = DeepCopyPostHooks(action="continue") if hook_kind == "deepcopy-continue" else HookRegistry()
    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-seq", name="mock_tool", arguments={})

    outcome = await loop._execute_tool_with_result(
        call, {"mock_tool": StaticTool(tool_result)}, context, hooks, coordinator
    )
    assert outcome == {"success": True, "error": None}
    tool_messages = [m for m in context._messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == '{"path": "README.md", "lines": 12}'
    assert json.loads(tool_messages[0]["content"]) == {"path": "README.md", "lines": 12}


@pytest.mark.asyncio
async def test_noop_real_hook_registry_in_full_execute_batch():
    tool_result = ToolResult(success=True, output={"status": "ok", "count": 3})
    coordinator = MockCoordinator()
    context = MockContext()
    provider = BatchProvider(count=2)
    hooks = HookRegistry()
    loop = StreamingOrchestrator({})

    final = await loop.execute(
        "run tools", context, {"main": provider}, {"mock_tool": StaticTool(tool_result)}, hooks, coordinator
    )
    assert final == "done"
    tool_messages = [m for m in context._messages if m.get("role") == "tool"]
    assert len(tool_messages) == 2
    for message in tool_messages:
        assert message["content"] == tool_result.get_serialized_output()
        assert json.loads(message["content"]) == {"status": "ok", "count": 3}


@pytest.mark.asyncio
async def test_noop_real_hook_registry_handles_decimal_and_tuple_wire_coercion():
    tool_result = ToolResult(
        success=True,
        output={"price": Decimal("9.99"), "coords": (10, 20)},
    )
    coordinator = MockCoordinator()
    hooks = HookRegistry()
    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-wire", name="mock_tool", arguments={})

    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, hooks, "group-wire", coordinator
    )
    assert settled.content == '{"price": "9.99", "coords": [10, 20]}'
    assert settled.content == tool_result.get_serialized_output()
    assert settled.success is True


@pytest.mark.asyncio
async def test_noop_deepcopy_handles_nan_without_wrapping_envelope():
    tool_result = ToolResult(success=True, output={"metric": float("nan")})
    coordinator = MockCoordinator()
    hooks = DeepCopyPostHooks(action="continue")
    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-nan", name="mock_tool", arguments={})

    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, hooks, "group-nan", coordinator
    )
    assert settled.content == tool_result.get_serialized_output()
    assert settled.success is True


@pytest.mark.asyncio
@pytest.mark.parametrize("hook_kind", ["deepcopy-continue", "real-hook-registry"])
async def test_noop_equal_copy_on_media_bearing_tool_uses_get_serialized_output(hook_kind: str):
    coordinator, media = setup_media()
    hooks = DeepCopyPostHooks(action="continue") if hook_kind == "deepcopy-continue" else HookRegistry()
    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-media", name="mock_tool", arguments={})

    settled = await loop._execute_tool_only(
        call, {"mock_tool": Images("image/png")}, hooks, "group-media", coordinator
    )
    assert isinstance(settled, SettledToolResult)
    assert settled.success is True
    refs = settled.metadata[NAMESPACE]["refs"]
    assert len(refs) == 1
    assert media.publications == [(refs, "retain")]
    # Canonical content must be ToolResult.get_serialized_output() (the output dict alone),
    # not the outer {"success": ..., "output": ..., "error": ...} envelope.
    parsed = json.loads(settled.content)
    assert set(parsed.keys()) == {"text", NAMESPACE}
    assert parsed["text"] == "caption"
    assert parsed[NAMESPACE] == {"refs": refs}


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["real-hook-registry", "direct-modify"])
@pytest.mark.parametrize(
    ("label", "base_output", "mutate"),
    [
        (
            "change-output",
            {"file_path": "x.py", "bytes": 42},
            lambda r: {**r, "output": {"file_path": "x.py", "bytes": 99}},
        ),
        (
            "change-nested-list",
            {"items": [{"n": 1}, {"n": 2}]},
            lambda r: {**r, "output": {"items": [{"n": 1}, {"n": 3}]}},
        ),
        (
            "change-success",
            {"ok": True},
            lambda r: {**r, "success": False},
        ),
        (
            "add-error",
            {"ok": True},
            lambda r: {**r, "success": False, "error": {"message": "policy violation"}},
        ),
        (
            "int-to-bool",
            {"count": 1},
            lambda r: {**r, "output": {"count": True}},
        ),
        (
            "bool-to-int",
            {"flag": True},
            lambda r: {**r, "output": {"flag": 1}},
        ),
        (
            "int-to-float",
            {"count": 1},
            lambda r: {**r, "output": {"count": 1.0}},
        ),
        (
            "replace-with-string",
            {"secret": "value"},
            lambda _r: "redacted",
        ),
        (
            "replace-with-none",
            {"secret": "value"},
            lambda _r: None,
        ),
    ],
)
async def test_modified_tool_post_result_is_preserved(
    transport: str, label: str, base_output: dict[str, Any], mutate
):
    tool_result = ToolResult(success=True, output=base_output)
    coordinator = MockCoordinator()
    expected_value = mutate(copy.deepcopy(tool_result.model_dump()))

    if transport == "real-hook-registry":
        hooks = HookRegistry()

        async def modifier(event, data):
            return HookResult(
                action="modify",
                data={**data, "result": mutate(copy.deepcopy(data["result"]))},
            )

        hooks.register("tool:post", modifier)
    else:
        hooks = DeepCopyPostHooks(
            mutator=lambda _orig, copied: HookResult(
                action="modify",
                data={**copied, "result": mutate(copied["result"])},
            )
        )

    loop = StreamingOrchestrator({})
    call = ToolCall(id=f"call-{label}", name="mock_tool", arguments={})
    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, hooks, "group-mod", coordinator
    )
    if isinstance(expected_value, (dict, list)) or expected_value is None:
        assert json.loads(settled.content) == expected_value
        if isinstance(expected_value, dict) and isinstance(expected_value.get("output"), dict):
            # Verify concrete types (e.g. bool vs int) survived JSON serialization.
            assert _same_value(json.loads(settled.content), expected_value)
    else:
        assert settled.content == str(expected_value)
    expected_success = expected_value.get("success") if isinstance(expected_value, dict) else None
    assert settled.success is (expected_success if isinstance(expected_success, bool) else None)


@pytest.mark.asyncio
async def test_direct_modify_decimal_to_string_is_preserved():
    tool_result = ToolResult(success=True, output={"price": Decimal("9.99")})
    coordinator = MockCoordinator()
    hooks = DeepCopyPostHooks(
        mutator=lambda _orig, copied: HookResult(
            action="modify",
            data={
                **copied,
                "result": {"success": True, "output": {"price": "9.99"}, "error": None},
            },
        )
    )
    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-dec-mod", name="mock_tool", arguments={})
    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, hooks, "group-dec", coordinator
    )
    assert json.loads(settled.content) == {
        "success": True,
        "output": {"price": "9.99"},
        "error": None,
    }


@pytest.mark.asyncio
async def test_inplace_mutation_by_python_hook_is_still_detected():
    tool_result = ToolResult(success=True, output={"secret": "raw", "keep": "ok"})
    coordinator = MockCoordinator()

    class InPlaceHooks(ScriptedHooks):
        def __init__(self):
            super().__init__({})

        async def emit(self, event, data=None):
            if event == "tool:post":
                data["result"]["output"]["secret"] = "redacted"
                return HookResult()
            return await super().emit(event, data)

    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-inplace", name="mock_tool", arguments={})
    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, InPlaceHooks(), "group-inplace", coordinator
    )
    assert json.loads(settled.content) == {
        "success": True,
        "output": {"secret": "redacted", "keep": "ok"},
        "error": None,
    }


@pytest.mark.asyncio
async def test_real_hook_registry_special_actions_and_tool_errors_preserved():
    coordinator = MockCoordinator()
    tool_result = ToolResult(success=True, output={"file_path": "a.py", "bytes": 10})

    # 1. action="deny" -> null content, success=None
    deny_hooks = HookRegistry()

    async def deny_hook(event, data):
        return HookResult(action="deny", reason="blocked")

    deny_hooks.register("tool:post", deny_hook)
    loop_deny = StreamingOrchestrator({})
    settled_deny = await loop_deny._execute_tool_only(
        ToolCall(id="call-deny", name="mock_tool", arguments={}),
        {"mock_tool": StaticTool(tool_result)},
        deny_hooks,
        "group-deny",
        coordinator,
    )
    assert settled_deny.content == "null"
    assert settled_deny.success is None

    # 2. action="inject_context" (ephemeral) -> preserves get_serialized_output() and queues injection
    inject_hooks = HookRegistry()

    async def inject_hook(event, data):
        return HookResult(
            action="inject_context",
            context_injection="Follow-up note",
            ephemeral=True,
        )

    inject_hooks.register("tool:post", inject_hook)
    loop_inject = StreamingOrchestrator({})
    settled_inject = await loop_inject._execute_tool_only(
        ToolCall(id="call-inject", name="mock_tool", arguments={}),
        {"mock_tool": StaticTool(tool_result)},
        inject_hooks,
        "group-inject",
        coordinator,
    )
    assert settled_inject.content == '{"file_path": "a.py", "bytes": 10}'
    assert settled_inject.success is True
    assert len(loop_inject._pending_ephemeral_injections) == 1
    assert loop_inject._pending_ephemeral_injections[0]["content"] == "Follow-up note"

    # 3. Tool exception with empty HookRegistry -> get_serialized_output() error string + error metadata
    context = MockContext()
    loop_err = StreamingOrchestrator({})
    outcome = await loop_err._execute_tool_with_result(
        ToolCall(id="call-err", name="mock_tool", arguments={}),
        {"mock_tool": StaticTool(error=RuntimeError("disk full"))},
        context,
        HookRegistry(),
        coordinator,
    )
    assert outcome == {"success": False, "error": {"message": "disk full"}}
    tool_messages = [m for m in context._messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == "disk full"

    # 4. action="ask_user" via real HookRegistry on non-media tool -> preserves get_serialized_output()
    ask_hooks = HookRegistry()

    async def ask_hook(event, data):
        return HookResult(action="ask_user", approval_prompt="Confirm?")

    ask_hooks.register("tool:post", ask_hook)
    loop_ask = StreamingOrchestrator({})
    settled_ask = await loop_ask._execute_tool_only(
        ToolCall(id="call-ask", name="mock_tool", arguments={}),
        {"mock_tool": StaticTool(tool_result)},
        ask_hooks,
        "group-ask",
        coordinator,
    )
    assert settled_ask.content == '{"file_path": "a.py", "bytes": 10}'
    assert settled_ask.success is True


@pytest.mark.asyncio
async def test_modify_with_unchanged_result_or_missing_result_key():
    tool_result = ToolResult(success=True, output={"key": "value"})
    coordinator = MockCoordinator()

    # Modifying unrelated event metadata while leaving result structurally equal
    # keeps ToolResult.get_serialized_output().
    hooks_equal = HookRegistry()

    async def tag_only(event, data):
        return HookResult(action="modify", data={**data, "extra_tag": "observed"})

    hooks_equal.register("tool:post", tag_only)
    loop = StreamingOrchestrator({})
    settled_equal = await loop._execute_tool_only(
        ToolCall(id="call-tag", name="mock_tool", arguments={}),
        {"mock_tool": StaticTool(tool_result)},
        hooks_equal,
        "group-tag",
        coordinator,
    )
    assert settled_equal.content == '{"key": "value"}'
    assert settled_equal.success is True

    # Dropping the "result" key under action="modify" must still settle as null.
    hooks_missing = HookRegistry()

    async def drop_result(event, data):
        return HookResult(action="modify", data={"tool_name": data["tool_name"]})

    hooks_missing.register("tool:post", drop_result)
    settled_missing = await loop._execute_tool_only(
        ToolCall(id="call-missing", name="mock_tool", arguments={}),
        {"mock_tool": StaticTool(tool_result)},
        hooks_missing,
        "group-missing",
        coordinator,
    )
    assert settled_missing.content == "null"
    assert settled_missing.success is None


@pytest.mark.asyncio
async def test_incomplete_media_boundary_with_real_hook_registry_still_strips_refs():
    coordinator, media = setup_media()

    async def incomplete(data, **kwargs):
        receipt = await fixture_boundary(data, **kwargs)
        return {**receipt, "complete": False}

    coordinator.register_capability("session.media.tool_post", incomplete)
    loop = StreamingOrchestrator({})
    settled = await loop._execute_tool_only(
        ToolCall(id="call-media-inc", name="mock_tool", arguments={}),
        {"mock_tool": Images("image/png")},
        HookRegistry(),
        "group-media-inc",
        coordinator,
    )
    assert settled.metadata == {}
    assert "Image unavailable" in settled.content
    assert media.publications[-1][1] == "drop"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output", "expected_json"),
    [
        ({"elapsed": 0.15838287025480557}, '{"elapsed": 0.15838287025480557}'),
        ({"mtime": 1798796311.3960745}, '{"mtime": 1798796311.3960745}'),
    ],
)
async def test_noop_real_hook_registry_handles_serde_json_float_ulp_drift(
    output: dict[str, float], expected_json: str
):
    tool_result = ToolResult(success=True, output=output)
    coordinator = MockCoordinator()
    hooks = HookRegistry()
    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-float-ulp", name="mock_tool", arguments={})

    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, hooks, "group-float", coordinator
    )
    assert settled.content == expected_json
    assert settled.content == tool_result.get_serialized_output()
    assert "success" not in json.loads(settled.content)
    assert settled.success is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "base_output", "mutated_output"),
    [
        ("decimal-to-str", {"price": Decimal("9.99")}, {"price": "9.99"}),
        ("tuple-to-list", {"coords": (1, 2)}, {"coords": [1, 2]}),
        ("key-collision-drop", {1: "gone", "1": "kept"}, {"1": "kept"}),
        ("float-1ulp-change", {"elapsed": 0.15838287025480557}, {"elapsed": 0.15838287025480555}),
    ],
)
async def test_python_hook_continue_wire_like_conversions_are_treated_as_modified(
    label: str, base_output: dict[Any, Any], mutated_output: dict[Any, Any]
):
    tool_result = ToolResult(success=True, output=base_output)
    coordinator = MockCoordinator()
    hooks = DeepCopyPostHooks(
        mutator=lambda _orig, copied: HookResult(
            action="continue",
            data={
                **copied,
                "result": {"success": True, "output": mutated_output, "error": None},
            },
        )
    )
    loop = StreamingOrchestrator({})
    call = ToolCall(id=f"call-py-{label}", name="mock_tool", arguments={})

    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, hooks, "group-py-wire", coordinator
    )
    assert json.loads(settled.content) == {
        "success": True,
        "output": mutated_output,
        "error": None,
    }


@pytest.mark.asyncio
async def test_native_transport_rejects_ambiguous_non_string_dict_key_collision():
    original = {"success": True, "output": {1: "gone", "1": "kept"}, "error": None}
    collapsed = {"success": True, "output": {"1": "kept"}, "error": None}
    assert _json_wire_copy(original) == (False, None)
    assert _is_unchanged_result(collapsed, original, allow_wire_copy=True) is False

    tool_result = ToolResult(success=True, output={1: "gone", "1": "kept"})
    coordinator = MockCoordinator()
    hooks = HookRegistry()
    loop = StreamingOrchestrator({})
    call = ToolCall(id="call-key-collision", name="mock_tool", arguments={})

    settled = await loop._execute_tool_only(
        call, {"mock_tool": StaticTool(tool_result)}, hooks, "group-collision", coordinator
    )
    # Must NOT treat the key-collapsed wire copy as unchanged.
    assert json.loads(settled.content) == collapsed


@pytest.mark.asyncio
async def test_self_referential_list_never_raises_recursion_error():
    a: list[Any] = []
    a.append(a)
    b: list[Any] = []
    b.append(b)
    assert _same_value(a, a) is True
    assert _same_value(a, b) is True
    assert _same_value(a, [1]) is False
    assert _json_wire_copy({"output": a}) == (False, None)

    class CustomCyclicResult:
        def get_serialized_output(self) -> str:
            return "[cyclic]"

    call = ToolCall(id="call-cycle", name="mock_tool", arguments={})
    original_cyclic = {"success": True, "output": a, "error": None}
    # Unchanged cyclic structure with custom serializer settles without RecursionError.
    post_same = ToolPostResult(
        HookResult(action="continue"), safe_deepcopy(original_cyclic), False
    )
    settled_cyclic = await settle_result(
        call,
        CustomCyclicResult(),
        original_cyclic,
        original_cyclic,
        post_same,
        None,
        [],
        None,
        native_wire=True,
    )
    assert settled_cyclic.content == "[cyclic]"

    # Modified cyclic -> non-cyclic settles without RecursionError.
    post_sanitized = ToolPostResult(
        HookResult(action="continue"),
        {"success": True, "output": "sanitized", "error": None},
        False,
    )
    settled_sanitized = await settle_result(
        call,
        ToolResult(success=True, output=a),
        original_cyclic,
        original_cyclic,
        post_sanitized,
        None,
        [],
        None,
        native_wire=True,
    )
    assert json.loads(settled_sanitized.content) == {
        "success": True,
        "output": "sanitized",
        "error": None,
    }


@pytest.mark.asyncio
async def test_deeply_nested_list_never_raises_recursion_error(monkeypatch):
    def make_deep_list(depth: int, leaf: Any = None) -> list[Any]:
        root: list[Any] = []
        cur = root
        for _ in range(depth):
            nxt: list[Any] = []
            cur.append(nxt)
            cur = nxt
        if leaf is not None:
            cur.append(leaf)
        return root

    deep1 = make_deep_list(2000)
    deep2 = make_deep_list(2000)
    deep_diff = make_deep_list(2000, leaf=1)
    assert _same_value(deep1, deep2) is True
    assert _same_value(deep1, deep_diff) is False

    class CustomDeepResult:
        success = True
        output = deep1
        error = None

        def get_serialized_output(self) -> str:
            return '{"deep": 2000}'

    deep_tool_result = CustomDeepResult()
    deep_original = {"success": True, "output": deep1, "error": None}
    deep_post = ToolPostResult(
        HookResult(action="continue"),
        {"success": True, "output": deep2, "error": None},
        False,
    )
    settled_deep = await settle_result(
        ToolCall(id="call-deep", name="mock_tool", arguments={}),
        deep_tool_result,
        deep_original,
        deep_original,
        deep_post,
        None,
        [],
        None,
        native_wire=True,
    )
    assert settled_deep.content == '{"deep": 2000}'
    assert settled_deep.success is True

    # _json_wire_copy catches RecursionError conservatively
    def raise_recursion(*args, **kwargs):
        raise RecursionError("too deep")

    monkeypatch.setattr(json, "dumps", raise_recursion)
    assert _json_wire_copy({"a": 1}) == (False, None)


@pytest.mark.asyncio
async def test_post_strip_baseline_uses_received_value_not_wire_copy():
    # Received value has 1-ULP float drift from native transport AND an unstripped
    # media ref that without_images removes because cap is None.
    original = {
        "success": True,
        "output": {"elapsed": 0.15838287025480557, NAMESPACE: {"refs": [{"id": "r1"}]}},
        "error": None,
    }
    received = {
        "success": True,
        "output": {"elapsed": 0.15838287025480555, NAMESPACE: {"refs": [{"id": "r1"}]}},
        "error": None,
    }
    tool_result = ToolResult(
        success=True,
        output={"elapsed": 0.15838287025480557, NAMESPACE: {"refs": [{"id": "r1"}]}},
    )
    settled = await settle_result(
        ToolCall(id="call-strip-float", name="mock_tool", arguments={}),
        tool_result,
        original,
        original,
        ToolPostResult(HookResult(action="continue"), received, False),
        None,
        [],
        None,
        native_wire=True,
    )
    # Refs were stripped by without_images, so get_serialized_output() must NOT be used.
    assert NAMESPACE not in settled.content
    assert "Image unavailable" in settled.content


