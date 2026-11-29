"""Active goals can compact during ordinary tools without redispatching them."""

import asyncio
import copy
from types import SimpleNamespace

import pytest
import pytest_asyncio
from amplifier_core import AmplifierSession, ToolResult
from amplifier_core.message_models import ChatResponse, TextBlock, ToolCall
from amplifier_module_context_managed.boundary import mount_boundary

from amplifier_module_loop_streaming import StreamingOrchestrator
from amplifier_module_loop_streaming import maintenance


class Provider:
    name = "fixture"
    default_model = "native-fixture"
    config = {}

    def __init__(self):
        self.requests, self.responses = asyncio.Queue(), asyncio.Queue()
        self.summary_started, self.summary_release = asyncio.Event(), asyncio.Event()
        self.summaries = 0

    def get_info(self):
        return SimpleNamespace(default_model=self.default_model,
                               capabilities=["request_budget:provider_count"])

    def supports_native_compaction(self):
        return True

    def validate_compacted_context(self, row):
        return (row.get("metadata") or {}).get("opaque") == "fixture"

    def request_budget(self, request, **kwargs):
        count = len(request.model_dump_json()) // 4
        return {"estimated_input_tokens": count, "input_limit_tokens": 16000,
                "context_token_budget": 0,
                "measurement": {"kind": "provider_count", "input_tokens": count,
                                "source": "fixture-json-size"}}

    async def compact_context(self, request, **kwargs):
        self.summaries += 1
        self.summary_started.set()
        await self.summary_release.wait()
        return {"kind": "native", "message": {"role": "user", "content": "COMPACTED EVIDENCE",
                "metadata": {"source": "context-managed", "ephemeral": True,
                             "persisted": True, "opaque": "fixture"}}}

    async def complete(self, request, **kwargs):
        self.requests.put_nowait(request)
        return await self.responses.get()

    def parse_tool_calls(self, response):
        return response.tool_calls or []

    async def reply(self, calls=()):
        await self.responses.put(ChatResponse(content=[TextBlock(text="Continuing the task")],
                                              tool_calls=list(calls)))


class DirectTool:
    name = "direct"
    description = "A foreground command with one completion owner"
    input_schema = {"type": "object", "properties": {}}

    def __init__(self):
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self.calls, self.cancelled = 0, False

    async def execute(self, arguments):
        self.calls += 1
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return ToolResult(success=True, output="ORIGINAL DIRECT COMMAND FINISHED")


@pytest_asyncio.fixture
async def direct_goal(monkeypatch):
    monkeypatch.setattr(maintenance, "TOOL_WAIT_MAINTENANCE_DELAY_SECONDS", .01)
    session = AmplifierSession({"session": {"orchestrator": {"module": "loop-streaming"},
                                "context": {"module": "context-managed"}}})
    coordinator = session.coordinator
    await mount_boundary(coordinator, {"foreground_continuation": True,
        "compaction_schedule": "after_turn", "archive_recovery": True,
        "max_tokens": 16000, "summarize_trigger": .2, "native_min_new_tokens": 0,
        "compaction_notice_enabled": False})
    context = coordinator.get("context")
    history = [{"role": "user", "content": "ORIGINAL LONG RUNNING GOAL"}]
    for index in range(24):
        history.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"old-{index}",
             "name": "read", "arguments": {"evidence": "a" * 400}}]},
            {"role": "tool", "tool_call_id": f"old-{index}", "content": "e" * 400},
        ])
    await context.set_messages(history)
    original = copy.deepcopy(history)
    provider, tool = Provider(), DirectTool()
    coordinator.session_state["goal"] = {"condition": "Finish direct work", "turns_used": 0,
                                         "last_reason": None, "cap": None}
    loop = StreamingOrchestrator({"min_delay_between_calls_ms": 0})
    task = asyncio.create_task(loop._execute_one_turn("Continue the original task", context,
        {"fixture": provider}, {"direct": tool}, coordinator.hooks, coordinator))
    try:
        yield SimpleNamespace(context=context, provider=provider, tool=tool, loop=loop,
                              task=task, coordinator=coordinator, original=original)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("timing", ["summary_first", "input_first", "stop"])
async def test_direct_goal_compacts_and_preserves_queued_input_and_original_tool(direct_goal, timing):
    s = direct_goal
    p, context, tool = s.provider, s.context, s.tool
    initial = await asyncio.wait_for(p.requests.get(), 2)
    await p.reply([ToolCall(id="original-direct-call", name="direct", arguments={})])
    await asyncio.wait_for(tool.started.wait(), 2)
    await asyncio.wait_for(p.summary_started.wait(), 2)
    checkpoint = context._maintenance_task
    assert checkpoint is not None and not checkpoint.done()
    assert tool.calls == 1 and not tool.cancelled and p.requests.empty()
    assert context.messages[:len(s.original)] == s.original

    if timing == "stop":
        await s.coordinator.request_cancel(immediate=True)
        s.task.cancel()
        await asyncio.gather(s.task, return_exceptions=True)
        p.summary_release.set()
        await asyncio.gather(checkpoint, return_exceptions=True)
        assert s.coordinator.cancellation.is_cancelled
        assert tool.cancelled and tool.calls == 1 and p.requests.empty()
        assert context.summary is None
        return

    if timing == "summary_first":
        p.summary_release.set()
        await asyncio.wait_for(asyncio.shield(checkpoint), 2)
    s.loop.steer("NEW USER INPUT DURING THE ORIGINAL COMMAND")
    assert p.requests.empty() and not tool.cancelled and tool.calls == 1
    tool.release.set()
    next_request = await asyncio.wait_for(p.requests.get(), 2)
    assert str(next_request.messages).count("NEW USER INPUT DURING THE ORIGINAL COMMAND") == 1
    assert "ORIGINAL DIRECT COMMAND FINISHED" in str(next_request.messages)
    if timing == "input_first":
        # New input reaches the model before the already-paid summary finishes.
        assert not p.summary_release.is_set()
        p.summary_release.set()
        await asyncio.wait_for(asyncio.shield(checkpoint), 2)
        await p.reply([ToolCall(id="next-direct-call", name="direct", arguments={})])
        next_request = await asyncio.wait_for(p.requests.get(), 2)
    assert p.request_budget(next_request)["estimated_input_tokens"] < p.request_budget(initial)["estimated_input_tokens"] / 2
    assert context.messages[:len(s.original)] == s.original
    assert len([r for r in context.messages if r.get("tool_call_id") == "original-direct-call"]) == 1
    assert not context._foreground_unconfirmed and p.summaries == 1
    await p.reply()
    await asyncio.wait_for(s.task, 2)
    assert s.coordinator.session_state["goal"] and not tool.cancelled


@pytest.mark.asyncio
async def test_fast_direct_goal_compacts_between_batches_without_delaying_input(direct_goal, monkeypatch):
    s = direct_goal
    # No command waits long enough for the delayed long-tool offer. Only the
    # settled-batch boundary can make progress on this pressured active goal.
    monkeypatch.setattr(maintenance, "TOOL_WAIT_MAINTENANCE_DELAY_SECONDS", 60)
    initial = await asyncio.wait_for(s.provider.requests.get(), 2)
    s.tool.release.set()
    s.provider.summary_release.set()
    sizes = []
    for index in range(5):
        if index == 1:
            s.loop.steer("NEW INPUT BETWEEN FAST COMMANDS")
        await s.provider.reply([ToolCall(id=f"fast-{index}", name="direct", arguments={})])
        current = await asyncio.wait_for(s.provider.requests.get(), 2)
        sizes.append(s.provider.request_budget(current)["estimated_input_tokens"])
        if index >= 1:
            assert str(current.messages).count("NEW INPUT BETWEEN FAST COMMANDS") == 1
        assert "ORIGINAL DIRECT COMMAND FINISHED" in str(current.messages)
    assert min(sizes) < s.provider.request_budget(initial)["estimated_input_tokens"] / 2
    assert s.provider.summaries == 1 and s.tool.calls == 5
    for index in range(5):
        assert len([r for r in s.context.messages if r.get("tool_call_id") == f"fast-{index}"]) == 1
    assert s.context.messages[:len(s.original)] == s.original
    await s.provider.reply()
    await asyncio.wait_for(s.task, 2)
    assert not s.loop.schedule_waiting_context_maintenance()
    assert s.coordinator.session_state["goal"] and not s.tool.cancelled
