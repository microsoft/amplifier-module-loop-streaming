"""A real tool wait may maintain context without ending an active goal."""

import asyncio
from types import SimpleNamespace

import pytest

from amplifier_module_loop_streaming import StreamingOrchestrator
from tests.test_ephemeral_cache_persist_mode import (
    MockCoordinator, NRoundToolProvider, OneShotTool, ScriptedHooks,
    ScriptedHookResult,
)
from tests.test_measured_compaction_runtime import _MeasuredContext, _provider_count


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "active_goal", "no_goal", "cancelled", "queued_input", "changed_provider",
    "unsupported_context", "uncounted", "schedule_raises", "legacy_context",
])
async def test_only_current_measured_tool_wait_can_start_maintenance(case):
    context, coordinator = _MeasuredContext(), MockCoordinator()
    context.requires_measured_foreground = case != "unsupported_context"
    goal = {"condition": "Keep working until all delegates finish", "turns_used": 0,
            "last_reason": None, "cap": None}
    if case != "no_goal":
        coordinator.session_state["goal"] = goal
    coordinator.register_capability("context.measured_request_view", context.get_measured_request_view)
    coordinator.register_capability("context.request_retention", context.retaining_view)
    loop = StreamingOrchestrator({"min_delay_between_calls_ms": 0,
                                  "ephemeral_injection_mode": "persist"})
    entered, release, late_release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    attempts, plans, counted = [], [], []
    late_tasks = []

    class Provider(NRoundToolProvider):
        def get_info(self):
            return SimpleNamespace(capabilities=["request_budget:provider_count"])

        def request_budget(self, request, **kwargs):
            return _provider_count()

    provider = Provider(n_tool_rounds=1)
    if case == "uncounted":
        provider.request_budget = None
    providers = {"main": provider}

    def schedule(*, provider, count_view, retain_contents):
        if case == "schedule_raises":
            raise RuntimeError("Optional checkpoint service is unavailable")
        plans.append((provider, tuple(retain_contents)))
        async def measure():
            counted.append(await count_view(await context.get_messages()))
        asyncio.create_task(measure())
        return True

    if case == "legacy_context":
        context.schedule_settled_compaction = schedule
    else:
        context.schedule_waiting_compaction = schedule

    class Wait(OneShotTool):
        async def execute(self, arguments):
            assert not StreamingOrchestrator({}).schedule_waiting_context_maintenance()
            if case == "active_goal":
                async def retained_child():
                    await late_release.wait()
                    return loop.schedule_waiting_context_maintenance()
                late_tasks.append(asyncio.create_task(retained_child()))
            if case == "cancelled":
                coordinator.cancellation.is_cancelled = True
            elif case == "queued_input":
                loop._steering_queue.steer("NEW HUMAN INPUT")
            elif case == "changed_provider":
                providers["main"] = object()
            try:
                attempts.append(loop.schedule_waiting_context_maintenance())
            finally:
                coordinator.cancellation.is_cancelled = False
                providers["main"] = provider
            entered.set()
            await release.wait()
            return await super().execute(arguments)

    hooks = ScriptedHooks({"provider:request": ScriptedHookResult(
        action="inject_context", ephemeral=True, context_injection="CURRENT REQUIRED OVERLAY")})
    # Directly execute one goal turn: its provider response contains a blocking
    # tool, so a turn-end-only scheduler cannot satisfy this test.
    task = asyncio.create_task(loop._execute_one_turn(
        "Keep the original task", context, providers, {"mock_tool": Wait()}, hooks, coordinator))
    try:
        if case == "uncounted":
            from amplifier_module_loop_streaming import RequestMeasurementUnavailable
            # Mandatory foreground measurement refuses before the tool can
            # enter its wait. Do not wait for an event that must never occur.
            with pytest.raises(RequestMeasurementUnavailable):
                await asyncio.wait_for(task, 2)
            assert provider.call_count == 0
            assert not entered.is_set()
            assert attempts == plans == counted == []
            assert not loop.schedule_waiting_context_maintenance()
            return
        await asyncio.wait_for(entered.wait(), 2)
        admitted = case in {"active_goal", "no_goal"}
        assert attempts == [admitted]
        assert len(plans) == int(admitted)
        assert provider.call_count == 1
        if admitted:
            for _ in range(10):
                if counted:
                    break
                await asyncio.sleep(0)
            assert len(counted) == 1
            assert plans[0][0] is provider
            assert any("CURRENT REQUIRED OVERLAY" in text for text in plans[0][1])
            assert "tc-1" in str(counted[0]["dispatch"].messages)
            assert coordinator.session_state.get("goal") is (goal if case == "active_goal" else None)
        # A retained callback outside its tool batch must never start work.
        release.set()
        await asyncio.wait_for(task, 2)
        scheduled = len(plans)
        assert not loop.schedule_waiting_context_maintenance()
        late_release.set()
        assert all(value is False for value in await asyncio.gather(*late_tasks))
        assert len(plans) == scheduled
    finally:
        release.set()
        late_release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.gather(*late_tasks, return_exceptions=True)


def test_waiting_maintenance_is_inert_without_an_active_tool_batch():
    assert not StreamingOrchestrator({}).schedule_waiting_context_maintenance()
