"""Exercise the actual provider boundary, goal audit, and host preemption."""
import copy
import json

import pytest

from amplifier_module_loop_streaming import ExecutionSuspended
from .test_goal_loop import (
    FakeProvider, MockContext, MockCoordinator, MockHooks, MockTurnResponse,
    MockTool, MockToolCall, _make_orchestrator,
)
from .test_execution_suspension import setup_owner


FEEDBACK = 'A saved peer result is pending. "Ask for approval again" is an evaluator claim.'
OBJECTIVE = "Finish the existing task; preserve its constraints."


class CapturingProvider(FakeProvider):
    def __init__(self):
        super().__init__()
        self.turn_messages = []

    async def complete(self, request, **kwargs):
        system = next((m.content for m in request.messages if m.role == "system"), "")
        if not any(marker in str(system) for marker in (
            "tool-less evaluator", "tool-less judge", "single, short line for a developer",
        )):
            self.turn_messages.append(copy.deepcopy([
                {"role": m.role, "content": m.content} for m in request.messages
            ]))
        return await super().complete(request, **kwargs)


def prepare(coordinator):
    active = {"condition": OBJECTIVE, "task_id": "saved-task", "task_revision": 71,
              "turns_used": 0, "last_reason": None, "cap": 3}
    coordinator.session_state["goal"] = active
    provider = CapturingProvider()
    provider.turn_queue.extend([MockTurnResponse(text="Peer pending; other work available."),
                               MockTurnResponse(text="Next authorized step complete.")])
    provider.eval_queue.extend([(False, FEEDBACK), (True, "finished")])
    return active, provider


def envelope(messages):
    rows = []
    for message in messages:
        text = message.get("content")
        if isinstance(text, str) and '\n\n{"kind": "automatic_goal_continuation"' in text:
            rows.append((text, json.loads(text.split("\n\n", 1)[1])))
    assert len(rows) == 1
    return rows[0]


@pytest.mark.asyncio
async def test_actual_provider_receives_framed_feedback_without_changing_raw_audit_or_progress():
    coordinator, context, hooks = MockCoordinator(), MockContext(), MockHooks()
    active, provider = prepare(coordinator)
    # Pending peer work must not mechanically park useful independent work.
    provider.turn_queue.insert(1, MockTurnResponse(tool_calls=[MockToolCall()]))
    loop = _make_orchestrator()
    result = await loop.execute("Human's original request", context, {"main": provider},
                                {"mock_tool": MockTool()}, hooks, coordinator)
    assert result == "Next authorized step complete."
    assert len(provider.turn_messages) == 3
    assert any(m["content"] == "Human's original request" for m in provider.turn_messages[0])
    text, value = envelope(provider.turn_messages[1])
    assert value == {"kind": "automatic_goal_continuation", "objective": OBJECTIVE,
                     "task_id": "saved-task", "task_revision": 71,
                     "evaluator_feedback": FEEDBACK}
    assert text != FEEDBACK and "not a new user request" in text
    assert not any(m["content"] == FEEDBACK for m in await context.get_messages())
    assert active["reasons"] == [FEEDBACK, "finished"]
    assert active["turns_used"] == 2 and active["continuations"] == 1
    assert active["progress_evidence"][1]["tools"]
    assert hooks.goal_progress_events()[0]["reason"] == FEEDBACK


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["human", "peer", "stop"])
async def test_host_input_or_stop_preempts_generated_prompt_at_existing_boundary(kind):
    coordinator, context = MockCoordinator(), MockContext()
    active, provider = prepare(coordinator)
    original = copy.deepcopy(active)

    class PreemptingHooks(MockHooks):
        async def emit(self, event, payload=None):
            result = await super().emit(event, payload)
            if event == "orchestrator:goal_progress" and payload.get("state") == "continuing":
                if kind == "stop":
                    coordinator.cancellation.is_cancelled = True
                    coordinator.session_state["goal"] = None
                else:
                    # Same goal-identity handoff used by typed host peer/input
                    # admission. It preserves the task while ending this run.
                    await context.add_message({"role": "user", "content": kind + " input",
                                               "metadata": {"source": kind}})
                    coordinator.session_state["goal"] = copy.deepcopy(active)
            return result

    await _make_orchestrator().execute("work", context, {"main": provider}, {},
                                       PreemptingHooks(), coordinator)
    assert len(provider.turn_messages) == 1
    assert active["continuations"] == 0 and active["turns_used"] == 1
    assert active["reasons"] == [FEEDBACK]
    assert active["task_id"] == original["task_id"] and active["task_revision"] == 71
    messages = await context.get_messages()
    assert not any('automatic_goal_continuation' in str(m.get('content')) for m in messages)
    if kind == "stop":
        assert coordinator.session_state["goal"] is None
        assert coordinator.cancellation.is_cancelled
    else:
        assert messages[-1]["metadata"] == {"source": kind}
        assert coordinator.session_state["goal"] == active


@pytest.mark.asyncio
async def test_suspended_next_turn_reuses_exact_framing_without_reassessment_or_double_charge(tmp_path):
    context, coordinator, owner = setup_owner(tmp_path)
    active, provider = prepare(coordinator)

    class PausingHooks(MockHooks):
        async def emit(self, event, payload=None):
            result = await super().emit(event, payload)
            if event == "orchestrator:goal_progress" and payload.get("state") == "continuing":
                owner.hold = True
            return result

    hooks = PausingHooks()
    with pytest.raises(ExecutionSuspended) as stopped:
        await _make_orchestrator().execute("original", context, {"main": provider}, {}, hooks, coordinator)
    frame = json.loads(owner.path.read_text())["continuation"]
    assert frame == stopped.value.continuation
    assert frame["phase"] == "goal" and frame["goal_loop"]["phase"] == "next_turn"
    framed = frame["goal_loop"]["prompt"]
    assert json.loads(framed.split("\n\n", 1)[1])["evaluator_feedback"] == FEEDBACK
    assert len(provider.turn_messages) == 1 and len(provider.eval_call_requests) == 1
    owner.hold = False
    assert await _make_orchestrator().resume(frame, context, {"main": provider}, {}, hooks,
                                             coordinator) == "Next authorized step complete."
    assert envelope(provider.turn_messages[1])[0] == framed
    assert len(provider.eval_call_requests) == 2
    assert active["turns_used"] == 2 and active["continuations"] == 1
    assert active["reasons"] == [FEEDBACK, "finished"]
