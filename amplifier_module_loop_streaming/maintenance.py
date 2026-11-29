"""Offer quiet tool waiting time to the current request's context owner."""

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar


_WAITING_MAINTENANCE = ContextVar("streaming_waiting_context_maintenance", default=None)
TOOL_WAIT_MAINTENANCE_DELAY_SECONDS = 1.0


async def maintain_during_tool_wait(owner, tasks):
    # Most tools settle quickly. A longer direct command offers the same quiet
    # interval as live_job.wait, even when an active goal never ends its turn.
    # This task only offers maintenance; the original dispatches retain their
    # completion owners and are never cancelled, restarted or replayed here.
    await asyncio.sleep(TOOL_WAIT_MAINTENANCE_DELAY_SECONDS)
    if any(not task.done() for task in tasks):
        owner.schedule_waiting_context_maintenance()


@contextmanager
def tool_batch_maintenance(owner, schedule):
    # Child tasks inherit ContextVars. Invalidate the shared scope as well as
    # resetting the caller's token, so a retained background task cannot invoke
    # a count callback belonging to an already-finished request/tool batch.
    scope = {"owner": owner, "schedule": schedule, "active": True}
    token = _WAITING_MAINTENANCE.set(scope)
    try:
        yield
    finally:
        scope["active"] = False
        _WAITING_MAINTENANCE.reset(token)


def schedule_waiting_context_maintenance(owner):
    scope = _WAITING_MAINTENANCE.get()
    if scope is None or not scope["active"] or scope["owner"] is not owner:
        return False
    return scope["schedule"]()
