"""A tool may offer quiet waiting time to the current request's context owner."""

from contextlib import contextmanager
from contextvars import ContextVar


_WAITING_MAINTENANCE = ContextVar("streaming_waiting_context_maintenance", default=None)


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
