"""Context owns the selected provider; local refit wraps foreground transport only."""

from types import SimpleNamespace

import pytest
from amplifier_core import AmplifierSession, ProviderInfo
from amplifier_core.message_models import ChatResponse, TextBlock
from amplifier_module_context_managed.boundary import mount_boundary

from amplifier_module_loop_streaming import StreamingOrchestrator
from tests.test_ephemeral_cache_persist_mode import (
    MockCoordinator, NRoundToolProvider, OneShotTool, ScriptedHooks,
)
from tests.test_measured_compaction_runtime import (
    _MeasuredContext, _MeasuredProvider, _RepairMeasuredContext, _provider_count,
)
from tests.test_provider_budget_guard import HardFitBudgetContext, _retaining_coordinator
from tests.test_request_refit import Provider, StreamProvider


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("retaining", [False, True])
async def test_context_getters_keep_owner_while_dispatch_refits_once(streaming, retaining):
    class Context(HardFitBudgetContext):
        def __init__(self):
            super().__init__()
            self.providers = []

        async def get_messages_for_request(self, provider=None, token_budget=None):
            self.providers.append(provider)
            return await super().get_messages_for_request(provider, token_budget)

        async def retaining_view(self, *, provider, retain_contents, token_budget=None, hard_fit=False):
            self.providers.append(provider)
            return await super().retaining_view(provider=provider, retain_contents=retain_contents,
                                               token_budget=token_budget, hard_fit=hard_fit)

    context, provider = Context(), (StreamProvider if streaming else Provider)()
    coordinator = _retaining_coordinator(context) if retaining else MockCoordinator()
    result = await StreamingOrchestrator({"min_delay_between_calls_ms": 0}).execute(
        "Keep the selected connection", context, {"main": provider}, {}, ScriptedHooks({}), coordinator)
    assert result == "refitted"
    assert context.providers and all(owner is provider for owner in context.providers)
    assert len(provider.refits) == 1 and len(provider.requests) == 2
    assert provider.requests[0] is provider.requests[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["request_getter", "counted_after_turn"])
async def test_real_context_generated_checkpoint_receives_selected_owner(entry):
    session = AmplifierSession({"session": {"orchestrator": {"module": "loop-streaming"},
                                "context": {"module": "context-managed"}}})
    coordinator = session.coordinator
    original = [{"role": "user", "content": "Keep the original task"}]
    for index in range(12):
        original.extend([{"role": "assistant", "content": f"Evidence {index}. " * 500},
                         {"role": "user", "content": f"Continue {index}"}])

    class Selected:
        name, default_model = "fixture", "selected-model"

        def __init__(self):
            self.requests = []
            self.counted = []

        def get_info(self):
            return ProviderInfo(id=self.name, display_name="Fixture", defaults={"model": self.default_model})

        def request_budget(
            self, request, *, context_estimate, request_options=None, require_measurement=False
        ):
            # Synthetic request-sensitive counting, not a production tokenizer.
            # The allowance also fits the summary's independent output reserve;
            # Context's 6000-token policy still drives real summary pressure.
            count = max(1, (len(request.model_dump_json(exclude_none=True)) + 3) // 4)
            self.counted.append((request, count))
            return {
                "estimated_input_tokens": count,
                "input_limit_tokens": 32768,
                "context_token_budget": 32768,
                "measurement": {"kind": "provider_count",
                                "source": "fixture.synthetic_request_characters",
                                "input_tokens": count},
            }

        async def refit_request(self, *args, **kwargs):
            raise AssertionError("No local refusal occurred")

        async def complete(self, request, **kwargs):
            self.requests.append(request)
            return ChatResponse(content=[TextBlock(text="Verified summary of the original evidence.")])

        def parse_tool_calls(self, response):
            return []

    provider, generated, saved, journals = Selected(), [], [], []
    identity = {"provider": provider.name, "model": provider.default_model}
    await mount_boundary(coordinator, {"durable_checkpoints": True, "archive_recovery": True,
        "foreground_continuation": True, "compaction_schedule": "after_turn",
        "max_tokens": 6000, "summarize_trigger": .4})
    context = coordinator.get("context")
    await context.set_messages(original)

    async def preserve(messages):
        return []

    async def open_journal(**binding):
        journals.append(binding)
        return None

    coordinator.register_capability("context.preserve_evidence", preserve)
    coordinator.register_capability("context.checkpoint_identity", lambda: identity)
    coordinator.register_capability("context.persist_checkpoint",
                                   lambda: saved.append(context.export_checkpoint(identity)))
    coordinator.register_capability("context.portable_handoff.generated",
                                   lambda owner, record: generated.append((owner, record)))
    coordinator.register_capability("context.summary_journal", open_journal)
    try:
        if entry == "request_getter":
            # The uncounted rebuild owns the journal-opener contract. Exercise
            # the real getter separately, never by bypassing strict Loop policy.
            view = await context.get_messages_for_request(provider=provider)
        else:
            await StreamingOrchestrator({"min_delay_between_calls_ms": 0}).execute(
                "Continue with the saved evidence", context, {"fixture": provider}, {}, coordinator.hooks, coordinator)
            # Counted after-turn maintenance intentionally does not open that
            # journal. Join its task before checking the generated checkpoint.
            maintenance = context._maintenance_task
            if maintenance is not None:
                await maintenance
        assert len(generated) == 1
        owner, record = generated[0]
        assert owner is provider
        assert record["identity"] == identity and record["summary"]["text"]
        if entry == "request_getter":
            assert journals and all(row["provider"] is provider and row["summarizer"] is provider
                                    for row in journals)
            assert provider.requests  # Actual summary, not a synthetic callback.
            assert record["summary"]["text"] in str(view)
        else:
            assert journals == []
            assert len(provider.requests) > 1  # Summary plus foreground response.
            assert any(request is provider.requests[0] for request, _ in provider.counted)
        assert saved and context.export_checkpoint(identity)["summary"] == record["summary"]
        assert (await context.get_messages())[:len(original)] == original
        assert provider.counted
        assert any(count > 6000 for _, count in provider.counted)
    finally:
        await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("overflow", [False, True])
async def test_measured_and_overflow_views_keep_selected_owner(overflow):
    class Selected(_MeasuredProvider):
        async def refit_request(self, *args, **kwargs):
            return None  # Sent provider overflow is not a proven local refusal.

    context = _RepairMeasuredContext() if overflow else _MeasuredContext()
    provider = Selected(fail_first=overflow)
    coordinator = _retaining_coordinator(context)
    coordinator.register_capability("context.measured_request_view", context.get_measured_request_view)
    await StreamingOrchestrator({"min_delay_between_calls_ms": 0}).execute(
        "Use this connection", context, {"main": provider}, {}, ScriptedHooks({}), coordinator)
    assert len(context.measured_calls) == 1 + int(overflow)
    assert all(owner is provider for owner, _ in context.measured_calls)
    assert provider.complete_calls == 1 + int(overflow)
    assert all(transaction.committed == 1 for transaction in context.transactions)


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [False, True])
async def test_optional_maintenance_keeps_selected_owner(waiting):
    class Selected(NRoundToolProvider):
        def get_info(self):
            return SimpleNamespace(capabilities=["request_budget:provider_count"])

        def request_budget(self, request, **kwargs):
            return _provider_count()

        async def refit_request(self, *args, **kwargs):
            return None

    provider = Selected(n_tool_rounds=int(waiting))
    context, coordinator, offered = _MeasuredContext(), MockCoordinator(), []
    context.requires_measured_foreground = True
    coordinator.register_capability("context.measured_request_view", context.get_measured_request_view)
    loop = StreamingOrchestrator({"min_delay_between_calls_ms": 0})

    def schedule(*, provider, **kwargs):
        offered.append(provider)
        return True

    setattr(context, "schedule_waiting_compaction" if waiting else "schedule_settled_compaction", schedule)

    await loop.execute("Finish the existing work", context, {"main": provider},
                       {"mock_tool": OneShotTool()}, ScriptedHooks({}), coordinator)
    assert offered == [provider]
    assert provider.call_count == 1 + int(waiting)
