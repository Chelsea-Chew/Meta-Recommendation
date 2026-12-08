"""Exercise the production summary helper through the real gateway and a fake SDK."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import BadRequestError

import business_repositories
import llm_compat
import llm_usage
from conftest import make_service
from conversation_context import SummaryUpdate
from llm_gateway import kill_switch, legacy_shim
from llm_gateway.contracts import PolicyContextV1, PolicyLeg, ResponseKind, ResultStatus, RoutingMode
from llm_gateway.engine.routing import determine_initial_route
from llm_gateway.safety_context import build_summary_safety_context
from llm_gateway.validation import CONVERSATION_SUMMARY_SCHEMA_ID
from llm_gateway.validation import hook as wp5_hook
from llm_service import summarize_conversation

pytestmark = [pytest.mark.backend_unit, pytest.mark.asyncio]


def sdk_reply(text, *, has_usage=True):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=(
            SimpleNamespace(prompt_tokens=11, completion_tokens=4, total_tokens=15)
            if has_usage
            else None
        ),
    )


def fake_sdk(*outcomes):
    remaining = iter(outcomes)
    calls = []

    async def create(**kwargs):
        calls.append(deepcopy(kwargs))
        outcome = next(remaining)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


@pytest.fixture
def recorded_gateway(monkeypatch):
    monkeypatch.setattr(legacy_shim, "_ENGINE", None)
    monkeypatch.setenv("LLM_SDK_MAX_RETRIES", "0")
    monkeypatch.setenv("LLM_CHEAP_MODEL", "fake-cheap-model")
    engine = legacy_shim.get_legacy_shim_engine()
    invoke = engine.invoke_llm_async
    invocations = []

    async def observe(request, validator_hook=None):
        result = await invoke(request, validator_hook=validator_hook)
        invocations.append((request, validator_hook, result))
        return result

    monkeypatch.setattr(engine, "invoke_llm_async", observe)
    return invocations


@pytest.fixture
def ledger():
    active = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(active)
    try:
        yield active
    finally:
        llm_usage.reset_ledger(token)


async def test_summary_uses_registered_contract_and_direct_hook(recorded_gateway, ledger, monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_ENROLLED_TAGS", "conversation.summary")
    controls = kill_switch.KillSwitchManager()
    monkeypatch.setattr(kill_switch, "_GLOBAL_KILL_SWITCH", controls)

    client, calls = fake_sdk(sdk_reply("  updated summary  "))
    summary = await summarize_conversation(client, "previous", "User: quieter", model="test-model")

    assert isinstance(summary, str) and summary == "updated summary"
    [(request, hook, result)] = recorded_gateway
    assert request.policy_tag == "conversation.summary"
    contract = request.response_contract
    assert contract.schema_id == CONVERSATION_SUMMARY_SCHEMA_ID
    assert contract.kind == ResponseKind.TEXT
    assert contract.semantic_validator_id == "none"
    assert contract.validator_inputs == {}
    assert contract.json_schema is None and not contract.allow_empty
    assert hook.__module__ == wp5_hook.__name__
    assert controls.is_tag_enrolled(request.policy_tag)
    assert not controls.is_active()
    assert request.routing_policy.mode == RoutingMode.CHEAP_FIRST
    cheap_route = request.routing_policy.cheap_route
    assert cheap_route is not None and cheap_route.model_id == "fake-cheap-model"
    assert request.policy_context.producer_id == legacy_shim.LEGACY_PRODUCER_ID
    assert request.policy_context.contains_itinerary_state
    assert result.selected_route.policy_leg == PolicyLeg.BASELINE
    assert result.selected_route.model_id == request.routing_policy.baseline_route.model_id
    # Change only the policy context to prove the same routing policy permits cheap selection.
    eligible_context = PolicyContextV1(
        **build_summary_safety_context([{"role": "user", "metadata": {"domain": "movie"}}])
    )
    eligible_request = request.model_copy(update={"policy_context": eligible_context})
    assert determine_initial_route(
        eligible_request, now_utc=eligible_context.produced_at_utc
    ) == (cheap_route, PolicyLeg.CHEAP)
    assert result.output.text == summary
    [wire] = calls
    assert set(wire) == {"model", "messages", "temperature"}
    assert wire["model"] == "test-model" and wire["temperature"] == 0.3
    assert [message["role"] for message in wire["messages"]] == ["system", "user"]
    assert "120 words" in wire["messages"][0]["content"]
    assert wire["messages"][1]["content"] == (
        "Previous summary:\nprevious\n\nNew turns:\nUser: quieter\n\nUpdated summary:"
    )
    [event] = ledger.events
    [attempt] = result.attempts
    assert event.attempt_id == attempt.attempt_id
    assert event.policy_tag == "conversation.summary"
    assert event.total_tokens == 15


@pytest.mark.parametrize(
    ("outputs", "expected", "status"),
    [
        (["", "recovered summary"], "recovered summary", ResultStatus.SUCCEEDED),
        (["   ", ""], "previous", ResultStatus.FAILED),
    ],
    ids=["blank-then-valid", "whitespace-and-blank"],
)
async def test_summary_validation_recovery_reuses_wire_prompt(
    recorded_gateway, ledger, outputs, expected, status
):
    client, calls = fake_sdk(*(sdk_reply(text) for text in outputs))

    assert await summarize_conversation(client, "previous", "new turns", model="test-model") == expected
    [(_, _, result)] = recorded_gateway
    assert result.status == status
    assert (result.output.text if result.output else None) == (
        expected if status == ResultStatus.SUCCEEDED else None
    )
    assert len(calls) == 2 and calls[0] == calls[1]
    assert [event.attempt_kind for event in ledger.events] == ["initial", "validation_retry"]
    assert [event.attempt_id for event in ledger.events] == [attempt.attempt_id for attempt in result.attempts]


async def test_summary_adapts_real_sdk_compatibility_error(recorded_gateway, ledger):
    unsupported = "Unsupported value: 'temperature' does not support 0.3 with this model."
    body = {"error": {"message": unsupported, "param": "temperature"}}
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://example.invalid/v1/chat/completions"), json=body
    )
    client, calls = fake_sdk(BadRequestError(unsupported, response=response, body=body), sdk_reply("adapted"))

    assert await summarize_conversation(client, "previous", "new turns", model="test-model") == "adapted"
    first, second = calls
    assert first["temperature"] == 0.3
    assert second == {key: value for key, value in first.items() if key != "temperature"}
    [(_, _, result)] = recorded_gateway
    assert result.status == ResultStatus.SUCCEEDED
    assert [event.attempt_kind for event in ledger.events] == ["initial", "compatibility_retry"]
    assert [event.total_tokens for event in ledger.events] == [0, 15]
    assert [event.attempt_id for event in ledger.events] == [attempt.attempt_id for attempt in result.attempts]


async def test_summary_with_missing_usage_records_zero_once(recorded_gateway, ledger):
    client, calls = fake_sdk(sdk_reply("summary without usage", has_usage=False))

    assert await summarize_conversation(client, "", "new turns", model="test-model") == "summary without usage"
    assert len(calls) == 1
    [(_, _, result)] = recorded_gateway
    [attempt] = result.attempts
    [event] = ledger.events
    assert attempt.attempt_id == event.attempt_id
    assert event.is_usage_reported is False
    assert event.total_tokens == event.cost_usd == 0


async def test_summary_rejects_incorrect_schema_before_provider(recorded_gateway, ledger, monkeypatch):
    engine = legacy_shim.get_legacy_shim_engine()
    resolve_route = Mock(wraps=engine._determine_initial_route)
    monkeypatch.setattr(engine, "_determine_initial_route", resolve_route)
    build_request = legacy_shim.build_legacy_request

    def misconfigured_request(*args, **kwargs):
        request = build_request(*args, **kwargs)
        contract = request.response_contract.model_copy(update={"schema_id": "unknown.summary.v1"})
        return request.model_copy(update={"response_contract": contract})

    monkeypatch.setattr(legacy_shim, "build_legacy_request", misconfigured_request)
    client, calls = fake_sdk(sdk_reply("must not be released"))

    assert await summarize_conversation(client, "previous", "new turns", model="test-model") == "previous"
    [(_, _, result)] = recorded_gateway
    assert result.status == ResultStatus.FAILED
    assert result.output is None and result.selected_route is None
    assert result.error.code == "unknown_schema"
    assert result.error.details["preflight_issue_code"] == "unknown_schema_id"
    resolve_route.assert_not_called()
    assert result.attempts == calls == ledger.events == []
    assert result.usage.prompt_tokens == result.usage.completion_tokens == result.usage.total_tokens == 0
    assert result.usage.cost_usd == 0.0


@pytest.mark.parametrize("previous", ["previous", ""], ids=["prior-summary", "no-prior-summary"])
async def test_service_preserves_watermark_behavior_after_provider_failure(
    recorded_gateway, monkeypatch, previous
):
    service, _ = make_service([])
    service.async_client, calls = fake_sdk(RuntimeError("fake provider failure"))
    persisted = []
    flushed = []

    async def persist(*args):
        persisted.append(args)

    async def flush(active_ledger, **_kwargs):
        flushed.extend(active_ledger.events)

    monkeypatch.setattr(business_repositories.conversation_repository, "update_conversation_context_summary", persist)
    monkeypatch.setattr(service, "_flush_usage_ledger", flush)
    update = SummaryUpdate(prior_summary=previous, new_turns_text="new turns", new_watermark_id="m-2")

    await service._apply_conversation_summary("u-1", "c-1", update)

    assert persisted == ([("u-1", "c-1", previous, "m-2")] if previous else [])
    assert len(calls) == len(flushed) == 1
    [(_, _, result)] = recorded_gateway
    assert result.status == ResultStatus.FAILED and result.output is None
    assert flushed[0].attempt_id == result.attempts[0].attempt_id


async def test_unrelated_legacy_async_call_still_returns_raw_sdk_response(recorded_gateway, ledger):
    raw = sdk_reply("  legacy text  ")
    client, calls = fake_sdk(raw)

    response = await llm_compat.create_chat_completion_async(
        client, model="test-model", messages=[{"role": "user", "content": "legacy"}]
    )

    assert response is raw
    assert llm_usage.record_response_usage(response) is None
    assert len(calls) == len(ledger.events) == 1
    [(request, _, result)] = recorded_gateway
    assert request.policy_tag == legacy_shim.LEGACY_POLICY_TAG
    assert request.response_contract.schema_id == legacy_shim.LEGACY_SCHEMA_ID
    assert result.output.text == "  legacy text  "
