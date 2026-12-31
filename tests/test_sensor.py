"""Tests for the Perplexity token usage sensors."""

from collections.abc import AsyncGenerator
from contextlib import AbstractContextManager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.components import ai_task, conversation
from homeassistant.const import Platform
from homeassistant.core import Context, HomeAssistant, State
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from perplexity.generated.api import (
    OutputTokensDetailsOutput,
    ResponsesUsageInputTokensDetailsOutput,
    ResponsesUsageOutput,
)
from perplexity.types import DecisionCreateResponse
from pytest_homeassistant.common import (
    MockConfigEntry,
    mock_restore_cache_with_extra_data,
    snapshot_platform,
)
from syrupy.assertion import SnapshotAssertion

from .conftest import create_mock_stream, function_call_item

TURN_ON_ARGUMENTS = '{"name": "living room", "domain": ["light"]}'

# Distinct titles keep the generated entity IDs of the three subentries apart
CONVERSATION_SENSORS = (
    "sensor.chat_input_tokens",
    "sensor.chat_cached_input_tokens",
    "sensor.chat_output_tokens",
    "sensor.chat_reasoning_tokens",
)
AI_TASK_SENSORS = (
    "sensor.task_input_tokens",
    "sensor.task_cached_input_tokens",
    "sensor.task_output_tokens",
    "sensor.task_reasoning_tokens",
)
EVALUATE_SENSORS = ("sensor.decider_input_tokens", "sensor.decider_output_tokens")
ALL_SENSORS = (*CONVERSATION_SENSORS, *AI_TASK_SENSORS, *EVALUATE_SENSORS)

FULL_USAGE = ResponsesUsageOutput(
    input_tokens=1500,
    output_tokens=42,
    total_tokens=1542,
    input_tokens_details=ResponsesUsageInputTokensDetailsOutput(cached_tokens=1024),
    output_tokens_details=OutputTokensDetailsOutput(reasoning_tokens=18),
)
ZEROS = ("0", "0", "0", "0")


@pytest.fixture(autouse=True)
def _titles(hass: HomeAssistant, mock_config_entry: MockConfigEntry) -> None:
    """Give each subentry its own title."""
    for subentry in mock_config_entry.subentries.values():
        hass.config_entries.async_update_subentry(
            mock_config_entry,
            subentry,
            title={
                "ulid-ai-task": "Task",
                "ulid-conversation": "Chat",
                "ulid-evaluate": "Decider",
            }[subentry.subentry_id],
        )


def _states(hass: HomeAssistant, entity_ids: tuple[str, ...]) -> tuple[str, ...]:
    """Return the states of the given entities."""
    states = tuple(hass.states.get(entity_id) for entity_id in entity_ids)
    assert None not in states
    return tuple(state.state for state in states if state)


def _serve(mock_perplexity_client: MagicMock, *streams: AsyncGenerator[Any]) -> None:
    """Serve the given streams in order for subsequent requests."""
    mock_perplexity_client.responses.create = AsyncMock(side_effect=list(streams))


async def _converse(hass: HomeAssistant) -> conversation.ConversationResult:
    """Send a message to the conversation agent."""
    return await conversation.async_converse(
        hass, "Hello", None, Context(), agent_id="conversation.chat"
    )


async def _truncated_stream(event: SimpleNamespace) -> AsyncGenerator[Any]:
    """Yield a stream ending with a truncation event carrying usage."""
    yield MagicMock(type="response.created")
    yield event


def _incomplete_events(usage: ResponsesUsageOutput) -> tuple[SimpleNamespace, ...]:
    """Return the two ways a truncated response is reported."""
    details = {"reason": "max_output_tokens"}
    return (
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                status="incomplete", incomplete_details=details, usage=usage
            ),
        ),
        SimpleNamespace(
            type="response.incomplete",
            response=SimpleNamespace(incomplete_details=details, usage=usage),
        ),
    )


@pytest.mark.usefixtures("entity_registry_enabled_by_default")
async def test_sensors(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    mock_perplexity_client: MagicMock,
    entity_registry: er.EntityRegistry,
    snapshot: SnapshotAssertion,
) -> None:
    """Test the token usage sensors of every subentry type."""
    with patch("custom_components.perplexity.PLATFORMS", [Platform.SENSOR]):
        await hass.config_entries.async_setup(mock_config_entry.entry_id)
        await hass.async_block_till_done()

    await snapshot_platform(hass, entity_registry, snapshot, mock_config_entry.entry_id)


@pytest.mark.usefixtures("mock_setup_entry")
async def test_sensors_disabled_by_default(
    hass: HomeAssistant, entity_registry: er.EntityRegistry
) -> None:
    """Test the sensors are registered but disabled."""
    for entity_id in ALL_SENSORS:
        entry = entity_registry.async_get(entity_id)
        assert entry is not None
        assert entry.disabled_by is er.RegistryEntryDisabler.INTEGRATION
        assert hass.states.get(entity_id) is None


@pytest.mark.usefixtures("entity_registry_enabled_by_default", "mock_setup_entry")
@pytest.mark.parametrize(
    ("sensor_ids", "primary_id"),
    [
        (CONVERSATION_SENSORS, "conversation.chat"),
        (AI_TASK_SENSORS, "ai_task.task"),
        (EVALUATE_SENSORS, "ai_task.decider"),
    ],
)
async def test_sensors_share_device_with_primary_entity(
    mock_config_entry: MockConfigEntry,
    device_registry: dr.DeviceRegistry,
    entity_registry: er.EntityRegistry,
    sensor_ids: tuple[str, ...],
    primary_id: str,
) -> None:
    """Test a subentry's sensors attach to its device and subentry."""
    primary = entity_registry.async_get(primary_id)
    assert primary is not None
    assert primary.device_id is not None
    assert primary.config_subentry_id is not None
    assert device_registry.async_get(primary.device_id) is not None

    for entity_id in sensor_ids:
        entry = entity_registry.async_get(entity_id)
        assert entry is not None
        assert entry.device_id == primary.device_id
        assert entry.config_subentry_id == primary.config_subentry_id
        assert entry.config_entry_id == mock_config_entry.entry_id


@pytest.mark.usefixtures("entity_registry_enabled_by_default", "mock_setup_entry")
async def test_usage_starts_at_zero(hass: HomeAssistant) -> None:
    """Test every sensor starts at zero."""
    assert set(_states(hass, ALL_SENSORS)) == {"0"}


@pytest.mark.usefixtures("entity_registry_enabled_by_default", "mock_setup_entry")
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (FULL_USAGE, ("1500", "1024", "42", "18")),
        # Older responses report cache hits only under this key
        (
            ResponsesUsageOutput(
                input_tokens=100,
                output_tokens=5,
                total_tokens=105,
                input_tokens_details=ResponsesUsageInputTokensDetailsOutput(
                    cache_read_input_tokens=64
                ),
            ),
            ("100", "64", "5", "0"),
        ),
        # Items the SDK failed to validate stay raw dicts
        (
            {
                "input_tokens": 7,
                "output_tokens": 3,
                "input_tokens_details": {"cached_tokens": 2},
                "output_tokens_details": {"reasoning_tokens": 1},
            },
            ("7", "2", "3", "1"),
        ),
        (None, ZEROS),
        ({}, ZEROS),
        (
            {"input_tokens": 0, "output_tokens": 0},
            ZEROS,
        ),
        (
            {
                "input_tokens": -5,
                "output_tokens": -1,
                "input_tokens_details": {"cached_tokens": -2},
                "output_tokens_details": {"reasoning_tokens": -3},
            },
            ZEROS,
        ),
        # Only plain non-negative integers are counts
        (
            {
                "input_tokens": True,
                "output_tokens": "12",
                "input_tokens_details": {"cached_tokens": 1.5},
            },
            ZEROS,
        ),
    ],
)
async def test_conversation_usage(
    hass: HomeAssistant,
    mock_perplexity_client: MagicMock,
    usage: object,
    expected: tuple[str, ...],
) -> None:
    """Test one request adds the reported counts and nothing leaks elsewhere."""
    _serve(mock_perplexity_client, create_mock_stream("Hi", usage=usage))

    await _converse(hass)

    assert _states(hass, CONVERSATION_SENSORS) == expected
    assert set(_states(hass, AI_TASK_SENSORS)) == {"0"}
    assert set(_states(hass, EVALUATE_SENSORS)) == {"0"}


@pytest.mark.usefixtures("entity_registry_enabled_by_default", "mock_setup_entry")
async def test_conversation_usage_accumulates(
    hass: HomeAssistant, mock_perplexity_client: MagicMock
) -> None:
    """Test a second turn adds to the running totals."""
    _serve(
        mock_perplexity_client,
        create_mock_stream("Hi", usage=FULL_USAGE),
        create_mock_stream("Again", usage=FULL_USAGE),
    )

    await _converse(hass)
    await _converse(hass)

    assert _states(hass, CONVERSATION_SENSORS) == ("3000", "2048", "84", "36")


@pytest.mark.usefixtures("entity_registry_enabled_by_default", "mock_setup_entry")
async def test_conversation_usage_counts_each_tool_iteration_once(
    hass: HomeAssistant, mock_perplexity_client: MagicMock
) -> None:
    """Test every request of the tool loop reports its own usage once."""
    _serve(
        mock_perplexity_client,
        create_mock_stream(
            tool_calls=[function_call_item("llm__GetDateTime", "{}")], usage=FULL_USAGE
        ),
        create_mock_stream("It is noon.", usage=FULL_USAGE),
    )

    await _converse(hass)

    assert _states(hass, CONVERSATION_SENSORS) == ("3000", "2048", "84", "36")


@pytest.mark.usefixtures("entity_registry_enabled_by_default", "mock_setup_entry")
@pytest.mark.parametrize("event_index", [0, 1])
async def test_truncated_response_still_counts_usage(
    hass: HomeAssistant, mock_perplexity_client: MagicMock, event_index: int
) -> None:
    """Test a truncated, billed response counts its tokens and then fails."""
    event = _incomplete_events(FULL_USAGE)[event_index]
    _serve(mock_perplexity_client, _truncated_stream(event))

    result = await _converse(hass)

    assert result.response.response_type.value == "error"
    assert _states(hass, CONVERSATION_SENSORS) == ("1500", "1024", "42", "18")


@pytest.mark.usefixtures("entity_registry_enabled_by_default", "mock_setup_entry")
async def test_ai_task_generate_data_usage(
    hass: HomeAssistant, mock_perplexity_client: MagicMock
) -> None:
    """Test generating data adds usage to the AI task sensors only."""
    _serve(mock_perplexity_client, create_mock_stream("Done", usage=FULL_USAGE))

    await ai_task.async_generate_data(
        hass, task_name="Test task", entity_id="ai_task.task", instructions="Do it"
    )

    assert _states(hass, AI_TASK_SENSORS) == ("1500", "1024", "42", "18")
    assert set(_states(hass, CONVERSATION_SENSORS)) == {"0"}


@pytest.mark.usefixtures("entity_registry_enabled_by_default", "mock_setup_entry")
@pytest.mark.parametrize(
    ("answers", "expectation"),
    [
        ({"rain": {"type": "noul", "noul": 0.8}}, nullcontext()),
        # An answer type that does not match the question is rejected after billing
        (
            {
                "rain": {
                    "type": "choice",
                    "choice": "a",
                    "confidence": 0.5,
                    "probabilities": {"a": 1},
                }
            },
            pytest.raises(HomeAssistantError),
        ),
    ],
)
async def test_evaluate_usage(
    hass: HomeAssistant,
    mock_perplexity_client: MagicMock,
    answers: dict[str, Any],
    expectation: AbstractContextManager[Any],
) -> None:
    """Test evaluation usage counts whether or not the answers are usable."""
    mock_perplexity_client.decisions.create.return_value = DecisionCreateResponse(
        model="pplx-decider-latest",
        usage={"input_tokens": 120, "output_tokens": 15},
        answers=answers,
    )
    evaluate = ai_task.async_evaluate(
        hass,
        task_name="Weather check",
        entity_id="ai_task.decider",
        state="Overcast",
        questions={"rain": {"type": "noul", "instructions": "Will it rain?"}},
    )

    with expectation:
        await evaluate

    assert _states(hass, EVALUATE_SENSORS) == ("120", "15")
    assert set(_states(hass, CONVERSATION_SENSORS)) == {"0"}


@pytest.mark.usefixtures("entity_registry_enabled_by_default")
@pytest.mark.parametrize(
    ("restored", "expected_input", "expected_output"),
    [
        (100000, "101500", "42"),
        (12.0, "1512", "42"),
        # A sensor that was unavailable has no number to restore
        (None, "1500", "42"),
        ("unknown", "1500", "42"),
    ],
)
async def test_restore_usage(
    hass: HomeAssistant,
    mock_perplexity_client: MagicMock,
    mock_config_entry: MockConfigEntry,
    restored: object,
    expected_input: str,
    expected_output: str,
) -> None:
    """Test totals survive a restart and keep accumulating."""
    mock_restore_cache_with_extra_data(
        hass,
        (
            (
                State("sensor.chat_input_tokens", ""),
                {"native_value": restored, "native_unit_of_measurement": "tokens"},
            ),
        ),
    )
    await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    _serve(mock_perplexity_client, create_mock_stream("Hi", usage=FULL_USAGE))

    await _converse(hass)

    assert _states(hass, ("sensor.chat_input_tokens", "sensor.chat_output_tokens")) == (
        expected_input,
        expected_output,
    )
