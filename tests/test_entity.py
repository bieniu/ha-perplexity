"""Tests for the Perplexity entity module."""

from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import probatio
import pytest
from homeassistant.components import ai_task, conversation
from homeassistant.config_entries import SOURCE_REAUTH, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from perplexity import AuthenticationError, PerplexityError
from perplexity.generated.api import FunctionCallOutputItemOutput
from perplexity.types.function_call_output_item import FunctionCallOutputItem
from pytest_homeassistant.common import MockConfigEntry

from custom_components.perplexity.const import DOMAIN
from custom_components.perplexity.entity import (
    _adjust_schema,
    _async_iter_events,
    _convert_content_to_input,
    _format_structured_output,
    _format_tool,
    _prepare_files_for_prompt,
    _transform_stream,
)

from .conftest import function_call_item, message_item, output_item_events


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (
            {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            },
            {
                "type": "object",
                "properties": {
                    "name": {"type": ["string", "null"]},
                    "age": {"type": ["integer", "null"]},
                },
                "required": ["name", "age"],
            },
        ),
        ({"type": "object"}, {"type": "object"}),
        (
            {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name"],
            },
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": ["integer", "null"]},
                },
                "required": ["name", "age"],
            },
        ),
        (
            {
                "type": "array",
                "items": {"type": "object", "properties": {"id": {"type": "integer"}}},
            },
            {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": ["integer", "null"]}},
                    "required": ["id"],
                },
            },
        ),
        ({"type": "array"}, {"type": "array"}),
        (
            {
                "type": "object",
                "properties": {
                    "nested": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                    },
                },
            },
            {
                "type": "object",
                "properties": {
                    "nested": {
                        "type": ["object", "null"],
                        "properties": {"value": {"type": ["string", "null"]}},
                        "required": ["value"],
                    },
                },
                "required": ["nested"],
            },
        ),
        (
            {
                "type": "object",
                "properties": {
                    "x": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
                },
            },
            {
                "type": "object",
                "properties": {
                    "x": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
                },
                "required": ["x"],
            },
        ),
    ],
)
def test_adjust_schema(schema: dict[str, Any], expected: dict[str, Any]) -> None:
    """Test _adjust_schema makes every property required."""
    _adjust_schema(schema)

    assert schema == expected


def test_format_structured_output_without_llm_api() -> None:
    """Test _format_structured_output without LLM API."""
    schema = probatio.Schema({probatio.Required("key"): str})
    result = _format_structured_output("test_name", schema, None)

    assert result
    assert isinstance(result["json_schema"], dict)
    assert result["json_schema"]["name"] == "test_name"
    assert result["json_schema"]["strict"] is True
    assert "schema" in result["json_schema"]


def test_format_structured_output_with_llm_api() -> None:
    """Test _format_structured_output with LLM API."""
    schema = probatio.Schema({probatio.Required("key"): str})
    mock_llm_api = MagicMock()
    mock_llm_api.custom_serializer = llm.selector_serializer

    result = _format_structured_output("test_name", schema, mock_llm_api)

    assert result["type"] == "json_schema"
    assert isinstance(result["json_schema"], dict)
    assert result["json_schema"]["name"] == "test_name"


def test_convert_content_to_input() -> None:
    """Test chat log content becomes Agent API input items in order."""
    content = [
        conversation.SystemContent(content="You are a helpful assistant."),
        conversation.UserContent(content="Turn on the light"),
        conversation.AssistantContent(
            agent_id="test_agent",
            content="Sure.",
            tool_calls=[
                llm.ToolInput(
                    id="call_1",
                    tool_name="intent__HassTurnOn",
                    tool_args={"name": "light"},
                )
            ],
            native={"call_1": "c2ln"},
        ),
        conversation.ToolResultContent(
            agent_id="test_agent",
            tool_call_id="call_1",
            tool_name="intent__HassTurnOn",
            result=llm.ToolResult(data={"speech": {}}),
        ),
        conversation.AssistantContent(agent_id="test_agent", content=None),
        conversation.AssistantContent(agent_id="test_agent", content="Done"),
    ]

    assert _convert_content_to_input(content) == [
        {"type": "message", "role": "user", "content": "Turn on the light"},
        {"type": "message", "role": "assistant", "content": "Sure."},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "intent__HassTurnOn",
            "arguments": '{"name":"light"}',
            "thought_signature": "c2ln",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "name": "intent__HassTurnOn",
            "output": '{"data":{"speech":{}},"error":false}',
            "thought_signature": "c2ln",
        },
        {"type": "message", "role": "assistant", "content": "Done"},
    ]


def test_convert_content_to_input_foreign_native() -> None:
    """Test native data of other agents is not treated as signatures."""
    content = [
        conversation.AssistantContent(
            agent_id="other_agent",
            content=None,
            tool_calls=[llm.ToolInput(id="call_1", tool_name="x", tool_args={})],
            native=object(),
        ),
        conversation.ToolResultContent(
            agent_id="other_agent",
            tool_call_id="call_1",
            tool_name="x",
            result=llm.ToolResult(data={}, error=True),
        ),
    ]

    assert _convert_content_to_input(content) == [
        {"type": "function_call", "call_id": "call_1", "name": "x", "arguments": "{}"},
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "name": "x",
            "output": '{"data":{},"error":true}',
        },
    ]


class _TimerTool(llm.Tool):
    """Tool with a top-level combinator in its schema, like HassStartTimer."""

    name = "intent__HassStartTimer"
    description = "Starts a new timer"
    parameters = probatio.Schema(
        {
            probatio.Required(probatio.Any("hours", "minutes")): int,
            probatio.Optional("name"): str,
            probatio.Optional("nested"): probatio.Any(str, int),
        }
    )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        """Never called."""
        return llm.ToolResult(data={})


def test_format_tool() -> None:
    """Test a tool schema keeps nested but drops top-level combinators."""
    result = _format_tool(_TimerTool(), llm.selector_serializer)

    assert result["type"] == "function"
    assert result["name"] == "intent__HassStartTimer"
    assert result["description"] == "Starts a new timer"
    assert result["strict"] is False
    parameters = result["parameters"]
    assert "anyOf" not in parameters
    assert set(parameters["properties"]) == {"hours", "minutes", "name", "nested"}
    assert "anyOf" in parameters["properties"]["nested"]


def test_format_tool_without_description() -> None:
    """Test the description is omitted when the tool has none."""
    tool = _TimerTool()
    tool.description = None

    assert "description" not in _format_tool(tool, None)


def _chunk(chunk_type: str, delta: str | None = None) -> MagicMock:
    """Return a mock stream chunk."""
    return MagicMock(
        type=chunk_type, delta=delta, response=MagicMock(status="completed")
    )


async def _as_stream(chunks: Sequence[Any]) -> AsyncGenerator[Any]:
    """Yield the given chunks as an async stream."""
    for chunk in chunks:
        yield chunk


async def test_async_iter_events_skips_terminal_events() -> None:
    """Test terminal events are consumed and the rest is passed through."""
    stream = _as_stream(
        [
            _chunk("response.created"),
            _chunk("response.output_text.delta", delta="Hello"),
            _chunk("response.reasoning.started"),
            _chunk("response.completed"),
        ]
    )

    assert [c.type async for c in _async_iter_events(stream, "Perplexity")] == [
        "response.created",
        "response.output_text.delta",
        "response.reasoning.started",
    ]


_TURN_ON = function_call_item("intent__HassTurnOn", '{"name":"light"}')
_SIGNED = function_call_item(
    "llm__GetDateTime", "", call_id="call_2", thought_signature="c2ln"
)
_TURN_ON_INPUT = llm.ToolInput(
    id="call_1", tool_name="intent__HassTurnOn", tool_args={"name": "light"}
)


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (
            [
                _chunk("response.created"),
                _chunk("response.output_text.delta", delta="Hi"),
                _chunk("response.output_text.delta", delta="!"),
            ],
            [{"role": "assistant"}, {"content": "Hi"}, {"content": "!"}],
        ),
        (
            [output_item_events(message_item())[0], _chunk("response.completed")],
            [{"role": "assistant"}, {"content": ""}],
        ),
        (
            [
                output_item_events(message_item())[0],
                _chunk("response.output_text.delta", delta="Hi"),
                output_item_events(message_item())[0],
                _chunk("response.output_text.delta", delta="!"),
            ],
            [{"role": "assistant"}, {"content": "Hi"}, {"content": "!"}],
        ),
        (
            [*output_item_events(_TURN_ON), _chunk("response.completed")],
            [{"role": "assistant", "tool_calls": [_TURN_ON_INPUT]}],
        ),
        (
            [
                *output_item_events(_TURN_ON),
                output_item_events(message_item())[0],
                _chunk("response.output_text.delta", delta="Done"),
            ],
            [
                {"role": "assistant", "tool_calls": [_TURN_ON_INPUT]},
                {"role": "assistant"},
                {"content": "Done"},
            ],
        ),
        (
            [output_item_events(_TURN_ON)[1]],
            [{"role": "assistant", "tool_calls": [_TURN_ON_INPUT]}],
        ),
        (
            [*output_item_events(_SIGNED)],
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        llm.ToolInput(
                            id="call_2", tool_name="llm__GetDateTime", tool_args={}
                        )
                    ],
                    "native": {"call_2": "c2ln"},
                }
            ],
        ),
    ],
)
async def test_transform_stream(
    chunks: list[Any], expected: list[dict[str, Any]]
) -> None:
    """Test output items and text deltas become chat log deltas."""
    assert [
        d async for d in _transform_stream(_as_stream(chunks), "Perplexity")
    ] == expected


_TURN_ON_ITEM = {
    "id": "fc_call_1",
    "call_id": "call_1",
    "name": "intent__HassTurnOn",
    "arguments": '{"name":"light"}',
    "status": "completed",
    "type": "function_call",
}


@pytest.mark.parametrize(
    "item",
    [
        FunctionCallOutputItem.model_validate(_TURN_ON_ITEM),
        FunctionCallOutputItemOutput.model_validate(_TURN_ON_ITEM),
        _TURN_ON_ITEM,
    ],
)
async def test_transform_stream_item_class(item: object) -> None:
    """Test tool calls are kept whichever SDK class or raw dict the stream builds."""
    stream = _as_stream([SimpleNamespace(type="response.output_item.done", item=item)])

    deltas = [d async for d in _transform_stream(stream, "Perplexity")]

    assert deltas == [{"role": "assistant", "tool_calls": [_TURN_ON_INPUT]}]


async def test_transform_stream_dict_message_item() -> None:
    """Test a message item the SDK could not validate still opens the role."""
    stream = _as_stream(
        [
            SimpleNamespace(
                type="response.output_item.added",
                item={
                    "content": None,
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                },
            ),
            _chunk("response.output_text.delta", delta="Włączone."),
        ]
    )

    deltas = [d async for d in _transform_stream(stream, "Perplexity")]

    assert deltas == [{"role": "assistant"}, {"content": "Włączone."}]


async def test_transform_stream_no_output() -> None:
    """Test a stream without any output raises a translated error."""
    stream = _as_stream([_chunk("response.created"), _chunk("response.completed")])

    with pytest.raises(HomeAssistantError) as exc_info:
        _ = [d async for d in _transform_stream(stream, "Perplexity")]

    assert exc_info.value.translation_key == "no_assistant_response"
    assert exc_info.value.translation_placeholders == {"entry": "Perplexity"}


@pytest.mark.parametrize("arguments", ["{not json", "[]"])
async def test_transform_stream_invalid_arguments(arguments: str) -> None:
    """Test unusable tool arguments raise a translated error."""
    stream = _as_stream(
        output_item_events(function_call_item("llm__GetDateTime", arguments))
    )

    with pytest.raises(HomeAssistantError) as exc_info:
        _ = [d async for d in _transform_stream(stream, "Perplexity")]

    assert exc_info.value.translation_key == "invalid_tool_arguments"
    assert exc_info.value.translation_placeholders == {"entry": "Perplexity"}


def test_prepare_files_for_prompt_file_not_exists() -> None:
    """Test _prepare_files_for_prompt with non-existent file."""
    with pytest.raises(HomeAssistantError, match="file_not_found"):
        _prepare_files_for_prompt([(Path("/non/existent/file.png"), "image/png")])


def test_prepare_files_for_prompt_non_image(tmp_path: Path) -> None:
    """Test _prepare_files_for_prompt with non-image file."""
    test_file = tmp_path / "test.txt"
    test_file.write_text("test content")

    with pytest.raises(HomeAssistantError, match="unsupported_file_type"):
        _prepare_files_for_prompt([(test_file, "text/plain")])


@pytest.mark.parametrize("mime_type", ["image/png", None])
def test_prepare_files_for_prompt(tmp_path: Path, mime_type: str | None) -> None:
    """Test _prepare_files_for_prompt with an image, guessing a missing mime type."""
    test_file = tmp_path / "test.png"
    test_file.write_bytes(b"fake-png")

    assert _prepare_files_for_prompt([(test_file, mime_type)]) == [
        {"type": "input_image", "image_url": "data:image/png;base64,ZmFrZS1wbmc="}
    ]


async def test_ai_task_api_error(
    hass: HomeAssistant,
    mock_setup_entry: MockConfigEntry,
    mock_perplexity_client: MagicMock,
) -> None:
    """Test AI task with Perplexity API error."""
    mock_perplexity_client.responses.create.side_effect = PerplexityError("API Error")

    with pytest.raises(HomeAssistantError, match="Error talking to Perplexity API"):
        await ai_task.async_generate_data(
            hass,
            task_name="Test task",
            entity_id="ai_task.fast",
            instructions="Test instructions",
        )


async def test_ai_task_authentication_error(
    hass: HomeAssistant,
    mock_setup_entry: MockConfigEntry,
    mock_perplexity_client: MagicMock,
) -> None:
    """Test AI task with authentication error."""
    mock_perplexity_client.responses.create.side_effect = AuthenticationError(
        "Invalid API key", response=MagicMock(), body=None
    )

    with pytest.raises(HomeAssistantError, match="Authentication failed"):
        await ai_task.async_generate_data(
            hass,
            task_name="Test task",
            entity_id="ai_task.fast",
            instructions="Test instructions",
        )

    assert mock_setup_entry.state is ConfigEntryState.LOADED

    flows = hass.config_entries.flow.async_progress()
    assert len(flows) == 1

    flow = flows[0]
    assert flow.get("step_id") == "reauth_confirm"
    assert flow.get("handler") == DOMAIN

    assert "context" in flow
    assert flow["context"].get("source") == SOURCE_REAUTH
    assert flow["context"].get("entry_id") == mock_setup_entry.entry_id


async def test_ai_task_requires_action_status(
    hass: HomeAssistant,
    mock_setup_entry: MockConfigEntry,
    mock_perplexity_client: MagicMock,
) -> None:
    """Test a response completed with the requires_action status is accepted."""
    stream = _as_stream(
        [
            _chunk("response.output_text.delta", delta="done"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="requires_action", error=None),
            ),
        ]
    )
    mock_perplexity_client.responses.create = AsyncMock(return_value=stream)

    result = await ai_task.async_generate_data(
        hass,
        task_name="Test task",
        entity_id="ai_task.fast",
        instructions="Test instructions",
    )

    assert result.data == "done"


@pytest.mark.parametrize(
    ("chunk", "translation_key", "placeholders"),
    [
        (
            SimpleNamespace(type="response.cancelled", error={"message": "Stopped"}),
            "api_error",
            {"entry": "Perplexity", "error": "Stopped"},
        ),
        (
            SimpleNamespace(type="response.cancelled"),
            "response_failed",
            {"entry": "Perplexity", "status": "response.cancelled"},
        ),
        (
            SimpleNamespace(type="error", error={"message": "Upstream timeout"}),
            "api_error",
            {"entry": "Perplexity", "error": "Upstream timeout"},
        ),
        (
            SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(
                    incomplete_details={"reason": "max_output_tokens"}
                ),
            ),
            "response_incomplete",
            {"entry": "Perplexity", "reason": "max_output_tokens"},
        ),
        (
            SimpleNamespace(
                type="response.incomplete",
                response=SimpleNamespace(incomplete_details=None),
            ),
            "response_incomplete_no_reason",
            {"entry": "Perplexity"},
        ),
        (
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="incomplete",
                    incomplete_details={"reason": "max_output_tokens"},
                ),
            ),
            "response_incomplete",
            {"entry": "Perplexity", "reason": "max_output_tokens"},
        ),
        (
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="failed", error=SimpleNamespace(message="Model error")
                ),
            ),
            "api_error",
            {"entry": "Perplexity", "error": "Model error"},
        ),
        (
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(status="cancelled", error=None),
            ),
            "response_failed",
            {"entry": "Perplexity", "status": "cancelled"},
        ),
    ],
)
async def test_ai_task_stream_terminal_error(
    hass: HomeAssistant,
    mock_setup_entry: MockConfigEntry,
    mock_perplexity_client: MagicMock,
    chunk: SimpleNamespace,
    translation_key: str,
    placeholders: dict[str, str],
) -> None:
    """Test AI task raises on every non-successful stream terminal."""
    stream = _as_stream([_chunk("response.output_text.delta", delta="partial"), chunk])
    mock_perplexity_client.responses.create = AsyncMock(return_value=stream)

    with pytest.raises(HomeAssistantError) as exc_info:
        await ai_task.async_generate_data(
            hass,
            task_name="Test task",
            entity_id="ai_task.fast",
            instructions="Test instructions",
        )

    assert exc_info.value.translation_key == translation_key
    assert exc_info.value.translation_placeholders == placeholders
