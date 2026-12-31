"""Tests for the structured output schema conversion."""

from copy import deepcopy
from typing import Any

import probatio
import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.perplexity.schema import adjust_schema


@pytest.mark.parametrize(
    "field",
    [
        {"type": "string"},
        {"type": ["string", "integer"]},
        {"type": ["string", "null"]},
        {"type": "string", "enum": ["a", "b"]},
        {"type": ["string", "null"], "enum": ["a", None]},
        {"enum": ["a", 1]},
        {"type": "string", "const": "a"},
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"oneOf": [{"type": "string"}, {"type": "null"}]},
        {"type": "string", "allOf": [{"enum": ["a", "b"]}]},
        {"type": "string", "not": {"enum": [None, "b"]}},
        {"type": "string", "format": "entity_id"},
        {"$ref": "#/$defs/value"},
    ],
)
def test_optional_fields(field: dict[str, Any]) -> None:
    """Optional fields accept null without weakening non-null constraints."""
    schema = {
        "type": "object",
        "properties": {"value": deepcopy(field)},
        "$defs": {"value": {"type": "string"}},
    }

    adjust_schema(schema)

    validator = probatio.from_json_schema(schema)
    validator({"value": None})
    validator({"value": "a"})
    with pytest.raises(probatio.Invalid):
        validator({})
    with pytest.raises(probatio.Invalid):
        validator({"value": []})
    assert schema["required"] == ["value"]

    adjusted = deepcopy(schema)
    adjust_schema(schema)
    assert schema == adjusted


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        (True, {"anyOf": [True, {"type": "null"}]}),
        (False, {"anyOf": [False, {"type": "null"}]}),
        ({}, {"anyOf": [{}, {"type": "null"}]}),
        ({"type": "null"}, {"type": ["null"]}),
        (
            {"type": "string", "enum": ["a", "b"]},
            {"type": ["string", "null"], "enum": ["a", "b", None]},
        ),
        (
            {"type": ["string", "integer"]},
            {"type": ["string", "integer", "null"]},
        ),
        (
            {"type": "string", "format": "entity_id"},
            {"type": ["string", "null"]},
        ),
        (
            {"type": "string", "format": "date-time"},
            {"type": ["string", "null"], "format": "date-time"},
        ),
    ],
)
def test_make_nullable(field: dict[str, Any] | bool, expected: dict[str, Any]) -> None:
    """Optional fields become required and nullable."""
    schema = {"type": "object", "properties": {"value": field}}

    adjust_schema(schema)

    assert schema == {
        "type": "object",
        "properties": {"value": expected},
        "required": ["value"],
    }


@pytest.mark.parametrize("field", [True, False, {}, {"type": "null"}])
def test_optional_untyped_fields(field: dict[str, Any] | bool) -> None:
    """Boolean, empty and null schemas accept null once optional."""
    schema = {"type": "object", "properties": {"value": deepcopy(field)}}

    adjust_schema(schema)

    validator = probatio.from_json_schema(schema)
    validator({"value": None})
    with pytest.raises(probatio.Invalid):
        validator({})


def test_adjust_boolean_schema() -> None:
    """Boolean schemas are left alone."""
    adjust_schema(schema=True)


@pytest.mark.parametrize("schema_type", ["object", ["object", "null"]])
def test_nested_schemas(schema_type: str | list[str]) -> None:
    """Containers, union branches and definitions are visited recursively."""
    schema = {
        "type": schema_type,
        "properties": {
            "value": {"type": "string"},
            "children": {
                "type": ["array", "null"],
                "items": {"anyOf": [{"$ref": "#/$defs/child"}, {"type": "null"}]},
            },
        },
        "required": ["value"],
        "$defs": {
            "child": {"type": "object", "properties": {"name": {"type": "string"}}}
        },
    }

    adjust_schema(schema)

    validator = probatio.from_json_schema(schema)
    validator({"value": "a", "children": [{"name": None}, None]})
    with pytest.raises(probatio.Invalid):
        validator({"value": None, "children": None})
    with pytest.raises(probatio.Invalid):
        validator({"value": "a", "children": [{}]})


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("$defs", {"x": {"type": "string", "format": "entity_id"}}),
        ("definitions", {"x": {"type": "string", "format": "entity_id"}}),
        ("patternProperties", {"x": {"type": "string", "format": "entity_id"}}),
        ("dependentSchemas", {"x": {"type": "string", "format": "entity_id"}}),
        ("anyOf", [{"type": "string", "format": "entity_id"}]),
        ("oneOf", [{"type": "string", "format": "entity_id"}]),
        ("allOf", [{"type": "string", "format": "entity_id"}]),
        ("prefixItems", [{"type": "string", "format": "entity_id"}]),
        ("items", {"type": "string", "format": "entity_id"}),
        ("contains", {"type": "string", "format": "entity_id"}),
        ("additionalProperties", {"type": "string", "format": "entity_id"}),
        ("propertyNames", {"type": "string", "format": "entity_id"}),
        ("not", {"type": "string", "format": "entity_id"}),
        ("if", {"type": "string", "format": "entity_id"}),
        ("then", {"type": "string", "format": "entity_id"}),
        ("else", {"type": "string", "format": "entity_id"}),
    ],
)
def test_selector_format_stripped_everywhere(
    keyword: str, value: dict[str, Any] | list[dict[str, Any]]
) -> None:
    """Selector formats are removed from every schema location."""
    schema = {"type": "object", keyword: value}

    adjust_schema(schema)

    assert "entity_id" not in str(schema)


def test_property_named_format_is_kept() -> None:
    """A property called `format` is not mistaken for the keyword."""
    schema = {
        "type": "object",
        "properties": {"format": {"type": "string", "format": "entity_id"}},
    }

    adjust_schema(schema)

    assert schema == {
        "type": "object",
        "properties": {"format": {"type": ["string", "null"]}},
        "required": ["format"],
    }


def test_optional_object_in_optional_object() -> None:
    """Nested optional objects become required and nullable at every level."""
    schema = {
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "properties": {
                    "inner": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                    }
                },
            }
        },
    }

    adjust_schema(schema)

    assert schema == {
        "type": "object",
        "properties": {
            "outer": {
                "type": ["object", "null"],
                "properties": {
                    "inner": {
                        "type": ["object", "null"],
                        "properties": {"value": {"type": ["string", "null"]}},
                        "required": ["value"],
                    }
                },
                "required": ["inner"],
            }
        },
        "required": ["outer"],
    }


@pytest.mark.parametrize(
    ("target", "reference", "valid"),
    [
        (
            {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            "#/properties/value/anyOf/0",
            "a",
        ),
        ({"type": "string"}, "#/properties/value", "a"),
        (
            {"type": "object", "properties": {"a/b~c d": {"type": "string"}}},
            "#/properties/value/properties/a~1b~0c%20d",
            "a",
        ),
    ],
)
@pytest.mark.parametrize("field_order", [["value", "alias"], ["alias", "value"]])
def test_reference_targets(
    target: dict[str, Any], reference: str, valid: str, field_order: list[str]
) -> None:
    """References keep their constraints when their targets become nullable."""
    fields = {"value": deepcopy(target), "alias": {"$ref": reference}}
    schema = {
        "type": "object",
        "properties": {name: fields[name] for name in field_order},
        "required": ["alias"],
    }

    adjust_schema(schema)

    validator = probatio.from_json_schema(schema)
    validator({"value": None, "alias": valid})
    with pytest.raises(probatio.Invalid):
        validator({"value": None, "alias": None})


def test_root_reference_is_kept() -> None:
    """A reference to the schema root stays as it is."""
    schema = {
        "type": "object",
        "properties": {"child": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}},
    }

    adjust_schema(schema)

    assert schema["properties"]["child"]["anyOf"][0] == {
        "anyOf": [{"$ref": "#"}, {"type": "null"}]
    }
    assert "$defs" not in schema


def test_recursive_reference_targets() -> None:
    """Copied targets keep chained and recursive references without name clashes."""
    schema = {
        "type": "object",
        "properties": {
            "node": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "value": {"$ref": "#/definitions/value"},
                            "child": {"$ref": "#/properties/node/anyOf/0"},
                        },
                        "required": ["value"],
                    },
                    {"type": "null"},
                ]
            },
            "alias": {"$ref": "#/properties/node/anyOf/0"},
        },
        "required": ["alias"],
        "definitions": {"value": {"type": "string"}},
        "$defs": {"_ha_ref_0": {"type": "integer"}},
        "examples": [{"$ref": "This is literal data"}],
    }

    adjust_schema(schema)

    assert set(schema["$defs"]) == {"_ha_ref_0", "__ha_ref_0", "_ha_ref_1"}
    validator = probatio.from_json_schema(schema)
    validator(
        {"node": None, "alias": {"value": "a", "child": {"value": "b", "child": None}}}
    )
    with pytest.raises(probatio.Invalid):
        validator({"node": None, "alias": {"value": None, "child": None}})
    adjusted = deepcopy(schema)
    adjust_schema(schema)
    assert schema == adjusted


@pytest.mark.parametrize(
    ("reference", "translation_key"),
    [
        ("#/$defs/missing", "invalid_schema_reference"),
        ("https://example.com/schema", "unsupported_schema_reference"),
        ("#/properties/value/anyOf/01", "invalid_schema_reference"),
        ("#/properties/value/anyOf/-1", "invalid_schema_reference"),
        ("#/properties/value/anyOf/9", "invalid_schema_reference"),
        ("#/properties/value/anyOf/0/type", "unsupported_schema_reference"),
    ],
)
def test_invalid_reference(reference: str, translation_key: str) -> None:
    """Invalid references fail before the schema is modified."""
    schema = {
        "type": "object",
        "properties": {
            "value": {"anyOf": [{"type": "string"}]},
            "alias": {"$ref": reference},
        },
    }
    original = deepcopy(schema)

    with pytest.raises(HomeAssistantError) as exc_info:
        adjust_schema(schema)

    assert exc_info.value.translation_key == translation_key
    assert exc_info.value.translation_placeholders == {"reference": reference}
    assert schema == original


@pytest.mark.parametrize("target", [True, False])
def test_boolean_reference_target(target: bool) -> None:
    """Boolean schema targets stay valid after moving to definitions."""
    schema = {
        "type": "object",
        "properties": {"value": target, "alias": {"$ref": "#/properties/value"}},
    }

    adjust_schema(schema)

    assert schema["$defs"] == {"_ha_ref_0": target}
    validator = probatio.from_json_schema(schema)
    validator({"value": None, "alias": None})
