"""Sensor platform for Perplexity."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import override

from homeassistant.components.sensor import (
    RestoreSensor,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import PerplexityConfigEntry
from .const import SIGNAL_USAGE, SUBENTRY_TYPE_AI_TASK_EVALUATE
from .entity import TokenUsage, get_device_info

PARALLEL_UPDATES = 0


@dataclass(frozen=True, kw_only=True)
class PerplexityUsageSensorEntityDescription(SensorEntityDescription):
    """Describes a Perplexity token usage sensor."""

    value_fn: Callable[[TokenUsage], int]


INPUT_TOKENS = PerplexityUsageSensorEntityDescription(
    key="input_tokens",
    translation_key="input_tokens",
    value_fn=lambda usage: usage.input_tokens,
)
CACHED_INPUT_TOKENS = PerplexityUsageSensorEntityDescription(
    key="cached_input_tokens",
    translation_key="cached_input_tokens",
    value_fn=lambda usage: usage.cached_input_tokens,
)
OUTPUT_TOKENS = PerplexityUsageSensorEntityDescription(
    key="output_tokens",
    translation_key="output_tokens",
    value_fn=lambda usage: usage.output_tokens,
)
REASONING_TOKENS = PerplexityUsageSensorEntityDescription(
    key="reasoning_tokens",
    translation_key="reasoning_tokens",
    value_fn=lambda usage: usage.reasoning_tokens,
)

AGENT_SENSORS = (INPUT_TOKENS, CACHED_INPUT_TOKENS, OUTPUT_TOKENS, REASONING_TOKENS)
# The Decisions API reports only input and output tokens
EVALUATE_SENSORS = (INPUT_TOKENS, OUTPUT_TOKENS)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: PerplexityConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up token usage sensors for Perplexity subentries."""
    for subentry in config_entry.subentries.values():
        descriptions = (
            EVALUATE_SENSORS
            if subentry.subentry_type == SUBENTRY_TYPE_AI_TASK_EVALUATE
            else AGENT_SENSORS
        )
        async_add_entities(
            (
                PerplexityUsageSensor(subentry, description)
                for description in descriptions
            ),
            config_subentry_id=subentry.subentry_id,
        )


class PerplexityUsageSensor(RestoreSensor):
    """Cumulative token counter for a Perplexity subentry."""

    entity_description: PerplexityUsageSensorEntityDescription  # ty: ignore[incompatible-mutable-override]

    _attr_has_entity_name = True
    _attr_should_poll = False
    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_entity_registry_enabled_default = False
    _attr_state_class = SensorStateClass.TOTAL_INCREASING
    _attr_native_value: int = 0  # ty: ignore[incompatible-mutable-override]

    def __init__(
        self,
        subentry: ConfigSubentry,
        description: PerplexityUsageSensorEntityDescription,
    ) -> None:
        """Initialize the usage sensor."""
        self.entity_description = description
        self._subentry_id = subentry.subentry_id
        self._attr_unique_id = f"{subentry.subentry_id}_{description.key}"
        self._attr_device_info = get_device_info(subentry)

    @override
    async def async_added_to_hass(self) -> None:
        """Restore the previous token count and subscribe to usage updates."""
        await super().async_added_to_hass()
        if (
            last_data := await self.async_get_last_sensor_data()
        ) is not None and isinstance(last_data.native_value, int | float):
            self._attr_native_value = int(last_data.native_value)
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                SIGNAL_USAGE.format(self._subentry_id),
                self._async_handle_usage,
            )
        )

    @callback
    def _async_handle_usage(self, usage: TokenUsage) -> None:
        """Add the tokens from a response to the running total."""
        if (delta := self.entity_description.value_fn(usage)) > 0:
            self._attr_native_value += delta
            self.async_write_ha_state()
