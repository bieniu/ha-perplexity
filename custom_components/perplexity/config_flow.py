"""Config flow for Perplexity integration."""

from collections.abc import Mapping
from typing import Any

import probatio
from homeassistant.config_entries import (
    SOURCE_USER,
    ConfigEntry,
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_PROMPT,
)
from homeassistant.core import callback
from homeassistant.helpers import llm
from homeassistant.helpers.httpx_client import get_async_client
from homeassistant.helpers.selector import (
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
    TextSelectorType,
)

from perplexity import AsyncPerplexity, AuthenticationError, PerplexityError

from .const import (
    CONF_INCLUDE_HOME_LOCATION,
    CONF_REASONING_EFFORT,
    DECISION_MODELS,
    DOMAIN,
    INTEGRATION_HEADERS,
    LOGGER,
    MIN_MAX_TOKENS,
    PERPLEXITY_MODELS,
    REASONING_EFFORT_OPTIONS,
    RECOMMENDED_CHAT_MODEL,
    RECOMMENDED_CONVERSATION_OPTIONS,
    RECOMMENDED_DECISION_MODEL,
    SUBENTRY_TYPE_AI_TASK,
    SUBENTRY_TYPE_AI_TASK_EVALUATE,
    SUBENTRY_TYPE_CONVERSATION,
)

DESCRIPTION_PLACEHOLDERS = {
    "api_key_url": "https://www.perplexity.ai/account/api/keys",
    "decisions_url": "https://docs.perplexity.ai/docs/decisions/quickstart",
    "presets_url": "https://docs.perplexity.ai/docs/agent-api/presets",
}

API_KEY_SCHEMA = probatio.Schema(
    {
        probatio.Required(CONF_API_KEY): TextSelector(
            TextSelectorConfig(type=TextSelectorType.PASSWORD)
        ),
    }
)


class PerplexityConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Perplexity."""

    VERSION = 2

    @classmethod
    @callback
    def async_get_supported_subentry_types(
        cls,
        config_entry: ConfigEntry,
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Return subentries supported by this handler."""
        return {
            SUBENTRY_TYPE_AI_TASK: PerplexityAITaskFlowHandler,
            SUBENTRY_TYPE_AI_TASK_EVALUATE: PerplexityEvaluateFlowHandler,
            SUBENTRY_TYPE_CONVERSATION: PerplexityConversationFlowHandler,
        }

    async def _validate_input(self, user_input: dict[str, Any]) -> dict[str, str]:
        """Validate the user input allows us to connect."""
        errors: dict[str, str] = {}
        try:
            client = AsyncPerplexity(
                api_key=user_input[CONF_API_KEY],
                # HA 2026.11 aliases `httpx` to `httpx2` at runtime, ty sees two classes
                http_client=get_async_client(self.hass),  # ty: ignore[invalid-argument-type]
                default_headers=INTEGRATION_HEADERS,
            )
            await client.responses.create(
                preset="fast",
                input="hi",
                max_output_tokens=MIN_MAX_TOKENS,
            )
        except AuthenticationError:
            errors["base"] = "invalid_auth"
        except PerplexityError as err:
            LOGGER.error("Unable to connect to Perplexity API: %s", err)
            errors["base"] = "cannot_connect"
        except Exception:  # noqa: BLE001
            LOGGER.exception("Unexpected exception")
            errors["base"] = "unknown"

        return errors

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}
        if user_input is not None:
            self._async_abort_entries_match(user_input)

            errors = await self._validate_input(user_input)
            if not errors:
                return self.async_create_entry(
                    title="Perplexity",
                    data=user_input,
                )
        return self.async_show_form(
            step_id="user",
            data_schema=API_KEY_SCHEMA,
            errors=errors,
            description_placeholders=DESCRIPTION_PLACEHOLDERS,
        )

    async def async_step_reauth(
        self,
        entry_data: Mapping[str, Any],
    ) -> ConfigFlowResult:
        """Handle a reauthorization flow request."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reauthorization flow."""
        return await self._async_update_api_key(
            "reauth_confirm", self._get_reauth_entry(), user_input
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reconfiguration flow."""
        return await self._async_update_api_key(
            "reconfigure", self._get_reconfigure_entry(), user_input
        )

    async def _async_update_api_key(
        self, step_id: str, entry: ConfigEntry, user_input: dict[str, Any] | None
    ) -> ConfigFlowResult:
        """Validate a new API key and update the entry with it."""
        errors: dict[str, str] = {}

        if user_input is not None:
            errors = await self._validate_input(user_input)
            if not errors:
                data_updates = {CONF_API_KEY: user_input[CONF_API_KEY]}
                # A failed setup never registered the update listener, so reload here
                if entry.update_listeners:
                    return self.async_update_and_abort(entry, data_updates=data_updates)
                return self.async_update_reload_and_abort(
                    entry, data_updates=data_updates
                )

        return self.async_show_form(
            step_id=step_id,
            data_schema=API_KEY_SCHEMA,
            errors=errors,
            description_placeholders=DESCRIPTION_PLACEHOLDERS,
        )


class PerplexityAITaskFlowHandler(ConfigSubentryFlow):
    """Handle subentry flow for Perplexity AI task."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """User flow to create an AI task subentry."""
        if user_input is not None:
            model_id = user_input[CONF_MODEL]
            return self.async_create_entry(
                title=PERPLEXITY_MODELS[model_id], data=user_input
            )

        return self.async_show_form(
            step_id="user",
            data_schema=probatio.Schema(
                {
                    probatio.Required(CONF_MODEL, default=RECOMMENDED_CHAT_MODEL): (
                        SelectSelector(
                            SelectSelectorConfig(
                                options=list(PERPLEXITY_MODELS),
                                translation_key=CONF_MODEL,
                                mode=SelectSelectorMode.DROPDOWN,
                            ),
                        )
                    ),
                }
            ),
            description_placeholders=DESCRIPTION_PLACEHOLDERS,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a subentry."""
        subentry = self._get_reconfigure_subentry()

        if user_input is not None:
            return self.async_update_and_abort(
                self._get_entry(),
                subentry,
                data={CONF_MODEL: subentry.data[CONF_MODEL], **user_input},
            )

        schema: dict[probatio.Marker, Any] = {
            probatio.Optional(
                CONF_REASONING_EFFORT,
                description={
                    "suggested_value": subentry.data.get(CONF_REASONING_EFFORT)
                },
            ): SelectSelector(
                SelectSelectorConfig(
                    options=REASONING_EFFORT_OPTIONS,
                    translation_key=CONF_REASONING_EFFORT,
                    mode=SelectSelectorMode.DROPDOWN,
                ),
            ),
        }

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=probatio.Schema(schema),
        )


class PerplexityEvaluateFlowHandler(ConfigSubentryFlow):
    """Handle subentry flow for Perplexity AI task evaluation."""

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """User flow to create an AI task evaluation subentry."""
        if user_input is not None:
            return self.async_create_entry(
                title=DECISION_MODELS[user_input[CONF_MODEL]], data=user_input
            )

        return self.async_show_form(
            step_id="user",
            data_schema=probatio.Schema(
                {
                    probatio.Required(
                        CONF_MODEL, default=RECOMMENDED_DECISION_MODEL
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=list(DECISION_MODELS),
                            translation_key="decision_model",
                            mode=SelectSelectorMode.DROPDOWN,
                        ),
                    ),
                }
            ),
            description_placeholders=DESCRIPTION_PLACEHOLDERS,
        )


class PerplexityConversationFlowHandler(ConfigSubentryFlow):
    """Handle subentry flow for Perplexity conversation agent."""

    def __init__(self) -> None:
        """Initialize the subentry flow."""
        super().__init__()
        self.options: dict[str, Any] = {}

    @property
    def _is_new(self) -> bool:
        """Return if this is a new subentry."""
        return self.source == SOURCE_USER

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """User flow to create a conversation agent subentry."""
        self.options = RECOMMENDED_CONVERSATION_OPTIONS.copy()
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle reconfiguration of a conversation agent subentry."""
        self.options = dict(self._get_reconfigure_subentry().data)
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Manage conversation agent configuration."""
        if self._get_entry().state != ConfigEntryState.LOADED:
            return self.async_abort(reason="entry_not_loaded")

        if user_input is not None:
            if self._is_new:
                return self.async_create_entry(
                    title=PERPLEXITY_MODELS[user_input[CONF_MODEL]], data=user_input
                )
            return self.async_update_and_abort(
                self._get_entry(),
                self._get_reconfigure_subentry(),
                data=user_input,
            )

        hass_apis: list[SelectOptionDict] = [
            SelectOptionDict(
                label=api.name,
                value=api.id,
            )
            for api in llm.async_get_apis(self.hass)
        ]

        if suggested_llm_apis := self.options.get(CONF_LLM_HASS_API):
            valid_api_ids = {api["value"] for api in hass_apis}
            self.options[CONF_LLM_HASS_API] = [
                api for api in suggested_llm_apis if api in valid_api_ids
            ]

        model = self.options.get(CONF_MODEL, RECOMMENDED_CHAT_MODEL)

        schema: dict[probatio.Marker, Any] = {
            probatio.Required(
                CONF_MODEL,
                default=model,
            ): SelectSelector(
                SelectSelectorConfig(
                    options=list(PERPLEXITY_MODELS),
                    translation_key=CONF_MODEL,
                    mode=SelectSelectorMode.DROPDOWN,
                ),
            ),
            probatio.Optional(
                CONF_PROMPT,
                description={
                    "suggested_value": self.options.get(
                        CONF_PROMPT,
                        RECOMMENDED_CONVERSATION_OPTIONS[CONF_PROMPT],
                    )
                },
            ): TemplateSelector(),
            probatio.Optional(
                CONF_LLM_HASS_API,
                default=self.options.get(CONF_LLM_HASS_API, []),
            ): SelectSelector(SelectSelectorConfig(options=hass_apis, multiple=True)),
            probatio.Required(
                CONF_INCLUDE_HOME_LOCATION,
                default=self.options.get(
                    CONF_INCLUDE_HOME_LOCATION,
                    RECOMMENDED_CONVERSATION_OPTIONS[CONF_INCLUDE_HOME_LOCATION],
                ),
            ): bool,
            probatio.Optional(
                CONF_REASONING_EFFORT,
                description={
                    "suggested_value": self.options.get(CONF_REASONING_EFFORT)
                },
            ): SelectSelector(
                SelectSelectorConfig(
                    options=REASONING_EFFORT_OPTIONS,
                    translation_key=CONF_REASONING_EFFORT,
                    mode=SelectSelectorMode.DROPDOWN,
                ),
            ),
        }

        return self.async_show_form(
            step_id="init",
            data_schema=probatio.Schema(schema),
            description_placeholders=DESCRIPTION_PLACEHOLDERS,
        )
