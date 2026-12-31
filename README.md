[![CI](https://img.shields.io/github/actions/workflow/status/bieniu/ha-perplexity/ci.yml?branch=master&label=CI&logo=github&style=popout)](https://github.com/bieniu/ha-perplexity/actions/workflows/ci.yml?query=branch%3Amaster)
[![Validate with hassfest](https://github.com/bieniu/ha-perplexity/actions/workflows/hassfest.yml/badge.svg)](https://github.com/bieniu/ha-perplexity/actions/workflows/hassfest.yml)
[![codecov](https://codecov.io/gh/bieniu/ha-perplexity/graph/badge.svg?token=SJD4N4CKH6)](https://codecov.io/gh/bieniu/ha-perplexity)
[![GitHub Release][releases-shield]][releases]
[![GitHub All Releases][downloads-total-shield]][releases]
[![Buy me a coffee][buy-me-a-coffee-shield]][buy-me-a-coffee]
[![PayPal_Me][paypal-me-shield]][paypal-me]
[![Revolut.Me][revolut-me-shield]][revolut-me]

# Perplexity
Perplexity integration for Home Assistant.

<img width="1032" height="742" alt="obraz" src="https://github.com/user-attachments/assets/5b286300-ce24-46c6-86e2-e214cabc044d" />

## Installation

You can install this integration from the Home Assistant Marketplace (**Settings** >> **Marketplace**) or manually.

[![Open your Home Assistant instance and open a repository in the Marketplace.](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=bieniu&repository=ha-perplexity&category=integration)

## Configuration

To configure integration in Home Assistant, go to **Settings** >> **Devices & services** >> **Add integration** >> **Perplexity** or use My Home Assistant link.

[![Open your Home Assistant instance and start setting up a new integration.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=perplexity)

To generate API key go to [https://www.perplexity.ai/account/api/keys](https://www.perplexity.ai/account/api/keys)

Now you can add Perplexity conversation agent, AI task or AI task evaluation configuration.

<img width="1031" height="116" alt="obraz" src="https://github.com/user-attachments/assets/a8ef5247-93d8-4ff7-9186-0136bc1eeb8f" />

To configure Perplexity as a conversation agent for you Voice assistant:

- Go to **Settings** >> **Voice assistants** or use My Home Assistant link.

  [![Open your Home Assistant instance and show your voice assistants.](https://my.home-assistant.io/badges/voice_assistants.svg)](https://my.home-assistant.io/redirect/voice_assistants/)
- Select **Add assistant**.
- Enter the assistant's name and select one of the Perplexity presets as the **Conversation agent**.
- Now you can customize your conversation agent settings.

  <img width="606" height="554" alt="obraz" src="https://github.com/user-attachments/assets/94dc1193-9f60-49ed-b6a6-eb376405b3bf" />

- You can use the Perplexity AI task for AI suggestions in the Home Assistant interface. Go to **Settings** >> **General**.

  <img width="607" height="421" alt="obraz" src="https://github.com/user-attachments/assets/aae705c7-59cd-4709-9ba8-cf20061dcb97" />

- You can use the Perplexity AI task evaluation for decisions in Home Assistant. Go to **Settings** >> **Voice assistants** >> **AI** and select it under **Decisions**.

## Features

Perplexity integration supports:

- [Conversation](https://www.home-assistant.io/integrations/conversation/) platform (beta)
- [AI Task](https://www.home-assistant.io/integrations/ai_task/) platform
- AI task evaluation (`ai_task.evaluate`) backed by the Perplexity Decisions API, answering yes/no, choice and score questions with probabilities instead of text; image attachments (PNG, JPEG, WebP) are evaluated together with `state`
- **Fast**, **Low**, **Medium** and **High** Perplexity presets (Agent API); see [what each preset does](https://docs.perplexity.ai/docs/agent-api/presets)
- optional **reasoning effort** configuration (minimal, low, medium, high, extra high) for every preset; leave it empty to use the preset default
- control of entities exposed to Assist through Home Assistant's LLM tools (the **Assist** API), the same way the built-in AI integrations work
- live entity state through the `GetLiveContext` tool, so the assistant can answer questions about your home
- timers and delayed commands (for example, turn off the light in 10 minutes) on voice devices that support timers; Home Assistant's default agent runs the delayed command when the timer ends
- token usage diagnostic sensors for every conversation agent and AI task (disabled by default)

## Token usage sensors

Every conversation agent and AI task gets four diagnostic sensors on its device: **Input tokens**, **Cached input tokens**, **Output tokens** and **Reasoning tokens**. AI task evaluation devices get only **Input tokens** and **Output tokens**, because the Decisions API doesn't report the other two.

The sensors are disabled by default. To use them, open the device page, select the sensor and turn it on.

- Values are running totals. They only increase, survive restarts and count from the moment you enable each sensor, not from your whole Perplexity account history.
- Cached input tokens are a subset of input tokens, and reasoning tokens are a subset of output tokens, as the API reports them.
- Responses the API reports as truncated, for example when they hit the output token limit, are still counted. Requests that fail or lose the connection midway report no usage.
- The sensors use the `total_increasing` state class, so you can use them in long-term statistics and with the utility meter helper for daily or monthly usage.

## Migration from Sonar models

Perplexity retired the Sonar models, so the integration now uses the Perplexity Agent API and you choose a preset instead of a model. Existing entries are migrated automatically: `sonar` and `sonar-pro` become **Fast**, and `sonar-reasoning-pro` becomes **Low**. Presets always search the web, so the web search option is gone. If you see "Failed to connect" with a valid API key, upgrade the integration to the latest version.

## AI Task examples

### Generating a short description of weather conditions

```yaml
action: ai_task.generate_data
data:
  task_name: Weather Description
  entity_id: ai_task.fast
  instructions: >-
    Based on this {{ states.weather.home }} and an image create short weather
    description (ONLY ONE SENTENCE).
```

Response:

```
The sky is overcast with dark, ragged clouds on this chilly January morning, threatening rain and a brisk wind.
```

### Counting objects from a camera snapshot

```yaml
action: ai_task.generate_data
data:
  task_name: Number of cars
  entity_id: ai_task.fast
  instructions: In the attached photo, count the cars in the parking lot.
  attachments:
    media_content_id: media-source://camera/camera.parking
    media_content_type: application/vnd.apple.mpegurl
    metadata:
      title: parking
      thumbnail: /api/camera_proxy/camera.parking
      media_class: video
      navigateIds:
        - media_content_type: app
          media_content_id: media-source://camera
  structure:
    car_count:
      required: true
      selector:
        number:
```

Response:

```yaml
data:
  car_count: 42
```

### Deciding whether to send a notification

```yaml
action: ai_task.evaluate
data:
  task_name: Rain check
  entity_id: ai_task.decider
  state: >-
    Weather: {{ states('weather.home') }}, humidity
    {{ state_attr('weather.home', 'humidity') }}%, wind
    {{ state_attr('weather.home', 'wind_speed') }} km/h
  questions:
    rain:
      type: noul
      instructions: Will it rain within the next hour?
    severity:
      type: score
      instructions: How bad is the weather for a walk?
      criteria:
        - fine
        - unpleasant
        - dangerous
```

Response:

```yaml
answers:
  rain:
    type: noul
    noul: 0.82
  severity:
    type: score
    score: 1.3
    probabilities:
      - 0.1
      - 0.5
      - 0.4
```

### Checking a camera snapshot with questions

```yaml
action: ai_task.evaluate
data:
  task_name: Driveway check
  entity_id: ai_task.decider
  state: Front driveway, 14:05
  attachments:
    media_content_id: media-source://camera/camera.parking
    media_content_type: application/vnd.apple.mpegurl
    metadata:
      title: parking
      thumbnail: /api/camera_proxy/camera.parking
      media_class: video
      navigateIds:
        - media_content_type: app
          media_content_id: media-source://camera
  questions:
    van:
      type: noul
      instructions: Is a delivery van parked in the driveway?
    cars:
      type: choice
      instructions: How many cars are parked in the driveway?
      criteria:
        none: No cars parked
        one: Exactly one car
        two or more: Two or more cars
```

Response:

```yaml
answers:
  van:
    type: noul
    noul: 0.91
  cars:
    type: choice
    choice: two or more
    probabilities:
      none: 0.05
      one: 0.25
      two or more: 0.70
```

## How to debug

To debug the integration add this to your `logger` configuration:

```yaml
# configuration.yaml file
logger:
  default: warning
  logs:
    custom_components.perplexity: debug
    perplexity: debug
```

## How to create a dev environment

```bash
git clone https://github.com/bieniu/ha-perplexity.git
cd ha-perplexity
scripts/setup-local-env.sh
```

[releases]: https://github.com/bieniu/ha-perplexity/releases
[releases-shield]: https://img.shields.io/github/release/bieniu/ha-perplexity.svg?style=popout
[downloads-total-shield]: https://img.shields.io/github/downloads/bieniu/ha-perplexity/total
[buy-me-a-coffee-shield]: https://img.shields.io/static/v1.svg?label=%20&message=Buy%20me%20a%20coffee&color=6f4e37&logo=buy%20me%20a%20coffee&logoColor=white
[buy-me-a-coffee]: https://www.buymeacoffee.com/QnLdxeaqO
[paypal-me-shield]: https://img.shields.io/static/v1.svg?label=%20&message=PayPal.Me&logo=paypal
[paypal-me]: https://www.paypal.me/bieniu79
[revolut-me]: https://revolut.me/maciejbieniek
[revolut-me-shield]: https://img.shields.io/static/v1.svg?label=%20&message=Revolut&logo=revolut
