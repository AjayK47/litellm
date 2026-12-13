import json
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

_DEFAULT_API_BASE: Final = "https://api.concentrate.ai/v1"
_CHAT_MODEL: Final = "concentrate/glm-5.3-flash"
_CLAUDE_MODEL: Final = "concentrate/claude-sonnet-5-5"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_concentrate",
    "object": "chat.completion",
    "created": 1_797_000_000,
    "model": "glm-5.3-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Concentrate", "reasoning": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}
_RESPONSE: Final = {
    "id": "resp_concentrate",
    "object": "response",
    "created_at": 1_797_000_000,
    "model": "glm-5.3-flash",
    "status": "completed",
    "output": [
        {
            "id": "msg_concentrate",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Hello from Concentrate", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
}
_MESSAGE: Final = {
    "id": "msg_concentrate",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5-5",
    "content": [{"type": "text", "text": "Hello from Concentrate"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 4, "output_tokens": 3},
}
_EXPECTED_ENDPOINTS: Final = {
    "chat_completions": True,
    "messages": True,
    "responses": True,
    "embeddings": False,
    "image_generations": False,
    "audio_transcriptions": False,
    "audio_speech": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}
_PACKAGE_ROOT: Final = Path(litellm.__file__).parent
_COST_MAP_ROWS: Final = json.loads((_PACKAGE_ROOT.parent / "model_prices_and_context_window.json").read_text())
CONCENTRATE_MODELS: Final = tuple(sorted(name for name in _COST_MAP_ROWS if name.startswith("concentrate/")))


def test_concentrate_is_a_registered_provider():
    assert litellm.LlmProviders.CONCENTRATE.value == "concentrate"
    assert "concentrate" in litellm.provider_list
    assert "concentrate" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints


def test_concentrate_model_uses_the_default_api_base_and_env_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CONCENTRATE_API_KEY", "concentrate-env-key")
    monkeypatch.delenv("CONCENTRATE_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_CHAT_MODEL)

    assert (model, provider, api_key, api_base) == (
        "glm-5.3-flash",
        "concentrate",
        "concentrate-env-key",
        _DEFAULT_API_BASE,
    )


@pytest.mark.parametrize(
    ("explicit_api_base", "explicit_api_key", "expected_api_base", "expected_api_key"),
    (
        (None, None, "https://concentrate.env.example/v1", "concentrate-env-key"),
        (
            "https://concentrate.internal.example/v1",
            "concentrate-explicit-key",
            "https://concentrate.internal.example/v1",
            "concentrate-explicit-key",
        ),
    ),
)
def test_concentrate_credentials_prefer_explicit_values_then_env(
    monkeypatch: pytest.MonkeyPatch,
    explicit_api_base: str | None,
    explicit_api_key: str | None,
    expected_api_base: str,
    expected_api_key: str,
):
    monkeypatch.setenv("CONCENTRATE_API_KEY", "concentrate-env-key")
    monkeypatch.setenv("CONCENTRATE_API_BASE", "https://concentrate.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_CHAT_MODEL, api_base=explicit_api_base, api_key=explicit_api_key
    )

    assert (provider, api_key, api_base) == ("concentrate", expected_api_key, expected_api_base)


def test_concentrate_api_base_routes_an_unprefixed_model_to_concentrate(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CONCENTRATE_API_KEY", "concentrate-env-key")

    model, provider, api_key, _ = get_llm_provider(model="glm-5.3-flash", api_base=_DEFAULT_API_BASE)

    assert (model, provider, api_key) == ("glm-5.3-flash", "concentrate", "concentrate-env-key")


def test_concentrate_chat_completion_request():
    tools: Final = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            tools=tools,
            api_key="concentrate-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer concentrate-test-key"
    assert body["model"] == "glm-5.3-flash"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert body["tools"] == tools
    assert response.choices[0].message.content == "Hello from Concentrate"
    assert response.choices[0].message.reasoning_content == "Say hi"


@pytest.mark.usefixtures("local_model_cost_map")
def test_concentrate_chat_cost_bills_cached_prompt_tokens_at_the_cached_rate():
    row: Final = _COST_MAP_ROWS[_CHAT_MODEL]
    with respx.mock() as upstream:
        upstream.post(f"{_DEFAULT_API_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="concentrate-test-key"
        )

    expected: Final = (
        6 * row["input_cost_per_token"] + 4 * row["cache_read_input_token_cost"] + 3 * row["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_concentrate_responses_request_goes_to_the_native_responses_endpoint():
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post(f"{_DEFAULT_API_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/responses").respond(200, json=_RESPONSE)
        response: Final = litellm.responses(
            model=_CHAT_MODEL, input="Say hello", reasoning={"effort": "low"}, api_key="concentrate-test-key"
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert (route.call_count, chat.call_count) == (1, 0)
    assert request.headers["authorization"] == "Bearer concentrate-test-key"
    assert body["model"] == "glm-5.3-flash"
    assert body["input"] == "Say hello"
    assert body["reasoning"] == {"effort": "low"}
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from Concentrate"


@pytest.mark.asyncio
async def test_concentrate_messages_request_goes_to_the_native_messages_endpoint_with_cache_ttl():
    system: Final = [{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post(f"{_DEFAULT_API_BASE}/chat/completions").respond(200, json=_CHAT_COMPLETION)
        route: Final = upstream.post(f"{_DEFAULT_API_BASE}/messages").respond(200, json=_MESSAGE)
        response: Final = await litellm.anthropic.messages.acreate(
            model=_CLAUDE_MODEL,
            system=system,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="concentrate-test-key",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert (route.call_count, chat.call_count) == (1, 0)
    assert request.headers["authorization"] == "Bearer concentrate-test-key"
    assert body["model"] == "claude-sonnet-5-5"
    assert body["system"] == system
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from Concentrate" for block in response["content"])


def test_concentrate_rejected_key_raises_an_authentication_error():
    with respx.mock() as upstream:
        upstream.post(f"{_DEFAULT_API_BASE}/chat/completions").respond(
            401, json={"error": {"code": "invalid_api_key", "message": "Invalid API key"}}
        )
        with pytest.raises(litellm.AuthenticationError):
            litellm.completion(
                model=_CHAT_MODEL, messages=[{"role": "user", "content": "Say hello"}], api_key="not-a-key"
            )


@pytest.mark.parametrize("model", CONCENTRATE_MODELS)
def test_concentrate_model_cost_and_capabilities(model: str):
    from litellm.cost_calculator import cost_per_token
    from litellm.utils import supports_function_calling, supports_reasoning, supports_vision

    entry: Final = _COST_MAP_ROWS[model]
    prompt_cost, completion_cost = cost_per_token(
        model=model, prompt_tokens=1_000, completion_tokens=1_000, custom_llm_provider="concentrate"
    )
    model_info: Final = litellm.get_model_info(model)

    assert prompt_cost == pytest.approx(entry["input_cost_per_token"] * 1_000)
    assert completion_cost == pytest.approx(entry["output_cost_per_token"] * 1_000)
    assert model_info["litellm_provider"] == "concentrate"
    assert model_info["max_input_tokens"] == entry["max_input_tokens"]
    assert supports_function_calling(model) is entry["supports_function_calling"]
    assert supports_reasoning(model) is entry["supports_reasoning"]
    assert supports_vision(model) is entry["supports_vision"]


def test_concentrate_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("concentrate/a-model-not-in-the-cost-map") is True
    assert supports_reasoning("concentrate/a-model-not-in-the-cost-map") is True


@pytest.mark.usefixtures("local_model_cost_map")
def test_concentrate_wildcard_lists_every_concentrate_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert CONCENTRATE_MODELS
    assert set(get_known_models_from_wildcard("concentrate/*")) == set(CONCENTRATE_MODELS)


def test_concentrate_backup_cost_map_mirrors_the_cost_map():
    backup: Final = json.loads((_PACKAGE_ROOT / "model_prices_and_context_window_backup.json").read_text())

    assert {name: _COST_MAP_ROWS[name] for name in CONCENTRATE_MODELS} == {
        name: backup[name] for name in CONCENTRATE_MODELS
    }


def test_concentrate_is_available_in_add_model_form():
    fields_path: Final = _PACKAGE_ROOT / "proxy" / "public_endpoints" / "provider_create_fields.json"
    concentrate: Final = next(
        provider for provider in json.loads(fields_path.read_text()) if provider["litellm_provider"] == "concentrate"
    )

    assert concentrate["provider_display_name"] == "Concentrate"
    assert concentrate["default_model_placeholder"] in CONCENTRATE_MODELS
    assert {field["key"]: field["required"] for field in concentrate["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_concentrate_supported_endpoints():
    backup: Final = json.loads((_PACKAGE_ROOT / "provider_endpoints_support_backup.json").read_text())
    root: Final = json.loads((_PACKAGE_ROOT.parent / "provider_endpoints_support.json").read_text())
    endpoints: Final = root["providers"]["concentrate"]["endpoints"]

    assert backup["providers"]["concentrate"] == root["providers"]["concentrate"]
    assert {endpoint: endpoints[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS
