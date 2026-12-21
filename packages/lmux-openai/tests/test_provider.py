"""Tests for the OpenAI provider (SDK-lite, respx)."""

import asyncio
import json
from datetime import date
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from pytest_mock import MockerFixture

from lmux.cost import ModelPricing, PricingSchedule, PricingTier
from lmux.exceptions import AuthenticationError, InvalidRequestError, NotFoundError, ProviderError
from lmux.types import (
    CachePointContent,
    Cost,
    FunctionDefinition,
    JsonObjectResponseFormat,
    JsonSchemaResponseFormat,
    ResponseInputMessage,
    TextContent,
    Tool,
    UserMessage,
)
from lmux_openai import preload
from lmux_openai.params import OpenAIParams
from lmux_openai.provider import OpenAIProvider

_CHAT_URL = "https://api.openai.com/v1/chat/completions"
_EMBED_URL = "https://api.openai.com/v1/embeddings"
_RESPONSES_URL = "https://api.openai.com/v1/responses"
MODEL = "gpt-4o"


# MARK: Shared Fixtures


class FakeAuth:
    def get_credentials(self) -> str:
        return "sk-fake-key"

    async def aget_credentials(self) -> str:
        return "sk-fake-key"


@pytest.fixture
def fake_auth() -> FakeAuth:
    return FakeAuth()


@pytest.fixture
def sync_provider(fake_auth: FakeAuth) -> OpenAIProvider:
    return OpenAIProvider(auth=fake_auth)


@pytest.fixture
def async_provider(fake_auth: FakeAuth) -> OpenAIProvider:
    return OpenAIProvider(auth=fake_auth)


@pytest.fixture
def sync_create_raises(mocker: MockerFixture) -> MagicMock:
    return mocker.patch("lmux_openai.provider.create_sync_client", side_effect=RuntimeError("client init failed"))


@pytest.fixture
def async_create_raises(mocker: MockerFixture) -> MagicMock:
    return mocker.patch("lmux_openai.provider.create_async_client", side_effect=RuntimeError("client init failed"))


@pytest.fixture
def async_create_two_clients(mocker: MockerFixture) -> tuple[MagicMock, MagicMock, MagicMock]:
    c1, c2 = MagicMock(), MagicMock()
    create = mocker.patch("lmux_openai.provider.create_async_client", side_effect=[c1, c2])
    return create, c1, c2


@pytest.fixture
def mock_get_running_loop(mocker: MockerFixture) -> MagicMock:
    return mocker.patch("lmux_openai.provider.asyncio.get_running_loop")


def _completion(model: str = MODEL) -> dict[str, Any]:
    return {
        "id": "chatcmpl-123",
        "model": model,
        "object": "chat.completion",
        "created": 1,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello!"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


@pytest.fixture
def completion() -> dict[str, Any]:
    return _completion()


@pytest.fixture
def embedding() -> dict[str, Any]:
    return {
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }


@pytest.fixture
def responses_body() -> dict[str, Any]:
    return {
        "id": "resp_123",
        "model": MODEL,
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hello!"}]}],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def _sse_stream(model: str = MODEL) -> bytes:
    chunks = [
        {"model": model, "choices": [{"index": 0, "finish_reason": None, "delta": {"content": "Hel"}}]},
        {"model": model, "choices": [{"index": 0, "finish_reason": None, "delta": {"content": "lo!"}}]},
        {
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "delta": {}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    ]
    lines = [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]
    return ("\n\n".join(lines) + "\n\n").encode()


def _ok(body: dict[str, Any], url: str, respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(url).mock(return_value=httpx.Response(200, json=body))


# MARK: Chat


class TestChat:
    def test_basic(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        result = sync_provider.chat(MODEL, [UserMessage(content="Hi")])
        assert result.content == "Hello!"
        assert result.model == MODEL
        assert result.provider == "openai"
        assert result.usage is not None
        assert result.usage.input_tokens == 10
        assert route.called

    def test_request_body(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(MODEL, [UserMessage(content="Hi")], temperature=0.5, max_tokens=100, top_p=0.9, stop=["END"])
        body = json.loads(route.calls.last.request.content)
        assert body == {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
            "temperature": 0.5,
            "max_tokens": 100,
            "top_p": 0.9,
            "stop": ["END"],
        }

    @pytest.mark.parametrize("model", ["gpt-5", "gpt-6-luna"])
    def test_max_completion_tokens_for_reasoning_models(
        self, model: str, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(_completion(model), _CHAT_URL, respx_mock)
        sync_provider.chat(model, [UserMessage(content="Hi")], max_tokens=50)
        body = json.loads(route.calls.last.request.content)
        assert body["max_completion_tokens"] == 50
        assert "max_tokens" not in body

    def test_tools_and_choice(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(
            MODEL,
            [UserMessage(content="Hi")],
            tools=[Tool(function=FunctionDefinition(name="get_weather"))],
            tool_choice="required",
            response_format=JsonObjectResponseFormat(),
        )
        body = json.loads(route.calls.last.request.content)
        assert body["tools"] == [{"type": "function", "function": {"name": "get_weather"}}]
        assert body["tool_choice"] == "required"
        assert body["response_format"] == {"type": "json_object"}

    def test_json_schema_response_format(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(
            MODEL,
            [UserMessage(content="Hi")],
            response_format=JsonSchemaResponseFormat(name="ans", json_schema=schema, strict=True),
        )
        body = json.loads(route.calls.last.request.content)
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "ans", "schema": schema, "strict": True},
        }

    def test_tools_full_function_definition(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        params = {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(
            MODEL,
            [UserMessage(content="Hi")],
            tools=[
                Tool(
                    function=FunctionDefinition(
                        name="get_weather", description="Get the weather.", parameters=params, strict=True
                    )
                )
            ],
        )
        body = json.loads(route.calls.last.request.content)
        assert body["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather.",
                    "parameters": params,
                    "strict": True,
                },
            }
        ]

    def test_reasoning_effort(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(MODEL, [UserMessage(content="Hi")], reasoning_effort="medium")
        body = json.loads(route.calls.last.request.content)
        assert body["reasoning_effort"] == "medium"

    def test_explicit_cache_gpt56_emits_breakpoint_and_option(
        self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(_completion("gpt-5.6-sol"), _CHAT_URL, respx_mock)
        sync_provider.chat("gpt-5.6-sol", [UserMessage(content=[TextContent(text="ctx"), CachePointContent()])])
        body = json.loads(route.calls.last.request.content)
        assert body["messages"] == [
            {
                "role": "user",
                "content": [{"type": "text", "text": "ctx", "prompt_cache_breakpoint": {"mode": "explicit"}}],
            }
        ]
        assert body["prompt_cache_options"] == {"mode": "explicit"}

    def test_cache_point_dropped_for_older_model(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat("gpt-5.5", [UserMessage(content=[TextContent(text="ctx"), CachePointContent()])])
        body = json.loads(route.calls.last.request.content)
        assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "ctx"}]}]
        assert "prompt_cache_options" not in body

    def test_no_cache_option_without_cache_points(
        self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(_completion("gpt-5.6-sol"), _CHAT_URL, respx_mock)
        sync_provider.chat("gpt-5.6-sol", [UserMessage(content=[TextContent(text="hi")])])
        body = json.loads(route.calls.last.request.content)
        assert "prompt_cache_options" not in body

    def test_status_error_mapped(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(400, json={"error": {"message": "bad"}}))
        with pytest.raises(InvalidRequestError):
            sync_provider.chat(MODEL, [UserMessage(content="Hi")])

    def test_transport_error_mapped(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(ProviderError, match="refused"):
            sync_provider.chat(MODEL, [UserMessage(content="Hi")])

    def test_non_json_body_mapped(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=b"not json"))
        with pytest.raises(ProviderError):
            sync_provider.chat(MODEL, [UserMessage(content="Hi")])

    def test_cost_calculated(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        _ok(completion, _CHAT_URL, respx_mock)
        result = sync_provider.chat(MODEL, [UserMessage(content="Hi")])
        assert result.cost is not None
        assert result.cost.total_cost > 0


# MARK: Achat


class TestAchat:
    async def test_basic(
        self, async_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        _ok(completion, _CHAT_URL, respx_mock)
        result = await async_provider.achat(MODEL, [UserMessage(content="Hi")])
        assert result.content == "Hello!"
        assert result.provider == "openai"

    async def test_status_error_mapped(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(401, json={"error": {"message": "no"}}))
        with pytest.raises(AuthenticationError):
            await async_provider.achat(MODEL, [UserMessage(content="Hi")])

    async def test_transport_error_mapped(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(ProviderError, match="refused"):
            await async_provider.achat(MODEL, [UserMessage(content="Hi")])

    async def test_non_json_body_mapped(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=b"not json"))
        with pytest.raises(ProviderError):
            await async_provider.achat(MODEL, [UserMessage(content="Hi")])


# MARK: Data Residency


class TestDataResidency:
    def test_uplift_applied(self, fake_auth: FakeAuth, respx_mock: respx.MockRouter) -> None:
        _ok(_completion("gpt-5.4"), _CHAT_URL, respx_mock)
        base = OpenAIProvider(auth=fake_auth).chat("gpt-5.4", [UserMessage(content="Hi")])
        _ok(_completion("gpt-5.4"), _CHAT_URL, respx_mock)
        residency = OpenAIProvider(auth=fake_auth, data_residency=True).chat("gpt-5.4", [UserMessage(content="Hi")])
        assert base.cost is not None
        assert residency.cost is not None
        assert residency.cost.total_cost == pytest.approx(base.cost.total_cost * 1.1)

    def test_uplift_not_applied_for_non_regional_model(
        self, fake_auth: FakeAuth, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        _ok(completion, _CHAT_URL, respx_mock)
        provider = OpenAIProvider(auth=fake_auth, data_residency=True)
        result = provider.chat(MODEL, [UserMessage(content="Hi")])
        _ok(completion, _CHAT_URL, respx_mock)
        base_result = OpenAIProvider(auth=fake_auth).chat(MODEL, [UserMessage(content="Hi")])
        assert result.cost is not None
        assert base_result.cost is not None
        assert result.cost.total_cost == base_result.cost.total_cost


# MARK: ChatStream


class TestChatStream:
    def test_yields_and_costs(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        route = respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=_sse_stream()))
        chunks = list(sync_provider.chat_stream(MODEL, [UserMessage(content="Hi")]))
        assert [c.delta for c in chunks[:2]] == ["Hel", "lo!"]
        assert chunks[2].finish_reason == "stop"
        assert chunks[2].usage is not None
        assert chunks[0].cost is None
        assert chunks[2].cost is not None
        assert chunks[2].cost.total_cost > 0
        body = json.loads(route.calls.last.request.content)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}

    def test_residency_uplift_in_stream(self, fake_auth: FakeAuth, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=_sse_stream("gpt-5.4")))
        provider = OpenAIProvider(auth=fake_auth, data_residency=True)
        chunks = list(provider.chat_stream("gpt-5.4", [UserMessage(content="Hi")]))
        assert chunks[2].cost is not None
        assert chunks[2].cost.total_cost > 0

    def test_status_error_on_open(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(500, json={"error": {"message": "boom"}}))
        with pytest.raises(ProviderError):
            list(sync_provider.chat_stream(MODEL, [UserMessage(content="Hi")]))

    def test_malformed_chunk_mapped(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=b"data: {not json}\n\n"))
        with pytest.raises(ProviderError):
            list(sync_provider.chat_stream(MODEL, [UserMessage(content="Hi")]))

    def test_mid_stream_error_raises_after_partial(
        self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter
    ) -> None:
        first = {"model": MODEL, "choices": [{"index": 0, "finish_reason": None, "delta": {"content": "Hel"}}]}
        error = {"error": {"message": "mid-stream boom"}}
        sse = (f"data: {json.dumps(first)}\n\ndata: {json.dumps(error)}\n\n").encode()
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=sse))
        stream = sync_provider.chat_stream(MODEL, [UserMessage(content="Hi")])
        assert next(stream).delta == "Hel"  # partial output arrives first
        with pytest.raises(ProviderError, match="mid-stream boom"):
            next(stream)

    def test_client_init_failure(self, fake_auth: FakeAuth, sync_create_raises: MagicMock) -> None:
        provider = OpenAIProvider(auth=fake_auth)
        with pytest.raises(ProviderError, match="client init failed"):
            list(provider.chat_stream(MODEL, [UserMessage(content="Hi")]))
        sync_create_raises.assert_called_once()

    def test_stream_without_done(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        chunk = {"model": MODEL, "choices": [{"index": 0, "finish_reason": "stop", "delta": {"content": "x"}}]}
        respx_mock.post(_CHAT_URL).mock(
            return_value=httpx.Response(200, content=(f"data: {json.dumps(chunk)}\n\n").encode())
        )
        chunks = list(sync_provider.chat_stream(MODEL, [UserMessage(content="Hi")]))
        assert [c.delta for c in chunks] == ["x"]


# MARK: AchatStream


class TestAchatStream:
    async def test_yields_and_costs(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=_sse_stream()))
        chunks = [c async for c in async_provider.achat_stream(MODEL, [UserMessage(content="Hi")])]
        assert [c.delta for c in chunks[:2]] == ["Hel", "lo!"]
        assert chunks[2].cost is not None

    async def test_status_error_on_open(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(500, json={"error": {"message": "boom"}}))
        with pytest.raises(ProviderError):
            async for _ in async_provider.achat_stream(MODEL, [UserMessage(content="Hi")]):
                pass  # pragma: no cover

    async def test_malformed_chunk_mapped(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=b"data: {nope}\n\n"))
        with pytest.raises(ProviderError):
            async for _ in async_provider.achat_stream(MODEL, [UserMessage(content="Hi")]):
                pass  # pragma: no cover

    async def test_mid_stream_error_raises_after_partial(
        self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter
    ) -> None:
        first = {"model": MODEL, "choices": [{"index": 0, "finish_reason": None, "delta": {"content": "Hel"}}]}
        error = {"error": {"message": "mid-stream boom"}}
        sse = (f"data: {json.dumps(first)}\n\ndata: {json.dumps(error)}\n\n").encode()
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, content=sse))
        stream = async_provider.achat_stream(MODEL, [UserMessage(content="Hi")])
        assert (await anext(stream)).delta == "Hel"  # partial output arrives first
        with pytest.raises(ProviderError, match="mid-stream boom"):
            await anext(stream)

    async def test_client_init_failure(self, fake_auth: FakeAuth, async_create_raises: MagicMock) -> None:
        provider = OpenAIProvider(auth=fake_auth)
        with pytest.raises(ProviderError, match="client init failed"):
            async for _ in provider.achat_stream(MODEL, [UserMessage(content="Hi")]):
                pass  # pragma: no cover
        async_create_raises.assert_called_once()

    async def test_stream_without_done(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        chunk = {"model": MODEL, "choices": [{"index": 0, "finish_reason": "stop", "delta": {"content": "x"}}]}
        respx_mock.post(_CHAT_URL).mock(
            return_value=httpx.Response(200, content=(f"data: {json.dumps(chunk)}\n\n").encode())
        )
        chunks = [c async for c in async_provider.achat_stream(MODEL, [UserMessage(content="Hi")])]
        assert [c.delta for c in chunks] == ["x"]


# MARK: Embeddings


class TestEmbed:
    def test_basic(
        self, sync_provider: OpenAIProvider, embedding: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(embedding, _EMBED_URL, respx_mock)
        result = sync_provider.embed("text-embedding-3-small", "hello")
        assert result.embeddings == [[0.1, 0.2, 0.3]]
        assert result.cost is not None
        body = json.loads(route.calls.last.request.content)
        assert body == {"model": "text-embedding-3-small", "input": "hello"}

    def test_dimensions_and_params(
        self, sync_provider: OpenAIProvider, embedding: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(embedding, _EMBED_URL, respx_mock)
        sync_provider.embed(
            "text-embedding-3-small",
            ["a", "b"],
            dimensions=256,
            provider_params=OpenAIParams(user="u1", prompt_cache_key="k", prompt_cache_retention="24h"),
        )
        body = json.loads(route.calls.last.request.content)
        # prompt-cache controls are chat/responses-only and must not ride along on embeddings.
        assert body == {"model": "text-embedding-3-small", "input": ["a", "b"], "dimensions": 256, "user": "u1"}

    def test_status_error_mapped(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_EMBED_URL).mock(return_value=httpx.Response(404, json={"error": {"message": "no"}}))
        with pytest.raises(NotFoundError):
            sync_provider.embed("text-embedding-3-small", "hello")

    def test_transport_error_mapped(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_EMBED_URL).mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(ProviderError, match="refused"):
            sync_provider.embed("text-embedding-3-small", "hello")

    async def test_aembed_basic(
        self, async_provider: OpenAIProvider, embedding: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(embedding, _EMBED_URL, respx_mock)
        result = await async_provider.aembed("text-embedding-3-small", "hello", dimensions=128)
        assert result.embeddings == [[0.1, 0.2, 0.3]]
        body = json.loads(route.calls.last.request.content)
        assert body["dimensions"] == 128

    async def test_aembed_transport_error(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_EMBED_URL).mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(ProviderError, match="refused"):
            await async_provider.aembed("text-embedding-3-small", "hello")


# MARK: Responses API


class TestCreateResponse:
    def test_basic(
        self, sync_provider: OpenAIProvider, responses_body: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(responses_body, _RESPONSES_URL, respx_mock)
        result = sync_provider.create_response(MODEL, "Say hi")
        assert result.output_text == "Hello!"
        assert result.id == "resp_123"
        assert result.cost is not None
        body = json.loads(route.calls.last.request.content)
        assert body == {"model": MODEL, "input": "Say hi", "stream": False}

    def test_input_list_and_params(
        self, sync_provider: OpenAIProvider, responses_body: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(responses_body, _RESPONSES_URL, respx_mock)
        sync_provider.create_response(
            MODEL,
            [ResponseInputMessage(role="user", content="Hi")],
            provider_params=OpenAIParams(reasoning_effort="high", seed=1),
        )
        body = json.loads(route.calls.last.request.content)
        assert body["input"] == [{"role": "user", "content": "Hi"}]
        assert body["reasoning"] == {"effort": "high"}
        assert body["seed"] == 1
        assert "reasoning_effort" not in body

    def test_params_without_reasoning_effort(
        self, sync_provider: OpenAIProvider, responses_body: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(responses_body, _RESPONSES_URL, respx_mock)
        sync_provider.create_response(MODEL, "Hi", provider_params=OpenAIParams(seed=1))
        body = json.loads(route.calls.last.request.content)
        assert body["seed"] == 1
        assert "reasoning" not in body

    def test_prompt_cache_params(
        self, sync_provider: OpenAIProvider, responses_body: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(responses_body, _RESPONSES_URL, respx_mock)
        sync_provider.create_response(
            MODEL, "Hi", provider_params=OpenAIParams(prompt_cache_key="tenant-42", prompt_cache_retention="24h")
        )
        body = json.loads(route.calls.last.request.content)
        assert body["prompt_cache_key"] == "tenant-42"
        assert body["prompt_cache_retention"] == "24h"

    def test_explicit_cache_gpt56_emits_breakpoint_and_option(
        self, sync_provider: OpenAIProvider, responses_body: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(responses_body, _RESPONSES_URL, respx_mock)
        sync_provider.create_response(
            "gpt-5.6-luna",
            [
                ResponseInputMessage(
                    role="developer",
                    content=[TextContent(text="Stable instructions"), CachePointContent()],
                )
            ],
        )
        body = json.loads(route.calls.last.request.content)
        assert body["input"] == [
            {
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Stable instructions",
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    }
                ],
            }
        ]
        assert body["prompt_cache_options"] == {"mode": "explicit"}

    def test_cache_point_dropped_for_older_responses_model(
        self, sync_provider: OpenAIProvider, responses_body: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(responses_body, _RESPONSES_URL, respx_mock)
        sync_provider.create_response(
            "gpt-5.5",
            [ResponseInputMessage(role="user", content=[TextContent(text="Stable"), CachePointContent()])],
        )
        body = json.loads(route.calls.last.request.content)
        assert body["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "Stable"}]}]
        assert "prompt_cache_options" not in body

    def test_gpt56_responses_without_cache_point_keeps_implicit_mode(
        self, sync_provider: OpenAIProvider, responses_body: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(responses_body, _RESPONSES_URL, respx_mock)
        sync_provider.create_response("gpt-5.6-luna", [ResponseInputMessage(role="user", content="Hi")])
        body = json.loads(route.calls.last.request.content)
        assert "prompt_cache_options" not in body

    def test_status_error_mapped(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_RESPONSES_URL).mock(return_value=httpx.Response(400, json={"error": {"message": "bad"}}))
        with pytest.raises(InvalidRequestError):
            sync_provider.create_response(MODEL, "Hi")

    def test_transport_error_mapped(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_RESPONSES_URL).mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(ProviderError, match="refused"):
            sync_provider.create_response(MODEL, "Hi")

    async def test_acreate_basic(
        self, async_provider: OpenAIProvider, responses_body: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        _ok(responses_body, _RESPONSES_URL, respx_mock)
        result = await async_provider.acreate_response(MODEL, "Say hi")
        assert result.output_text == "Hello!"

    async def test_acreate_transport_error(self, async_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        respx_mock.post(_RESPONSES_URL).mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(ProviderError, match="refused"):
            await async_provider.acreate_response(MODEL, "Hi")


# MARK: Client Management


class TestClientManagement:
    def test_sync_client_reused(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(MODEL, [UserMessage(content="a")])
        client = sync_provider._sync_client
        sync_provider.chat(MODEL, [UserMessage(content="b")])
        assert sync_provider._sync_client is client

    async def test_async_client_reused(
        self, async_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        _ok(completion, _CHAT_URL, respx_mock)
        await async_provider.achat(MODEL, [UserMessage(content="a")])
        client = async_provider._async_client
        await async_provider.achat(MODEL, [UserMessage(content="b")])
        assert async_provider._async_client is client

    def test_custom_base_url(
        self, fake_auth: FakeAuth, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = respx_mock.post("https://custom.api/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=completion)
        )
        provider = OpenAIProvider(auth=fake_auth, base_url="https://custom.api/v1")
        provider.chat(MODEL, [UserMessage(content="Hi")])
        assert route.called

    def test_custom_transport_used(self, fake_auth: FakeAuth, completion: dict[str, Any]) -> None:
        # No respx here: the injected transport must be the one that serves the request.
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=completion)

        provider = OpenAIProvider(auth=fake_auth, transport=httpx.MockTransport(handler))
        resp = provider.chat(MODEL, [UserMessage(content="Hi")])
        assert len(requests) == 1  # the request was served by the injected transport
        assert resp.provider == "openai"

    async def test_custom_async_transport_used(self, fake_auth: FakeAuth, completion: dict[str, Any]) -> None:
        # The injected async transport must be the one that serves the request.
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=completion)

        provider = OpenAIProvider(auth=fake_auth, async_transport=httpx.MockTransport(handler))
        resp = await provider.achat(MODEL, [UserMessage(content="Hi")])
        assert len(requests) == 1
        assert resp.provider == "openai"

    def test_timeout_and_retries(
        self, fake_auth: FakeAuth, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        _ok(completion, _CHAT_URL, respx_mock)
        provider = OpenAIProvider(auth=fake_auth, timeout=30.0, max_retries=5)
        provider.chat(MODEL, [UserMessage(content="Hi")])
        assert provider._sync_client is not None
        assert provider._sync_client.timeout.read == 30.0

    def test_sync_init_failure_mapped(self, fake_auth: FakeAuth, sync_create_raises: MagicMock) -> None:
        provider = OpenAIProvider(auth=fake_auth)
        with pytest.raises(ProviderError, match="client init failed"):
            provider.chat(MODEL, [UserMessage(content="Hi")])
        sync_create_raises.assert_called_once()

    async def test_async_init_failure_mapped(self, fake_auth: FakeAuth, async_create_raises: MagicMock) -> None:
        provider = OpenAIProvider(auth=fake_auth)
        with pytest.raises(ProviderError, match="client init failed"):
            await provider.achat(MODEL, [UserMessage(content="Hi")])
        async_create_raises.assert_called_once()

    async def test_async_client_recreated_on_new_loop(
        self,
        fake_auth: FakeAuth,
        async_create_two_clients: tuple[MagicMock, MagicMock, MagicMock],
        mock_get_running_loop: MagicMock,
    ) -> None:
        create, c1, c2 = async_create_two_clients
        loop1, loop2 = asyncio.new_event_loop(), asyncio.new_event_loop()
        mock_get_running_loop.side_effect = [loop1, loop2]
        provider = OpenAIProvider(auth=fake_auth)
        r1 = await provider._get_async_client()
        r2 = await provider._get_async_client()
        assert (r1, r2) == (c1, c2)
        assert create.call_count == 2
        loop1.close()
        loop2.close()


# MARK: Headers


class TestHeaders:
    def test_no_org_or_project_headers_by_default(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(MODEL, [UserMessage(content="Hi")])
        headers = route.calls.last.request.headers
        assert "OpenAI-Organization" not in headers
        assert "OpenAI-Project" not in headers

    def test_organization_and_project_headers(
        self, fake_auth: FakeAuth, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        provider = OpenAIProvider(auth=fake_auth, organization="org-123", project="proj-abc")
        provider.chat(MODEL, [UserMessage(content="Hi")])
        headers = route.calls.last.request.headers
        assert headers["OpenAI-Organization"] == "org-123"
        assert headers["OpenAI-Project"] == "proj-abc"

    def test_default_headers_added(
        self, fake_auth: FakeAuth, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        provider = OpenAIProvider(auth=fake_auth, default_headers={"X-Gateway-Token": "gw-1"})
        provider.chat(MODEL, [UserMessage(content="Hi")])
        headers = route.calls.last.request.headers
        assert headers["X-Gateway-Token"] == "gw-1"
        assert headers["Authorization"] == "Bearer sk-fake-key"

    def test_default_headers_cannot_override_managed(
        self, fake_auth: FakeAuth, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        provider = OpenAIProvider(
            auth=fake_auth,
            organization="real-org",
            default_headers={"Authorization": "Bearer evil", "OpenAI-Organization": "evil-org"},
        )
        provider.chat(MODEL, [UserMessage(content="Hi")])
        headers = route.calls.last.request.headers
        assert headers["Authorization"] == "Bearer sk-fake-key"
        assert headers["OpenAI-Organization"] == "real-org"

    def test_managed_override_is_case_insensitive(
        self, fake_auth: FakeAuth, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        provider = OpenAIProvider(
            auth=fake_auth,
            organization="real-org",
            default_headers={"authorization": "Bearer evil", "openai-organization": "evil-org"},
        )
        provider.chat(MODEL, [UserMessage(content="Hi")])
        headers = route.calls.last.request.headers
        # Differently-cased duplicates are replaced, not appended — no combined "Bearer evil, Bearer ..." value.
        assert headers.get_list("Authorization") == ["Bearer sk-fake-key"]
        assert headers.get_list("OpenAI-Organization") == ["real-org"]

    async def test_headers_applied_on_async_client(
        self, fake_auth: FakeAuth, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        provider = OpenAIProvider(auth=fake_auth, organization="org-123", default_headers={"X-Gateway-Token": "gw-1"})
        await provider.achat(MODEL, [UserMessage(content="Hi")])
        headers = route.calls.last.request.headers
        assert headers["OpenAI-Organization"] == "org-123"
        assert headers["X-Gateway-Token"] == "gw-1"


# MARK: Register Pricing


_CUSTOM_TIER = PricingTier(input_cost_per_token=10e-6, output_cost_per_token=20e-6, cache_read_cost_per_token=1e-6)
_CUSTOM_WRITE_TIER = _CUSTOM_TIER.model_copy(update={"cache_creation_cost_per_token": 12e-6})


class TestRegisterPricing:
    def test_custom_for_unknown_model(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        completion = _completion("custom-v1")
        completion["usage"] = {"prompt_tokens": 1000, "completion_tokens": 500}
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, json=completion))
        sync_provider.register_pricing(
            "custom-v1", ModelPricing(tiers=[PricingTier(input_cost_per_token=5e-6, output_cost_per_token=15e-6)])
        )
        result = sync_provider.chat("custom-v1", [UserMessage(content="Hi")])
        assert result.cost is not None
        assert result.cost.input_cost == pytest.approx(1000 * 5e-6)

    @pytest.mark.parametrize(
        ("pricing", "write_cost"),
        [
            pytest.param(ModelPricing(tiers=[_CUSTOM_TIER]), 0.5, id="no-write-rate"),
            pytest.param(ModelPricing(tiers=[_CUSTOM_WRITE_TIER]), 0.6, id="write-rate"),
            pytest.param(
                ModelPricing(tiers=[_CUSTOM_TIER, _CUSTOM_WRITE_TIER.model_copy(update={"min_input_tokens": 50_000})]),
                0.6,
                id="long-context-write-rate-only",
            ),
            pytest.param(
                ModelPricing(
                    tiers=[_CUSTOM_TIER],
                    schedules=[PricingSchedule(valid_from=date(2026, 1, 1), tiers=[_CUSTOM_WRITE_TIER])],
                ),
                0.6,
                id="scheduled-write-rate-only",
            ),
            pytest.param(
                ModelPricing(
                    tiers=[_CUSTOM_TIER.model_copy(update={"cache_creation_cost_per_token_by_ttl": {"12h": 25e-6}})]
                ),
                0.5,
                id="12h-write-rate-only",
            ),
        ],
    )
    def test_custom_pricing_with_reported_cache_writes(
        self,
        sync_provider: OpenAIProvider,
        respx_mock: respx.MockRouter,
        pricing: ModelPricing,
        write_cost: float,
    ) -> None:
        completion = _completion("custom-v1")
        completion["usage"] = {
            "prompt_tokens": 100_000,
            "completion_tokens": 10_000,
            "prompt_tokens_details": {"cached_tokens": 20_000, "cache_write_tokens": 50_000},
        }
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, json=completion))
        sync_provider.register_pricing(
            "custom-v1",
            pricing,
        )
        result = sync_provider.chat("custom-v1", [UserMessage(content="Hi")])
        assert result.cost is not None
        assert result.cost.model_dump() == pytest.approx(
            Cost(
                input_cost=0.3,
                output_cost=0.2,
                cache_read_cost=0.02,
                cache_creation_cost=write_cost,
                total_cost=0.52 + write_cost,
            ).model_dump()
        )

    def test_unknown_model_none_cost(self, sync_provider: OpenAIProvider, respx_mock: respx.MockRouter) -> None:
        completion = _completion("totally-unknown")
        respx_mock.post(_CHAT_URL).mock(return_value=httpx.Response(200, json=completion))
        result = sync_provider.chat("totally-unknown", [UserMessage(content="Hi")])
        assert result.cost is None


# MARK: Aclose & Preload


class TestAclose:
    async def test_closes_client(
        self, async_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        _ok(completion, _CHAT_URL, respx_mock)
        await async_provider.achat(MODEL, [UserMessage(content="Hi")])
        assert async_provider._async_client is not None
        await async_provider.aclose()
        assert async_provider._async_client is None

    async def test_noop_when_no_client(self, async_provider: OpenAIProvider) -> None:
        await async_provider.aclose()


class TestPreload:
    def test_preload(self) -> None:
        preload()


# MARK: Provider Params


class TestProviderParams:
    def test_all_params(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(
            MODEL, [UserMessage(content="Hi")], provider_params=OpenAIParams(service_tier="flex", seed=42, user="u1")
        )
        body = json.loads(route.calls.last.request.content)
        assert body["service_tier"] == "flex"
        assert body["seed"] == 42
        assert body["user"] == "u1"

    def test_prompt_cache_params(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(
            MODEL,
            [UserMessage(content="Hi")],
            provider_params=OpenAIParams(prompt_cache_key="tenant-42", prompt_cache_retention="24h"),
        )
        body = json.loads(route.calls.last.request.content)
        assert body["prompt_cache_key"] == "tenant-42"
        assert body["prompt_cache_retention"] == "24h"

    def test_empty_params(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(MODEL, [UserMessage(content="Hi")], provider_params=OpenAIParams())
        body = json.loads(route.calls.last.request.content)
        assert "service_tier" not in body

    def test_params_reasoning_effort_overrides(
        self, sync_provider: OpenAIProvider, completion: dict[str, Any], respx_mock: respx.MockRouter
    ) -> None:
        route = _ok(completion, _CHAT_URL, respx_mock)
        sync_provider.chat(
            MODEL,
            [UserMessage(content="Hi")],
            reasoning_effort="low",
            provider_params=OpenAIParams(reasoning_effort="high"),
        )
        body = json.loads(route.calls.last.request.content)
        assert body["reasoning_effort"] == "high"
