"""CPU regression tests through Hibana's FastAPI endpoints."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from hibana.engine.request import Request
from tests.unit.test_messages_api import body, encode, fake_app, post

CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"


@pytest.mark.parametrize("path,fields,expected_budget,effort,thinking", [
    (CHAT, {"thinking_budget": 0, "reasoning_effort": "high",
            "chat_template_kwargs": {"thinking_budget": 20}}, 0, "xhigh", True),
    (CHAT, {"reasoning_effort": "high",
            "chat_template_kwargs": {"thinking_budget": 12, "reasoning_effort": "low"}}, 12, "low", True),
    (CHAT, {"reasoning_effort": "medium"}, None, "medium", True),
    (CHAT, {"reasoning_effort": "unsupported", "thinking": {"type": "enabled", "budget_tokens": 12}},
     None, None, True),
    (CHAT, {"thinking_budget": 12, "chat_template_kwargs": {"enable_thinking": False}}, None, None, False),
    (MESSAGES, {"thinking_budget": 3.0, "thinking": {"type": "enabled", "budget_tokens": 12},
                "chat_template_kwargs": {"thinking_budget": 20}, "output_config": {"effort": "high"}}, 3, "xhigh", True),
    (MESSAGES, {"thinking": {"type": "enabled", "budget_tokens": 12}, "output_config": {"effort": "low"},
                "chat_template_kwargs": {"thinking_budget": 20, "enable_thinking": False}}, 12, "low", True),
    (MESSAGES, {"thinking": {"type": "adaptive", "budget_tokens": 12}, "output_config": {"effort": "unsupported"}},
     None, None, True),
    (MESSAGES, {"thinking": {"type": "adaptive", "budget_tokens": 12}, "reasoning_effort": "max",
                "output_config": {"effort": "low"}, "chat_template_kwargs": {"thinking_budget": 20}}, 20, "xhigh", True),
    (MESSAGES, {"thinking": {"type": "disabled", "budget_tokens": 12}, "thinking_budget": 20}, None, None, False),
])
def test_budget_and_effort_reach_engine_and_template(path, fields, expected_budget, effort, thinking):
    response, engine, template = post(body(max_tokens=32, **fields), path=path)
    assert response.status_code == 200, response.text
    params = engine.submit.await_args.args[1]
    assert params.max_new_tokens == 32
    assert params.thinking_budget == expected_budget
    kwargs = template.render.call_args.kwargs
    assert kwargs["enable_thinking"] is thinking
    assert kwargs.get("reasoning_effort") == effort
    assert "thinking_budget" not in kwargs


@pytest.mark.parametrize("path", [CHAT, MESSAGES])
@pytest.mark.parametrize("budget", [-1, True, 2.5, "12"])
def test_reject_invalid_thinking_budget(path, budget):
    response, engine, _ = post(body(thinking_budget=budget), path=path)
    assert response.status_code == 400
    assert "thinking_budget must be a nonnegative integer" in response.text
    engine.submit.assert_not_awaited()


@pytest.mark.parametrize("path,fields,error", [
    (CHAT, {"sampling_params": {"thinking_budget": 12}}, "send thinking_budget at the top level"),
    (MESSAGES, {"sampling_params": {"thinking_budget": 12}}, "send thinking_budget at the top level"),
    (MESSAGES, {"thinking": {"type": "enabled", "budget_tokens": -1}}, "thinking_budget must be a nonnegative integer"),
    (MESSAGES, {"thinking": {"type": "unknown"}}, "thinking.type must be"),
    (MESSAGES, {"max_tokens": None, "max_completion_tokens": 32}, "max_tokens is required"),
    (CHAT, {"max_tokens": 0}, "max_new_tokens must be a positive integer"),
    (MESSAGES, {"max_tokens": 0}, "max_new_tokens must be a positive integer"),
])
def test_reject_invalid_or_unsupported_field_placement(path, fields, error):
    response, engine, _ = post(body(**fields), path=path)
    assert response.status_code == 400
    assert error in response.text
    engine.submit.assert_not_awaited()


@pytest.mark.parametrize("path,limit,fields,expected", [
    (CHAT, 64, {"max_tokens": 9, "max_completion_tokens": 14, "sampling_params": {"max_new_tokens": 15}}, 9),
    (CHAT, 64, {"max_tokens": None, "max_completion_tokens": 14, "sampling_params": {"max_new_tokens": 15}}, 14),
    (CHAT, 64, {"max_tokens": None, "sampling_params": {"max_new_tokens": 15}}, 15),
    (CHAT, 16, {"max_tokens": None}, 16 - len(encode("prompt<think>\n"))),
    (MESSAGES, 64, {"max_tokens": 9, "max_completion_tokens": 14, "sampling_params": {"max_new_tokens": 15}}, 9),
    (MESSAGES, 16, {"max_tokens": 100}, 16 - len(encode("prompt<think>\n"))),
])
def test_budget_clamps_to_total_output_cap(path, limit, fields, expected):
    async def submit(ids, params, media):
        assert params.thinking_budget == params.max_new_tokens == expected
        req = Request(ids, replace(params, stop_token_ids=()))
        for token in encode("r" * (expected + 1)):
            req.push(token)
            if req.finished:
                break
        queue = asyncio.Queue()
        queue.put_nowait((req.output_ids, req.finished, req.finish_reason))
        return SimpleNamespace(queue=queue, req=req)

    async def run():
        app, _ = fake_app(SimpleNamespace(submit=submit), {"context_length": limit})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            return await client.post(path, json=body(thinking_budget=512, reasoning_effort="high", **fields))

    response = asyncio.run(run())
    assert response.status_code == 200, response.text
    data = response.json()
    if path == CHAT:
        assert data["choices"][0]["finish_reason"] == "length"
        assert data["usage"]["completion_tokens"] == expected
    else:
        assert data["stop_reason"] == "max_tokens"
        assert data["usage"]["output_tokens"] == expected


def test_responses_api_is_unavailable():
    response, engine, _ = post(body(thinking_budget=12), path="/v1/responses")
    assert response.status_code == 404
    engine.submit.assert_not_awaited()
