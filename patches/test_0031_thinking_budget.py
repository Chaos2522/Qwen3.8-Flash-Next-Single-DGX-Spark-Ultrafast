"""CPU checks for the HTTP error and existing output cap and effort settings."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

from hibana.api.server import create_app
from hibana.api.validation import _sampling_from, _template_kwargs


async def post(app, path, body):
    messages = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {"type": "http", "method": "POST", "path": path, "query_string": b"",
             "headers": [(b"content-type", b"application/json")]}
    await app(scope, receive, send)
    return messages[0]["status"], json.loads(messages[-1]["body"])


async def check_http():
    engine = Mock()
    tok = SimpleNamespace(encode=Mock(), decode=Mock())
    tmpl = SimpleNamespace(render=Mock())
    app = create_app(engine, tok, tmpl, {})
    body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2000}
    for fields in ({"thinking_budget": 300}, {"thinking_budget": None},
                   {"chat_template_kwargs": {"thinking_budget": 300}},
                   {"sampling_params": {"thinking_budget": 300}}):
        status, result = await post(app, "/v1/chat/completions", {**body, **fields})
        assert status == 400 and result["error"]["type"] == "invalid_request_error", result
        assert "thinking_budget is unsupported" in result["error"]["message"], result
        assert "max_tokens" in result["error"]["message"], result
    status, result = await post(app, "/v1/messages", {**body, "thinking_budget": 300})
    assert status == 400 and "thinking_budget is unsupported" in result["error"]["message"], result
    assert (await post(app, "/v1/responses", body))[0] == 404
    engine.submit.assert_not_called()
    tmpl.render.assert_not_called()


asyncio.run(check_http())
assert _sampling_from({"max_tokens": 2000, "max_completion_tokens": 500,
                       "sampling_params": {"max_new_tokens": 300}}).max_new_tokens == 2000
assert _sampling_from({"max_completion_tokens": 500,
                       "sampling_params": {"max_new_tokens": 300}}).max_new_tokens == 500
assert _sampling_from({"sampling_params": {"max_new_tokens": 300}}).max_new_tokens == 300
for value, expected in (("low", "low"), ("medium", "medium"), ("high", "xhigh"),
                        ("xhigh", "xhigh"), ("max", "xhigh")):
    body = {"reasoning_effort": value, "max_tokens": 2000}
    assert _template_kwargs(body) == ({"reasoning_effort": expected}, True)
    assert _sampling_from(body).max_new_tokens == 2000
assert _template_kwargs({"reasoning_effort": "high", "chat_template_kwargs": {
    "reasoning_effort": "low", "enable_thinking": False}}) == ({"reasoning_effort": "low"}, False)
assert _template_kwargs({"output_config": {"effort": "high"}}) == ({"reasoning_effort": "xhigh"}, True)

print("0031-thinking-budget: ok")
