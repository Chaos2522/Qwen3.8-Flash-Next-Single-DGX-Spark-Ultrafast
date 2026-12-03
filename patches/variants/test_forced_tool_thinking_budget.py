"""Check the opt-in default for named tool turns without loading a model."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from hibana.api.server import create_app
from hibana.engine import config


async def request(path, fields, budget):
    req = SimpleNamespace(prefix_len=0)
    queue = asyncio.Queue()
    queue.put_nowait(([], True, "stop"))
    engine = SimpleNamespace(submit=AsyncMock(return_value=SimpleNamespace(queue=queue, req=req)))
    tokenizer = SimpleNamespace(encode=lambda text: list(map(ord, text)), decode=lambda ids, **kw: "")
    template = SimpleNamespace(render=lambda messages, enable_thinking, **kw: "prompt<think>" if enable_thinking else "prompt")
    app = create_app(engine, tokenizer, template, {}, grammars=SimpleNamespace(tool_call=Mock()))
    messages = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(fields).encode(), "more_body": False}

    async def send(message):
        messages.append(message)

    with config.using(config.EngineConfig.from_env(budget)):
        await app({"type": "http", "method": "POST", "path": path, "query_string": b"",
                   "headers": [(b"content-type", b"application/json")]}, receive, send)
    assert messages[0]["status"] == 200, messages
    return engine.submit.await_args.args[1]


async def check():
    schema = {"type": "object", "properties": {}}
    base = {"model": "local-ai", "max_tokens": 8192, "messages": [{"role": "user", "content": "Write the file."}]}
    opt_in = {"HIBANA_FORCED_TOOL_THINKING_BUDGET": "512"}
    chat = "/v1/chat/completions"
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": schema}}]
    forced = {**base, "tools": tools, "tool_choice": {"type": "function", "function": {"name": "write_file"}}}
    assert (await request(chat, forced, {})).thinking_budget is None
    params = await request(chat, forced, opt_in)
    assert params.thinking_budget == 512 and params.max_new_tokens == 8192
    assert (await request(chat, {**forced, "thinking_budget": 0}, opt_in)).thinking_budget == 0
    for choice in ("auto", "required"):
        assert (await request(chat, {**forced, "tool_choice": choice}, opt_in)).thinking_budget is None
    assert (await request(chat, {**forced, "chat_template_kwargs": {"enable_thinking": False}},
                          opt_in)).thinking_budget is None
    forced = {**base, "tools": [{"name": "write_file", "input_schema": schema}],
              "tool_choice": {"type": "tool", "name": "write_file"}}
    assert (await request("/v1/messages", forced, opt_in)).thinking_budget == 512
    native = {"type": "enabled", "budget_tokens": 1000}
    assert (await request("/v1/messages", {**forced, "thinking": native}, opt_in)).thinking_budget == 1000


asyncio.run(check())
print("Forced-tool reasoning budget variant: ok")
