"""Build-time CPU tests for the draft's explicit budget and the existing output cap."""
import torch

from hibana.api.validation import _sampling_from, _template_kwargs, _thinking_budget
from hibana.engine import think_close
from hibana.engine.request import Request
from hibana.engine.sampler import InvalidRequest, SamplingParams
from hibana.engine.think_guard import apply_think_guard


for value in (-1, True, 1.5, "300"):
    try:
        _thinking_budget({"thinking_budget": value}, True)
    except InvalidRequest as error:
        assert str(error) == "thinking_budget must be a nonnegative integer"
    else:
        raise AssertionError(f"accepted invalid reasoning budget {value!r}")
assert _thinking_budget({"thinking_budget": 0}, True, native=300) == 0
assert _thinking_budget({"chat_template_kwargs": {"thinking_budget": 300}}, True, native=200) == 200
assert _thinking_budget({"chat_template_kwargs": {"thinking_budget": 300}}, True) == 300
assert _thinking_budget({"thinking_budget": 300}, False) is None
assert _template_kwargs({"chat_template_kwargs": {"thinking_budget": 300}}) == ({}, True)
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

# Hibana #6 plain and speculative logits cases, on the pinned recipe token IDs.
open_id, close_id = think_close.OPEN_ID, think_close.CLOSE_ID
vocab = close_id + 1
newline = torch.zeros(vocab, dtype=torch.bool)
req = Request([open_id, 7], SamplingParams(max_new_tokens=10, stop_token_ids=(), thinking_budget=0))
logits = torch.zeros(1, vocab)
logits[0, 5] = 10
assert think_close.sample(logits, [req], [7], newline)
assert logits.argmax(-1).tolist() == [close_id]
req.push(close_id)
logits.zero_()
logits[0, 5] = 10
assert not think_close.sample(logits, [req], [close_id], newline)
assert logits.argmax(-1).tolist() == [5]

reqs = [Request([open_id], SamplingParams(max_new_tokens=20, stop_token_ids=(), thinking_budget=5)) for _ in range(2)]
for req in reqs:
    for token in (2, 3, 4):
        req.push(token)
logits = torch.zeros(8, vocab)
logits[:, 5] = 10
logits[4, close_id] = 20
drafts = torch.tensor([[5, 6, 7], [close_id, 6, 7]])
prev = torch.tensor([4, 5, 6, 7, 4, close_id, 6, 7])
newline[4] = True
assert think_close.verify(logits, reqs, drafts, prev, newline)
assert logits.argmax(-1).view(2, 4).tolist() == [[5, 5, close_id, 5], [close_id, 5, 5, 5]]

req = Request([open_id], SamplingParams(max_new_tokens=1800, stop_token_ids=(), thinking_budget=1500))
req.output_ids = list(range(3000, 4400))
assert apply_think_guard(req, [198], enabled_override=True) == [198]

print("0031-thinking-budget: ok")
