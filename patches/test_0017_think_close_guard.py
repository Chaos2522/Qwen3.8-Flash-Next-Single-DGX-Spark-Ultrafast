"""Build-time regression tests for 0017-think-close-fence-and-eos-guard.patch.

Covers:
  1. Issue #30: newline resets quote/backtick line parity even when the newline token
     contains no quote/backtick, and tables span the model's full vocab_size.
  2. Line-start-only ``` fence tracking: quoting inline ```python mid-sentence inside
     <think> must NOT flip fence parity and trap </think>, while real line-start and
     indented code fences still block </think> until closed.
  3. Visible premature-EOS guard: EOS_IDS (248046, 248044) stay masked inside <think>,
     unclosed <tool_call>...</tool_call>, unclosed line-start ``` fences, and unclosed
     inline single-backtick spans (with ``` stripped so closing fences immediately
     re-enable EOS), and state resets cleanly on </think>.
"""
from __future__ import annotations

import types

import torch

from hibana.engine import think_close as tc

VOCAB = {
    "5": 0,
    '"': 1,
    "Ġscreen": 2,
    "Ċ": 3,
    "`": 4,
    "Ġplain": 5,
    "ĊĊ": 6,
    '"Ċ': 7,
    "```": 8,
    'Ċ"': 9,
    "inside": 10,
    "Ġa": 11,
    "Ġ```": 12,
    "python": 13,
    "ĠĠĠĠ": 14,
    "def": 15,
    "Ċ```": 16,
    "x": 17,
}
V = 248320  # wider than tokenizer vocab (Flash-Next: 248,320 vs 248,077)
NL, QUOTE, TICK, PLAIN = VOCAB["Ċ"], VOCAB['"'], VOCAB["`"], VOCAB["Ġplain"]


class _Tok:
    def __init__(self):
        self._tok = types.SimpleNamespace(get_vocab=lambda with_added_tokens=True: dict(VOCAB))

    def decode(self, ids, skip_special_tokens=True):
        return ""


def _ex():
    ex = types.SimpleNamespace(device=torch.device("cpu"), target=types.SimpleNamespace(vocab_size=V))
    tc.install(ex, _Tok())
    return ex


def _req(tokens, *, thinking=True):
    r = types.SimpleNamespace(prompt_ids=[tc.OPEN_ID] if thinking else [0], output_ids=[])
    for t in tokens:
        r.output_ids.append(t)
        tc.note(r, t)
    return r


def _logits(rows):
    return torch.zeros(rows, V)


def _close_legal_after(ex, tokens):
    r = _req(tokens, thinking=True)
    z = _logits(1)
    tc.sample(z, [r], [tokens[-1]], ex._think_nl, fence_par_flags=[tc.fence_par(r)])
    return bool(torch.isfinite(z[0, tc.CLOSE_ID]))


def main() -> None:
    ex = _ex()

    # 1. Full vocab_size table coverage (Issue #30)
    assert ex._think_nl.shape[0] == V
    assert ex._think_fence.shape[0] == V
    assert ex._think_bt.shape[0] == V
    assert ex._think_dq.shape[0] == V

    # 2. Issue #30: odd quote or backtick does not outlive its line
    assert _close_legal_after(ex, [0, QUOTE, 2, NL])                      # 5" screen\n
    assert _close_legal_after(ex, [0, QUOTE, 2, NL, PLAIN, NL, VOCAB["ĊĊ"]])
    assert _close_legal_after(ex, [0, TICK, 2, NL])                       # stray backtick + \n
    assert _close_legal_after(ex, [0, VOCAB['"Ċ']])                       # quote + newline in one token
    assert tc.line_state(_req([0, QUOTE, 2, NL])) == (0, 0)
    assert tc.line_state(_req([0, NL, VOCAB['Ċ"']])) == (0, 1)            # quote after newline opens new line
    assert not _close_legal_after(ex, [0, QUOTE, 2])                      # mid-line still masked
    assert not _close_legal_after(ex, [0, PLAIN])                         # mid-line still masked

    # 3. Real line-start and indented ``` code fences block </think> until closed
    assert not _close_legal_after(ex, [VOCAB["```"], NL])
    assert _close_legal_after(ex, [VOCAB["```"], NL, VOCAB["```"], NL])
    assert not _close_legal_after(ex, [NL, VOCAB["ĠĠĠĠ"], VOCAB["```"], VOCAB["python"], NL])
    assert _close_legal_after(
        ex,
        [NL, VOCAB["ĠĠĠĠ"], VOCAB["```"], VOCAB["python"], NL, VOCAB["ĠĠĠĠ"], VOCAB["```"], NL],
    )

    # 4. Inline ```python mid-sentence inside <think> MUST NOT lock </think>
    inline_tokens = [VOCAB["inside"], VOCAB["Ġa"], VOCAB["Ġ```"], VOCAB["python"], NL]
    assert tc.fence_par(_req(inline_tokens)) == 0
    assert _close_legal_after(ex, inline_tokens)
    # Same check across speculative verify() drafts
    r_inline = _req([], thinking=True)
    drafts = torch.tensor([inline_tokens])
    prev = torch.tensor([NL] + inline_tokens)
    z = _logits(len(inline_tokens) + 1)
    tc.verify(z, [r_inline], drafts, prev, ex._think_nl, fence=ex._think_fence, bt=ex._think_bt, dq=ex._think_dq)
    assert torch.isfinite(z[len(inline_tokens), tc.CLOSE_ID])
    for eos in tc.EOS_IDS:
        assert not torch.isfinite(z[len(inline_tokens), eos])  # EOS still blocked inside <think>

    # 5. Visible response: EOS masked inside line-start ``` fence, <tool_call>, and inline `...`
    r_vis = _req([tc.CLOSE_ID], thinking=True)
    assert not tc.think_open(r_vis)
    drafts_fence = torch.tensor([[VOCAB["ĊĊ"], VOCAB["```"], VOCAB["python"], NL, VOCAB["```"]]])
    prev_fence = torch.tensor([tc.CLOSE_ID, VOCAB["ĊĊ"], VOCAB["```"], VOCAB["python"], NL, VOCAB["```"]])
    zv = _logits(6)
    tc.verify(zv, [r_vis], drafts_fence, prev_fence, ex._think_nl, fence=ex._think_fence, bt=ex._think_bt, dq=ex._think_dq)
    assert torch.isfinite(zv[1, tc.EOS_IDS[0]])       # before fence: EOS legal
    assert not torch.isfinite(zv[2, tc.EOS_IDS[0]])   # inside fence: EOS blocked
    assert not torch.isfinite(zv[4, tc.EOS_IDS[0]])   # still inside fence: EOS blocked
    assert torch.isfinite(zv[5, tc.EOS_IDS[0]])       # after closing ```: EOS legal

    # <tool_call>...</tool_call> EOS guard
    r_tc = _req([tc.CLOSE_ID], thinking=True)
    drafts_tc = torch.tensor([[tc.TOOL_OPEN_ID, VOCAB["x"], tc.TOOL_CLOSE_ID]])
    prev_tc = torch.tensor([tc.CLOSE_ID, tc.TOOL_OPEN_ID, VOCAB["x"], tc.TOOL_CLOSE_ID])
    ztc = _logits(4)
    tc.verify(ztc, [r_tc], drafts_tc, prev_tc, ex._think_nl, fence=ex._think_fence, bt=ex._think_bt, dq=ex._think_dq)
    assert not torch.isfinite(ztc[1, tc.EOS_IDS[0]])
    assert not torch.isfinite(ztc[2, tc.EOS_IDS[0]])
    assert torch.isfinite(ztc[3, tc.EOS_IDS[0]])

    # Inline single-backtick EOS guard with newline reset
    r_bt = _req([tc.CLOSE_ID], thinking=True)
    drafts_bt = torch.tensor([[TICK, VOCAB["x"], TICK, TICK, NL]])
    prev_bt = torch.tensor([tc.CLOSE_ID, TICK, VOCAB["x"], TICK, TICK, NL])
    zbt = _logits(6)
    tc.verify(zbt, [r_bt], drafts_bt, prev_bt, ex._think_nl, fence=ex._think_fence, bt=ex._think_bt, dq=ex._think_dq)
    assert not torch.isfinite(zbt[1, tc.EOS_IDS[0]])  # open `
    assert torch.isfinite(zbt[3, tc.EOS_IDS[0]])      # closed `x`
    assert not torch.isfinite(zbt[4, tc.EOS_IDS[0]])  # odd `
    assert torch.isfinite(zbt[5, tc.EOS_IDS[0]])      # reset by \n

    print("0017-think-close-fence-and-eos-guard: ok")


if __name__ == "__main__":
    main()
