"""Tokenizer replays using only tokenizer.json from the pinned RadixArk snapshot."""

import os
from pathlib import Path

import pytest

from hibana.engine import think_guard as guard
from hibana.tokenizer import SnapshotTokenizer
from guard_replay import detector, replay


@pytest.fixture(scope="module")
def tokenizer():
    snapshot = os.environ.get("QWEN_FLASHNEXT_TOKENIZER_DIR")
    if not snapshot:
        pytest.skip("Set QWEN_FLASHNEXT_TOKENIZER_DIR to the pinned tokenizer.json directory")
    tok = SnapshotTokenizer(Path(snapshot))
    assert tok.encode("<think>") == [guard._OPEN_ID]
    assert tok.encode("</think>") == [guard._CLOSE_ID]
    guard.install_newline_ids(tok._tok.get_vocab(with_added_tokens=True))
    return tok


def reasoning_replay(module, tokenizer, reasoning, prompt="", **kwargs):
    return replay(module, tokenizer.encode(reasoning), tokenizer.encode(prompt) + [guard._OPEN_ID], **kwargs)


@pytest.mark.parametrize("family", ["LONG_HARD", "LONG_LOWNOV"])
@pytest.mark.parametrize("chunk", [1, 4, 8])
def test_shell_prompt_restated_in_reasoning(tokenizer, family, chunk):
    prompt = (
        "Think about the shell command echo 'it's fine' and the stray double quote in "
        '"hello, then answer in one line: what does the command print?'
    )
    # Position the echoes above the 512-token floor and in the reported length range.
    prefix = """A shell separates its input into tokens before it decides what program to run.
    Whitespace will ordinarily mark the end of a word. An opening apostrophe
    changes that rule for everything up to the next apostrophe. During that
    interval a space belongs to the word. The apostrophe itself has syntax
    rather than becoming a character passed to the program.

    An apostrophe in the middle of a contraction can therefore change where the
    quoted region ends. Adjacent quoted and unquoted letters still make one
    word if there is no separating whitespace. If a final apostrophe then
    opens a new region at the end of the command, the shell must keep reading
    until the region closes. At an interactive terminal the user sees the
    secondary prompt. When the source of commands is a file, reaching its end
    makes the parser report a syntax error.

    A double quote is a different delimiter with different expansion rules.
    In particular, variables may expand inside that kind of quoting. A quote
    that appears in a sentence about the command belongs to the sentence
    unless the sentence is itself being passed to the shell. The question
    packages two separate examples in a way that makes the distinction easy
    to overlook. I should identify precisely where the proposed command ends
    before deciding how many quotes its parser sees.

    There are also differences between shells and between echo implementations,
    especially for escape sequences and options such as the flag that drops a
    trailing newline. None of those differences matter if parsing never
    succeeds. Giving an output string would imply that the builtin ran,
    so the short answer should convey the parse result in ordinary language.
    It can describe the unmatched apostrophe without proposing a rewritten
    command. In the supplied wording the line that contains the final
    instructions is outside the input given to echo. The presence of that
    instruction determines the shape of the answer, while the characters
    nearer the beginning determine whether the command actually runs.
    This also explains why treating the double quote as part of the shell
    expression could lead to an answer to a different question."""
    connectors = (
        "The first task was stated as follows.",
        "The apostrophe changes the shell parse.",
        "The separate double quote is just part of the question.",
        "Consider the user's wording again.",
        "There is no closing quote after the final word.",
        "The literal request is worth reading once more.",
    )
    reasoning = prefix + "\n" + "\n".join(f"{line}\n{prompt}" for line in connectors)
    module = detector(family)
    # Use the full guard for the protected replay and isolate detectors to show
    # that the quote supplies the n-gram that would otherwise trigger.
    assert reasoning_replay(module, tokenizer, reasoning, chunk=chunk, limit=4096).output_ids[-1] == guard._CLOSE_ID
    expected = tokenizer.encode(reasoning)
    assert reasoning_replay(module, tokenizer, reasoning, prompt, chunk=chunk, limit=4096).output_ids == expected
    assert reasoning_replay(vars(guard), tokenizer, reasoning, prompt, chunk=chunk, limit=4096).output_ids == expected


@pytest.mark.parametrize("chunk", [1, 8])
def test_modular_chain_multiplier_schedule(tokenizer, chunk):
    # Reconstruct tedinoue's 60-step chain using the schedule in the #43
    # diagnosis. The original prompt and full trace were not posted.
    cycle = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
    numbers = (cycle * 6)[:60]
    schedule = ", ".join(map(str, numbers))
    prompt = (
        "Starting from 1, perform 60 modular steps. For step i, multiply by the "
        "i-th multiplier, add i, then take the result modulo 1000003.\n"
        f"Multipliers in order: {schedule}.\nWhat is the final result?"
    )
    reasoning = f"The 60 multipliers in order are: {schedule}. Now I can calculate the intermediate values."
    module = detector("LONG_LOWNOV", HIBANA_TG_LONG_THINK_MIN_TOKENS="0")
    assert reasoning_replay(module, tokenizer, reasoning, chunk=chunk).output_ids[-1] == guard._CLOSE_ID
    expected = tokenizer.encode(reasoning)
    assert reasoning_replay(module, tokenizer, reasoning, prompt, chunk=chunk).output_ids == expected
    assert reasoning_replay(vars(guard), tokenizer, reasoning, prompt, chunk=chunk).output_ids == expected


@pytest.mark.parametrize("family", ["LONG_HARD", "LONG_LOWNOV"])
@pytest.mark.parametrize("copied", [False, True])
def test_contiguous_prose_loop_still_closes_thinking(tokenizer, family, copied):
    unit = (
        " I should check the shell command again since the quote decides whether "
        "the command has a complete argument and can print a result."
    )
    prompt = unit if copied else "Give a short answer about shell quoting."
    module = detector(family)
    result = reasoning_replay(module, tokenizer, unit * 40, prompt, chunk=1, limit=4096)
    assert result.output_ids[-1] == guard._CLOSE_ID


@pytest.mark.parametrize("chunk", [1, 4, 8])
def test_shared_prefix_url_copy_and_identical_line_loop(tokenizer, chunk, monkeypatch):
    # The 31-token-line reproduction in the #34 diagnosis used this host and path.
    base = f"https://{'a' * 40}.com/{'b' * 32}/{'c' * 32}/item"
    lines = [f"{base}{i:02d}.txt\n" for i in range(1, 51)]
    answer = "".join(lines)
    prompt = tokenizer.encode("Copy these URLs verbatim, one URL per line:\n" + answer)
    expected = tokenizer.encode(answer) + [guard._EOS_ID]
    module = detector("SHORT_LOWNOV")
    window_type = module["_PhaseWindow"]
    with monkeypatch.context() as legacy:
        legacy.setattr(window_type, "_copied_span", lambda *_: False)
        legacy.setattr(window_type, "_distinct_lines", lambda *_: False)
        unprotected = window_type().push_and_check(expected[:-1], mode="prose")
    assert unprotected == "short_lownov_n10_k7"
    for guard_module in (module, vars(guard)):
        assert replay(guard_module, expected, prompt, chunk=chunk).output_ids == expected
        loop = tokenizer.encode(lines[0] * 50)
        result = replay(guard_module, loop, prompt, chunk=chunk)
        assert result.finished and result.output_ids[-1] == guard._EOS_ID
        assert len(result.output_ids) < len(loop)
