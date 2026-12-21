# SPDX-License-Identifier: MIT
"""Check the Inkling text header using the same Jinja environment as HF."""
from pathlib import Path

import pytest
from jinja2 import TemplateError
from transformers.utils.chat_template_utils import _compile_jinja_template

SOURCE = (Path(__file__).resolve().parents[1] / "model_dir" / "chat_template.jinja").read_text()
BASE = SOURCE.split("{# Local change for zero-effort")[0]
USER = dict(role="user", content="Name three trees.")
SYSTEM = dict(role="system", content="Keep it brief.")
PREVIOUS = dict(role="assistant", content="Oak, fir, maple.")
TOOL = dict(type="function", function=dict(name="time", parameters={"type":"object"}))


def render(text=SOURCE, **kwargs):
    defaults = dict(add_generation_prompt=True, messages=[USER])
    return _compile_jinja_template(text).render(**(defaults | kwargs))


@pytest.mark.parametrize("extra", [
    {}, {"reasoning_effort":"minimal"}, {"reasoning_effort":"high"}, {"reasoning_effort":0.1},
    {"reasoning_effort":"none", "tools":[TOOL]},
    {"reasoning_effort":0.0, "add_generation_prompt":False},
    {"reasoning_effort":"none", "messages":[USER, PREVIOUS]},
    {"reasoning_effort":0.0, "messages":[dict(role="user",content=[dict(type="image"),dict(type="text",text="Hi")])]},
    {"reasoning_effort":"none", "messages":[dict(role="user",content=[dict(type="image")]),PREVIOUS,USER]},
    {"messages":[SYSTEM, USER, PREVIOUS, USER]},
    {"messages":[USER, PREVIOUS, USER], "reasoning_effort":"none"}, {"tools":[TOOL]},
    {"add_generation_prompt":False, "messages":[USER, PREVIOUS]},
    {"messages":[dict(role="user", content=[dict(type="text", text="Hello")])]},
])
def test_ordinary_requests_keep_the_original_render(extra):
    assert render(**extra) == render(BASE, **extra)
    assert render(inkling_direct=False, **extra) == render(BASE, **extra)


@pytest.mark.parametrize("effort", [0, 0.0, "none"])
@pytest.mark.parametrize("content", [
    USER["content"], [dict(type="text",text=USER["content"])], [dict(type="input_text",text=USER["content"])],
    [USER["content"]]
])
def test_direct_header_matches_a_real_assistant_turn(effort,content):
    opts = dict(reasoning_effort=effort, messages=[dict(role="user",content=content)])
    direct = render(**opts)
    assert direct == render(inkling_direct=True, **opts)
    assert render(inkling_direct=False, **opts) == render(BASE, **opts)
    empty = "<|message_model|><|content_thinking|><|end_message|>"
    assert direct == render(BASE, **opts) + empty + "<|message_model|><|content_text|>"
    previous = dict(PREVIOUS, reasoning_content="_")
    assert direct + PREVIOUS["content"] + "<|end_message|><|content_model_end_sampling|>" == render(
        BASE, messages=[USER, previous], add_generation_prompt=False, reasoning_effort=effort
    ).replace("<|content_thinking|>_", "<|content_thinking|>")


@pytest.mark.parametrize("extra", [
    {"reasoning_effort":None}, {"reasoning_effort":"high"}, {"tools":[TOOL]},
    {"messages":[USER, PREVIOUS]}, {"add_generation_prompt":False},
    {"messages":[USER, PREVIOUS, USER]},
    {"messages":[dict(role="user",content=[dict(type="image_url")])]},
    {"inkling_direct":"true"}, {"inkling_direct":1}
])
def test_header_rejects_incompatible_overrides(extra):
    with pytest.raises(TemplateError, match="inkling_direct"):
        render(**(dict(inkling_direct=True, reasoning_effort="none") | extra))
