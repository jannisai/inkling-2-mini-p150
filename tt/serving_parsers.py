# SPDX-License-Identifier: MIT
"""vLLM serving parsers for Inkling-2-Mini's output format (every marker is one special token):

    <|message_model|><|content_thinking|>...reasoning...<|end_message|>
    <|message_model|><|content_text|>...visible text...<|end_message|>
    <|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF"}}<|end_message|>

Loaded into vLLM through its plugin hooks (both classes register themselves on import; parsing runs in the
API-server process, nothing to install):
    --middleware models.demos.inkling.tt.serving_context.InklingParserMiddleware
    --reasoning-parser inkling_mini --reasoning-parser-plugin models/demos/inkling/tt/serving_parsers.py
    --enable-auto-tool-choice --tool-call-parser inkling_mini --tool-parser-plugin <same file>

Why not vLLM 0.26's own `inkling` parsers (same marker set, verified against Mini's template and raw stream): its
reasoning side leaves <|end_message|> in `content` and never splits streams, and in streaming its phase logic treats
every chat TURN's closing <|end_message|> as "reasoning ended". These are classic parsers:
  * reasoning: thinking block -> `reasoning`. Per request (adjust_request): when tools are in play the phase
    ends at the FIRST <|end_message|> and the raw remainder goes to the tool parser; otherwise (no tools, or
    tool_choice "none", for which vLLM bypasses its tool parser and passes raw deltas) at the SECOND one, because
    vLLM routes content deltas around the parser once the phase ends and the answer block still has to lose
    its markers.
  * tool calls: re-parses the accumulated text on every delta and emits diffs (robust to delta boundaries);
    plain answer text is streamed as `content`, invocations as `tool_calls`."""
import json
import os
import re
from typing import TYPE_CHECKING

from models.demos.inkling.tt.serving_context import current_request
from vllm.entrypoints.chat_utils import make_tool_call_id
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.reasoning import ReasoningParserManager
from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.abstract_tool_parser import ToolParser

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

MESSAGE_MODEL = "<|message_model|>"
THINK = "<|content_thinking|>"
TEXT = "<|content_text|>"
END = "<|end_message|>"
INVOKE = "<|content_invoke_tool_json|>"
INVOKE_TEXT = "<|content_invoke_tool_text|>"
TOOL_ERROR = "<|content_tool_error|>"
END_SAMPLING = "<|content_model_end_sampling|>"
_MARKERS = (MESSAGE_MODEL, THINK, TEXT, END, INVOKE, INVOKE_TEXT, TOOL_ERROR, END_SAMPLING)
_SPLIT = re.compile("(" + "|".join(re.escape(m) for m in _MARKERS) + ")")
_TEXT_KINDS = (TEXT, INVOKE_TEXT, TOOL_ERROR)


def _strip_markers(text: str) -> str:
    return "".join(p for p in _SPLIT.split(text) if p and p not in _MARKERS)


# ----------------------------------------------------------------------------------------------
# Reasoning parser
# ----------------------------------------------------------------------------------------------
@ReasoningParserManager.register_module("inkling_mini")
class InklingMiniReasoningParser(BaseThinkingReasoningParser):
    start_token = THINK
    end_token = END

    def is_reasoning_end(self, input_ids: "Sequence[int]") -> bool:
        # Also applied to the PROMPT at stream start (on the instance that will parse the stream): tool
        # declarations in it (<|content_xml|>) mean the tool parser takes over after the thinking block.
        if self._xml_id is not None and self._xml_id in input_ids:
            state = current_request.get()
            allow_tools = state.allow_tools if state is not None else self._allow_tools
            self._hand_over = bool(allow_tools)
        # A zero-effort prompt can contain its own empty thinking block.
        # Keep the output parser active until the response has finished so
        # that message separators do not leak into streamed assistant text.
        if tuple(input_ids[-5:]) == self._answer_header:
            return False
        # The base version answers "ended" for a prompt because every chat turn closes with <|end_message|>.
        # Reasoning can only have ended inside a thinking block that was opened.
        seen_start = False
        for tid in input_ids:
            if tid == self.start_token_id:
                seen_start = True
            elif tid == self.end_token_id and seen_start:
                return True
        return False

    def __init__(self, tokenizer: "TokenizerLike", *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        self._pre = ""                                # tool-parser mode: raw text seen before any block opened
        self._text_id = self.vocab.get(TEXT)
        self._answer_header = tuple(self.vocab.get(k) for k in (MESSAGE_MODEL, THINK, END, MESSAGE_MODEL, TEXT))
        self._invoke_id = self.vocab.get(INVOKE)
        self._allow_tools = False                    # direct users may adjust and parse with the same instance
        self._hand_over = False                      # set by the rendered request and prompt
        self._xml_id = self.vocab.get("<|content_xml|>")   # only tool declarations render this marker

    def is_reasoning_end_streaming(self, input_ids: "Sequence[int]", delta_ids) -> bool:
        # vLLM routes content deltas around the parser once reasoning "ended": without a tool parser the answer
        # block (<|message_model|><|content_text|>...<|end_message|>) must still pass through here to lose its
        # markers, so the phase only ends at the SECOND <|end_message|>; with the tool parser below active the
        # raw remainder is handed over at the first one -- or as soon as a text/tool block opens without any
        # thinking block.
        ids = list(input_ids)
        if not self._hand_over:
            return sum(1 for t in ids if t == self.end_token_id) >= 2
        if self.start_token_id not in ids:
            return self._text_id in ids or self._invoke_id in ids
        seen_start = False
        for t in ids:
            if t == self.start_token_id:
                seen_start = True
            elif t == self.end_token_id and seen_start:
                return True
        return False

    def adjust_request(self, request: "ChatCompletionRequest | ResponsesRequest"):
        # the block markers are special tokens: keep them in the detokenized text so the parsers can see them
        request.skip_special_tokens = False
        # The pinned TT MTP sampler refuses constrained decoding. Reject a
        # chat request here, before the API has sent a success header for SSE.
        if (os.environ.get("INKLING_PACKED_MTP") == "1" and hasattr(request, "extract_structured_outputs")
                and request.extract_structured_outputs() is not None):
            raise ValueError("Structured outputs are unavailable with TT speculative decoding. "
                             "Use a text response format or a server with constrained decoding.")
        self._allow_tools = bool(request.tools) and request.tool_choice != "none"
        # Rendering and streaming construct different parser instances. The HTTP
        # middleware creates their shared holder before vLLM forks the handler task.
        state = current_request.get()
        if state is not None:
            state.allow_tools = self._allow_tools
        return request

    def extract_reasoning(self, model_output: str, request: "ChatCompletionRequest | ResponsesRequest"):
        if self.start_token not in model_output:                 # e.g. a raw completion: no thinking block
            return None, (_strip_markers(model_output) or None)
        _, _, rest = model_output.partition(self.start_token)
        reasoning, sep, content = rest.partition(self.end_token)
        if not sep:                                              # cut off inside the thinking block
            return reasoning or None, None
        if bool(request.tools) and getattr(request, "tool_choice", "none") != "none":
            # An invocation needs the raw block text (the tool parser reads it); a plain text answer does not:
            # when no tool is called vLLM keeps this content verbatim, so strip the block markers here.
            return reasoning or None, (content if INVOKE in content else _strip_markers(content)) or None
        return reasoning or None, (_strip_markers(content) or None)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: "Sequence[int]",
        current_token_ids: "Sequence[int]",
        delta_token_ids: "Sequence[int]",
    ) -> DeltaMessage | None:
        if self._hand_over:
            return self._streaming_with_tools(delta_text, previous_token_ids, delta_token_ids)
        # state from the tokens emitted so far: inside a thinking block, or past its end (= answer), or before any
        in_reasoning = False
        for tid in previous_token_ids:
            if tid == self.start_token_id:
                in_reasoning = True
            elif tid == self.end_token_id:
                in_reasoning = False
        reasoning, content = "", ""
        for piece in _SPLIT.split(delta_text):                   # markers are single tokens: never split across deltas
            if not piece:
                continue
            if piece in _MARKERS:
                if piece == self.start_token:
                    in_reasoning = True
                elif piece == self.end_token:
                    in_reasoning = False
                continue
            if in_reasoning:
                reasoning += piece
            else:
                content += piece
        if not reasoning and not content:
            return None
        return DeltaMessage(reasoning=reasoning or None, content=content or None)

    def _streaming_with_tools(self, delta_text, previous_token_ids, delta_token_ids):
        """Tool parser active: vLLM keeps this parser in play only until the FIRST <|end_message|> of the thinking
        block (is_reasoning_end_streaming) and hands everything after it to the tool parser -- so that remainder
        is returned RAW (markers included); vLLM re-routes it there itself. Text seen before any block opened is
        held, so an answer that comes without a thinking block is handed over whole."""
        self._pre += delta_text
        if self.start_token_id not in previous_token_ids and self.start_token_id not in delta_token_ids:
            if any(m in self._pre for m in (TEXT, INVOKE, END)):   # content without thinking: hand it all over
                out, self._pre = self._pre, ""
                return DeltaMessage(content=out)
            return None
        text, self._pre = self._pre, ""
        cut = text.find(self.end_token)
        if cut < 0:                                               # inside the thinking block
            return DeltaMessage(reasoning=_strip_markers(text) or None)
        return DeltaMessage(reasoning=_strip_markers(text[:cut]) or None,
                            content=text[cut + len(self.end_token):] or None)   # raw remainder -> tool parser


# ----------------------------------------------------------------------------------------------
# Tool-call parser
# ----------------------------------------------------------------------------------------------
def _json_object_end(s: str, start: int) -> int | None:
    """Index one past the JSON object starting at s[start] == '{', or None while it is still unterminated."""
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if esc:
            esc = False
        elif in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _args_raw(payload: str) -> str:
    """The raw text of the invocation payload's "args" object (prefix-stable while the JSON is still arriving)."""
    m = re.search(r'"args"\s*:\s*', payload)
    if not m:
        return ""
    start = m.end()
    if start >= len(payload) or payload[start] != "{":
        return ""
    end = _json_object_end(payload, start)
    return payload[start:] if end is None else payload[start:end]


def _payload_name(payload: str) -> str | None:
    m = re.search(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)', payload)
    return json.loads(f'"{m.group(1)}"') if m else None


def _block_end(text: str, j: int) -> int:
    """Where the block that starts at j ends: at <|end_message|>, a new <|message_model|>, end-of-sampling or the text end."""
    ends = [text.find(m, j) for m in (END, MESSAGE_MODEL, END_SAMPLING)]
    ends = [e for e in ends if e != -1]
    return min(ends) if ends else len(text)


def parse_blocks(text: str):
    """(visible_text, calls) from generated text: drops role/thinking markers and blocks, concatenates text blocks,
    collects invocations as {name, payload, complete}. Text right after <|message_model|> that is not a content-kind
    marker is a function name waiting for <|content_invoke_tool_json|> (held back while it is still arriving)."""
    out, calls = [], []
    i, n = 0, len(text)
    at_block_start = False                           # just saw <|message_model|>
    while i < n:
        if text.startswith(MESSAGE_MODEL, i):
            i, at_block_start = i + len(MESSAGE_MODEL), True
            continue
        if text.startswith(THINK, i):                # a thinking block: never visible
            j = text.find(END, i)
            i = n if j == -1 else j + len(END)
            continue
        if text.startswith(END, i) or text.startswith(END_SAMPLING, i):
            i += len(END) if text.startswith(END, i) else len(END_SAMPLING)
            continue
        kind = next((m for m in _TEXT_KINDS if text.startswith(m, i)), None)
        if kind:
            j = i + len(kind)
            e = _block_end(text, j)
            out.append(text[j:e])
            i = e + len(END) if text.startswith(END, e) else e
            at_block_start = False
            continue
        # plain text up to the next marker: a function name (followed by <|content_invoke_tool_json|>) or text
        nxt = _next_marker(text, i)
        seg = text[i:nxt]
        if text.startswith(INVOKE, nxt):
            js = nxt + len(INVOKE)
            e = _block_end(text, js)
            calls.append({"name": seg.strip(), "payload": text[js:e],
                          "complete": text.startswith(END, e)})
            i = e + len(END) if text.startswith(END, e) else e
        elif at_block_start:
            i = nxt                                 # pending function name: hold
            continue
        else:
            out.append(seg)
            i = nxt
        at_block_start = False
    return "".join(out), calls


def _next_marker(text: str, i: int) -> int:
    pos = [text.find(m, i) for m in _MARKERS]
    pos = [p for p in pos if p != -1]
    return min(pos) if pos else len(text)


@ToolParserManager.register_module("inkling_mini")
class InklingMiniToolParser(ToolParser):
    # Inkling emits its own message and invocation markers even when a caller
    # requests a specific function. Route all three modes through this parser.
    # vLLM's default required/named path assumes constrained JSON generation.
    supports_required_and_named = False

    def __init__(self, tokenizer: "TokenizerLike", tools: "list[Tool] | None" = None):
        super().__init__(tokenizer, tools)
        self._buf = ""                               # generated text after the thinking block (this request)
        self._sent = 0                               # visible-text characters already streamed

    def adjust_request(self, request: "ChatCompletionRequest | ResponsesRequest"):
        request.skip_special_tokens = False
        return request

    def extract_tool_calls(self, model_output: str, request: "ChatCompletionRequest") -> ExtractedToolCallInformation:
        """Non-streaming. model_output = the text after the thinking block (markers intact)."""
        visible, calls = parse_blocks(model_output)
        if not calls:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=visible or None)
        tool_calls = []
        for c in calls:
            name = _payload_name(c["payload"]) or c["name"]
            args = _args_raw(c["payload"])
            try:
                args = json.dumps(json.loads(args), ensure_ascii=False) if args else "{}"
            except json.JSONDecodeError:
                pass                                 # cut off mid-call: hand over what there is
            tool_calls.append(ToolCall(type="function", function=FunctionCall(name=name or "", arguments=args)))
        return ExtractedToolCallInformation(tools_called=True, tool_calls=tool_calls, content=visible or None)

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: "Sequence[int]",
        current_token_ids: "Sequence[int]",
        delta_token_ids: "Sequence[int]",
        request: "ChatCompletionRequest | ResponsesRequest",
    ) -> DeltaMessage | None:
        """Re-parse the accumulated text each delta and emit what is new (Hermes-style: robust to delta boundaries)."""
        self._buf += delta_text
        visible, calls = parse_blocks(self._buf)
        deltas: list[DeltaToolCall] = []
        for i, c in enumerate(calls):
            name = _payload_name(c["payload"]) or c["name"]
            if i >= len(self.prev_tool_call_arr):
                if not name:
                    break
                self.prev_tool_call_arr.append({"name": name})
                self.streamed_args_for_tool.append("")
                deltas.append(DeltaToolCall(index=i, type="function", id=make_tool_call_id(),
                                            function=DeltaFunctionCall(name=name).model_dump(exclude_none=True)))
            diff = _args_raw(c["payload"])[len(self.streamed_args_for_tool[i]):]
            if diff:
                self.streamed_args_for_tool[i] += diff
                deltas.append(DeltaToolCall(index=i, function=DeltaFunctionCall(arguments=diff).model_dump(exclude_none=True)))
        content = visible[self._sent:]
        self._sent = len(visible)
        if content or deltas:
            return DeltaMessage(content=content or None, tool_calls=deltas)
        return None
