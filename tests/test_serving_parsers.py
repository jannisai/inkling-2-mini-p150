"""Run in the pinned vLLM Python environment with no accelerator."""
import asyncio
import json
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

from starlette.requests import Request
from starlette.responses import StreamingResponse
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.serve.utils.api_utils import with_cancellation
from vllm.parser import ParserManager
from vllm.utils.import_utils import import_from_path

from models.demos.inkling.tt.serving_context import InklingParserMiddleware, current_request

root=Path("/home/container_app_user/tt-metal/models/demos/inkling/tt")
sp=import_from_path("serving_parsers",str(root/"serving_parsers.py"))
VOCAB={v:i for i,v in enumerate((sp.MESSAGE_MODEL,sp.THINK,sp.TEXT,sp.END,sp.INVOKE,sp.END_SAMPLING,"<|content_xml|>"))}
PROMPT=[6,37,3,0]  # Same declaration and closed prior turn for both requests.
TOOL={"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}


class Tok:
    def get_vocab(self):
        return VOCAB


def request(choice,tools=True):
    return ChatCompletionRequest(model="inkling",messages=[{"role":"user","content":"weather?"}],
                                 tools=[TOOL] if tools else None,tool_choice=choice,stream=True)


class ParserTests(TestCase):
    def test_prefilled_header_keeps_chat_parser_active(self):
        parser = sp.InklingMiniReasoningParser(Tok())
        self.assertFalse(parser.is_reasoning_end([16, 3, 0, 1, 3, 0, 2]))
        self.assertTrue(parser.is_reasoning_end([0, 1, 42, 3]))
        self.assertFalse(parser.is_reasoning_end_streaming([42, 3], [3]))

    def test_full_and_partial_blocks(self):
        text=f"{sp.MESSAGE_MODEL}{sp.THINK}Think.{sp.END}{sp.MESSAGE_MODEL}{sp.TEXT}The sky is blue.{sp.END}"
        tool=(f"{sp.MESSAGE_MODEL}get_weather{sp.INVOKE}"+'{"name":"get_weather","args":{"city":"Fra"}}'+sp.END)
        visible,calls=sp.parse_blocks(text+tool)
        self.assertEqual(visible,"The sky is blue.")
        self.assertEqual(sp._payload_name(calls[0]["payload"]),"get_weather")
        self.assertEqual(json.loads(sp._args_raw(calls[0]["payload"])),{"city":"Fra"})
        self.assertEqual(sp.parse_blocks(sp.MESSAGE_MODEL+"get_wea"),("",[]))
        self.assertEqual(sp.parse_blocks("The sky"),("The sky",[]))
        obj=sp.InklingMiniToolParser(Tok()).extract_tool_calls(tool,request("auto"))
        self.assertTrue(obj.tools_called)
        self.assertEqual(json.loads(obj.tool_calls[0].function.arguments),{"city":"Fra"})
        rp=sp.InklingMiniReasoningParser(Tok())
        self.assertEqual(rp.extract_reasoning(text,request("none")),("Think.","The sky is blue."))

    def test_forced_invocations(self):
        composed = ParserManager.get_parser(tool_parser_name="inkling_mini", reasoning_parser_name="inkling_mini",
                                             enable_auto_tools=True)
        seq = [(sp.MESSAGE_MODEL, [0]), (sp.THINK+"Think.", [1, 10]), (sp.END, [3]),
               (sp.MESSAGE_MODEL, [0]), ("get_weather", [11]), (sp.INVOKE, [4]),
               ('{"name":"get_weather","args":{"city":"Ber', [12]), ('lin"}}', [13]), (sp.END, [3])]
        for mode in ("required", {"type":"function","function":{"name":"get_weather"}}):
            with self.subTest(mode=mode):
                req = request(mode)
                parser = composed(Tok(), req.tools)
                parser.adjust_request(req)
                _, content, calls = parser.parse("".join(t for t, _ in seq), req, enable_auto_tools=True)
                self.assertFalse(content)
                self.assertEqual([c.name for c in calls], ["get_weather"])
                self.assertEqual(json.loads(calls[0].arguments), {"city":"Berlin"})
                parser = composed(Tok(), req.tools)
                parser.adjust_request(req)
                parts = []
                for i, (text, ids) in enumerate(seq):
                    msg = parser.parse_delta(delta_text=text, delta_token_ids=ids, request=req,
                                             prompt_token_ids=PROMPT, finished=i==len(seq)-1)
                    if msg:
                        self.assertFalse(msg.content)
                        parts.extend(t.function for t in msg.tool_calls or [])
                self.assertEqual([f.name for f in parts if f.name], ["get_weather"])
                self.assertEqual(json.loads("".join(f.arguments or "" for f in parts)), {"city":"Berlin"})

    def test_json_mtp_rejection_before_stream(self):
        req = ChatCompletionRequest(model="inkling", messages=[{"role":"user", "content":"JSON"}],
                                    response_format={"type":"json_object"}, stream=True)
        parser = sp.InklingMiniReasoningParser(Tok())
        with patch.dict("os.environ", INKLING_PACKED_MTP="1"):
            with self.assertRaisesRegex(ValueError, "Structured outputs"):
                parser.adjust_request(req)
            parser.adjust_request(request("auto"))
        with patch.dict("os.environ", INKLING_PACKED_MTP="0"):
            parser.adjust_request(req)

    def test_incremental_tool_arguments(self):
        obj=sp.InklingMiniToolParser(Tok())
        req=request("auto")
        chunks=[sp.MESSAGE_MODEL+"get","_weather"+sp.INVOKE+'{"name":','"get_weather","args":{"city":"Fra','nkfurt"}}'+sp.END]
        names,arguments=[],[]
        for chunk in chunks:
            msg=obj.extract_tool_calls_streaming("","",chunk,[],[],[],req)
            for t in (msg.tool_calls if msg else []):
                self.assertEqual(t.index,0)
                if t.function.name:names.append(t.function.name)
                if t.function.arguments:arguments.append(t.function.arguments)
        self.assertEqual(names,["get_weather"])
        self.assertEqual(json.loads("".join(arguments)),{"city":"Frankfurt"})

    def test_interleaved_http_streams(self):
        for spec_version in ("2.3","2.4"):
            for first in ("auto","none"):
                for same_generation in (False,True):
                    with self.subTest(spec_version=spec_version,first_adjusted=first,same_generation=same_generation):
                        asyncio.run(self.exercise(spec_version,first,same_generation))

    async def exercise(self,version,first,same_generation):
        composed=ParserManager.get_parser(tool_parser_name="inkling_mini",reasoning_parser_name="inkling_mini",
                                          enable_auto_tools=True)
        ready={c:asyncio.Event() for c in ("auto","none")}
        first_frame={c:asyncio.Event() for c in ready}
        tasks={}
        handoffs={}
        sent={c:[] for c in ready}
        async def app(scope,receive,send):
            mode=scope["path"].strip("/")
            other="none" if mode=="auto" else "auto"
            req=request(mode)
            raw=Request(scope,receive)
            @with_cancellation
            async def render(req,raw_request):
                tasks[mode,"render"]=asyncio.current_task()
                if mode!=first:
                    await ready[first].wait()
                composed(Tok(),req.tools).adjust_request(req)
                self.assertFalse(req.skip_special_tokens)
                ready[mode].set()
                await ready[other].wait()
                async def stream():
                    tasks[mode,"stream"]=asyncio.current_task()
                    obj=composed(Tok(),req.tools)
                    seq=[(sp.MESSAGE_MODEL,[0]),(sp.THINK+"Think.",[1,10]),(sp.END,[3]),(sp.MESSAGE_MODEL,[0])]
                    if mode=="auto" or same_generation:
                        seq.extend([("get_weather",[11]),(sp.INVOKE,[4]),('{"name":"get_weather","args":{"city":"LA"}}',[12])])
                    else:
                        seq.append((sp.TEXT+"Plain answer.",[2,13]))
                    seq.append((sp.END,[3]))
                    for i,(text,ids) in enumerate(seq):
                        msg=obj.parse_delta(delta_text=text,delta_token_ids=ids,request=req,prompt_token_ids=PROMPT,
                                            finished=i==len(seq)-1)
                        if i==0:
                            handoffs[mode]=obj.reasoning_parser._hand_over
                            first_frame[mode].set()
                            await first_frame[other].wait()
                        if msg:
                            yield json.dumps(msg.model_dump(exclude_none=True))+"\n"
                        await asyncio.sleep(0)
                return StreamingResponse(stream())
            response=await render(req,raw)
            await response(scope,receive,send)
        middleware=InklingParserMiddleware(app)
        async def run(mode):
            scope={"type":"http","path":"/"+mode,"asgi":{"version":"3.0","spec_version":version},"headers":[]}
            async def receive():
                await asyncio.Event().wait()
            async def send(event):
                if event.get("body"):
                    sent[mode].append(json.loads(event["body"]))
            await middleware(scope,receive,send)
            self.assertIsNone(current_request.get())
        await asyncio.wait_for(asyncio.gather(*(run(c) for c in ("auto","none"))),20)
        self.assertEqual(handoffs,{"auto":True,"none":False})
        for mode in sent:
            self.assertIsNot(tasks[mode,"render"],tasks[mode,"stream"])
            self.assertEqual("".join(m.get("reasoning","") for m in sent[mode]),"Think.")
        expected_none=('get_weather{"name":"get_weather","args":{"city":"LA"}}' if same_generation else "Plain answer.")
        self.assertEqual("".join(m.get("content","") for m in sent["none"]),expected_none)
        self.assertFalse(any(m.get("tool_calls") for m in sent["none"]))
        self.assertFalse(any(m.get("content") for m in sent["auto"]))
        calls=[t["function"] for m in sent["auto"] for t in m.get("tool_calls",[])]
        self.assertEqual([t["name"] for t in calls if t.get("name")],["get_weather"])
        self.assertEqual(json.loads("".join(t.get("arguments","") for t in calls)),{"city":"LA"})


if __name__=="__main__":
    main()
