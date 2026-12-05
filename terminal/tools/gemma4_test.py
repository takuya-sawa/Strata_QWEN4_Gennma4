import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

from gemma4_server import Engine, Stats, chat_events, make_handler
from strata_tokenizer import BYTE_TO_UNICODE, Tokenizer


def gemma_tokenizer():
    tokens = ["<bos>", "\u2581", "a", "b", "ab", "\u2581ab", "\n", "\n\n"]
    tokens += ["<0x%02X>" % b for b in range(256)]
    return Tokenizer(tokens, ["a b", "\u2581 ab"], [3] + [1] * 7 + [6] * 256, pre="gemma4")


class GemmaTokenizerTest(unittest.TestCase):
    def test_unicode_spaces_newlines_and_specials(self):
        tok = gemma_tokenizer()
        text = "<bos> ab\n\n\u65e5\u672c\u8a9e \U0001f600"
        ids = tok.encode(text, parse_special=True)
        self.assertEqual(ids[:3], [0, tok.ids["\u2581ab"], tok.ids["\n\n"]])
        self.assertEqual(tok.decode(ids), text)
        self.assertEqual(tok.encode(text, parse_special=True), ids)

    def test_missing_fallback_is_an_error(self):
        tok = Tokenizer(["a"], [], [1], pre="gemma4")
        with self.assertRaisesRegex(KeyError, "missing byte-fallback"):
            tok.encode("\u65e5")

    def test_qwen_byte_alphabet_is_unchanged(self):
        tok = Tokenizer([BYTE_TO_UNICODE[b] for b in range(256)], [], [1] * 256)
        text = "hello \u65e5\u672c\u8a9e\n"
        self.assertEqual(tok.encode(text), list(text.encode("utf-8")))
        self.assertEqual(tok.decode(tok.encode(text)), text)


class FakeProcess:
    def __init__(self, output):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(output)

    def poll(self):
        return 0


class GemmaWindowsServerTest(unittest.TestCase):
    def engine(self, output):
        engine = Engine.__new__(Engine)
        engine.proc = FakeProcess(output)
        engine.lock = threading.Lock()
        return engine

    def test_engine_errors_are_not_successful_completions(self):
        for output in ("ERR bad request\n", "DONE 0 1 0 0 error\n", ""):
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                list(self.engine(output).generate([2], 1, {}))

    def test_engine_reads_token_and_done(self):
        self.assertEqual(list(self.engine("T 42\nDONE 1 1 0 0 stop\n").generate([2], 1, {})), [42])

    def test_monitor_works_without_unix_load_average(self):
        with patch("gemma4_server.os", SimpleNamespace(name="nt")):
            with patch("gemma4_server.available_memory_mib", return_value=123.5), patch("gemma4_server.gpu_info", return_value=None):
                stats = Stats(4096).snapshot()
        self.assertEqual(stats["load"], [])
        self.assertEqual(stats["mem_available_mib"], 123.5)

    def test_windows_client_disconnect_does_not_send_a_second_response(self):
        stats = Stats(100000)
        handler_type = make_handler(FakeChatEngine(["unused"]), FakeTokenizer(), FakeTemplate(), (0,), "test", stats, None)
        handler = handler_type.__new__(handler_type)
        payload = json.dumps({"messages": [{"role": "user", "content": "hello"}], "stream": True}).encode()
        handler.path = "/v1/chat/completions"
        handler.headers = {"Content-Length": str(len(payload))}
        handler.rfile = io.BytesIO(payload)
        handler.send_response = lambda *args: None
        handler.send_header = lambda *args: None

        def disconnected():
            raise ConnectionAbortedError(10053, "client navigated away")

        handler.end_headers = disconnected
        handler.do_POST()
        self.assertEqual(stats.history[0]["finish"], "disconnected")


TOOL_REPLY = '<|tool_call>call:source__lookup{query:<|"|>hello<|"|>}<tool_call|>'
TOOL = {"type": "function", "function": {"name": "source__lookup", "description": "Look up text",
                                       "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}


class FakeTokenizer:
    def encode(self, text, parse_special=False):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


class FakeTemplate:
    def __init__(self):
        self.messages = []

    def render(self, messages, tools, enable_thinking=False):
        self.messages.append(json.loads(json.dumps(messages)))
        self.thinking = enable_thinking
        return json.dumps(messages)


class FakeChatEngine:
    max_context = 100000

    def __init__(self, replies):
        self.lock = threading.Lock()
        self.replies = list(replies)

    def generate(self, ids, max_new, sampling, prompt_file=None):
        self.sampling = sampling
        self.max_new = max_new
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        yield from map(ord, reply)
        yield 0


class FakeHub:
    def __init__(self, rounds=2):
        self.settings = {"max_rounds": rounds, "start_timeout_s": 0}
        self.calls = []

    def wait(self, timeout):
        pass

    def routes(self):
        return {"source__lookup": None}

    def template_tools(self, exclude=()):
        return [] if "source__lookup" in exclude else [TOOL["function"]]

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        return {"ok": True, "text": "FOUND", "ms": 0}


class GemmaMcpTest(unittest.TestCase):
    def test_thinking_continued_after_a_tool_stays_out_of_the_answer(self):
        class OpenAfterTool(FakeTemplate):
            def render(self, messages, tools, enable_thinking=False):
                text = super().render(messages, tools, enable_thinking)
                return text + ("<|channel>thought\n" if enable_thinking and messages[-1]["role"] == "tool" else "")

        events = list(chat_events(FakeChatEngine([TOOL_REPLY, "Counted 12.<channel|>Twelve"]), FakeTokenizer(),
                                  OpenAfterTool(), (0,), {"messages": [{"role": "user", "content": "hi"}],
                                                          "reasoning_effort": "high"}, Stats(100000), hub=FakeHub()))
        self.assertEqual("".join(e["delta"].get("content", "") for e in events if "delta" in e), "Twelve")
        self.assertEqual("".join(e["delta"].get("reasoning_content", "") for e in events if "delta" in e), "Counted 12.")

    def test_reasoning_effort_streams_thinking_apart_from_the_answer(self):
        reply = "<|channel>thought\nLet me think.<channel|>Done"
        for req, thinking in (({"reasoning_effort": "high"}, True), ({"reasoning_effort": "none"}, False), ({}, False),
                              ({"chat_template_kwargs": {"enable_thinking": True}}, True)):
            with self.subTest(req=req):
                template = FakeTemplate()
                events = list(chat_events(FakeChatEngine([reply]), FakeTokenizer(), template, (0,),
                                          {"messages": [{"role": "user", "content": "hi"}], **req}, Stats(100000)))
                self.assertEqual(template.thinking, thinking)
                self.assertEqual("".join(e["delta"].get("content", "") for e in events), "Done")
                self.assertEqual("".join(e["delta"].get("reasoning_content", "") for e in events),
                                 "Let me think." if thinking else "")
        with self.assertRaisesRegex(ValueError, "unknown reasoning effort"):
            list(chat_events(FakeChatEngine(["x"]), FakeTokenizer(), FakeTemplate(), (0,),
                             {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "loud"}, Stats(100000)))

    def test_strata_web_app_tool_events_and_metrics(self):
        hub, stats = FakeHub(), Stats(100000)
        events = list(chat_events(FakeChatEngine([TOOL_REPLY, "Done"]), FakeTokenizer(), FakeTemplate(), (0,),
                                  {"messages": [{"role": "user", "content": "hi"}], "stream": True, "strata_mcp": True},
                                  stats, hub=hub))
        mcp = [e["mcp"] for e in events if "mcp" in e]
        self.assertEqual([m["event"] for m in mcp], ["call", "result"])
        self.assertEqual(mcp[0]["id"], mcp[1]["id"])
        self.assertEqual((mcp[0]["name"], mcp[0]["arguments"], mcp[0]["round"]), ("source__lookup", {"query": "hello"}, 1))
        self.assertEqual((mcp[1]["ok"], mcp[1]["text"]), (True, "FOUND"))
        m = stats.metrics("test")
        self.assertEqual(m["live"]["state"], "idle")
        self.assertEqual(m["totals"]["requests"], 1)
        self.assertEqual(m["requests"][0]["finish"], "stop")
        self.assertEqual(m["requests"][0]["output_tokens"], len(TOOL_REPLY) + len("Done") + 2)

    def test_strata_web_app_is_served_with_its_files(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
            FakeChatEngine([]), FakeTokenizer(), FakeTemplate(), (0,), "test", Stats(4096), None, FakeHub()))
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            for path, kind in (("/", "text/html"), ("/web/app.js", "text/javascript"), ("/web/locales/ja.json", "application/json"),
                               ("/simple", "text/html"), ("/metrics", "application/json")):
                with self.subTest(path=path), urllib.request.urlopen(base + path, timeout=5) as r:
                    self.assertTrue(r.headers["Content-Type"].startswith(kind))
            with urllib.request.urlopen(base + "/", timeout=5) as r:
                self.assertIn(b"web/app.js", r.read())
            health = json.load(urllib.request.urlopen(base + "/health", timeout=5))
            self.assertEqual((health["status"], health["model"], health["max_context"]), ("ok", "test", 100000))
            for bad in ("/web/../server.py", "/web/missing.js", "/fonts/x.ttf"):
                with self.subTest(bad=bad), self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(base + bad, timeout=5)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_top_k_defaults_to_gemma_value_but_explicit_zero_is_kept(self):
        for req, expected in (({}, 64), ({"top_k": 0}, 0), ({"top_k": 5}, 5)):
            with self.subTest(req=req):
                engine = FakeChatEngine(["Done"])
                list(chat_events(engine, FakeTokenizer(), FakeTemplate(), (0,),
                                 {"messages": [{"role": "user", "content": "hello"}], **req}, Stats(100000)))
                self.assertEqual(engine.sampling["top_k"], expected)

    def test_without_max_tokens_the_reply_may_fill_the_context(self):
        for req, expected in (({}, None), ({"max_tokens": 7}, 7)):
            with self.subTest(req=req):
                engine = FakeChatEngine(["Done"])
                list(chat_events(engine, FakeTokenizer(), FakeTemplate(), (0,),
                                 {"messages": [{"role": "user", "content": "hello"}], **req}, Stats(100000)))
                prompt = len(json.dumps([{"role": "user", "content": "hello"}]))
                self.assertEqual(engine.max_new, expected or engine.max_context - prompt)
    def test_progress_reports_tool_lifecycle_without_arguments_or_results(self):
        hub = FakeHub()
        stats = Stats(100000)
        events = chat_events(FakeChatEngine([TOOL_REPLY, "Done"]), FakeTokenizer(), FakeTemplate(), (0,),
                             {"messages": [{"role": "user", "content": "hello"}], "stream": True,
                              "strata_progress": True}, stats, hub=hub)
        with patch.object(hub, "wait", wraps=hub.wait) as wait:
            first = next(events)
            self.assertEqual(first["progress"]["phase"], "preparing_tools")
            wait.assert_not_called()
            progress = [first["progress"]]
            output = ""
            for event in events:
                output += event.get("delta", {}).get("content", "")
                if "progress" not in event:
                    continue
                p = event["progress"]
                progress.append(p)
                if p["phase"] == "tool_start":
                    self.assertEqual(hub.calls, [])
                elif p["phase"] == "tool_end":
                    self.assertEqual(hub.calls, [("source__lookup", {"query": "hello"})])
        self.assertEqual(output, "Done")
        self.assertEqual([p["phase"] for p in progress],
                         ["preparing_tools", "queued", "prompt", "generating", "tool_start", "tool_end",
                          "prompt", "generating"])
        start, end = [p for p in progress if p["phase"].startswith("tool_")]
        self.assertEqual(start["call_id"], end["call_id"])
        self.assertEqual(end["name"], "source__lookup")
        self.assertTrue(end["ok"])
        self.assertGreater(progress[2]["prompt_tokens"], 0)
        self.assertNotIn("hello", json.dumps(progress))
        self.assertNotIn("FOUND", json.dumps(progress))
        self.assertEqual(stats.history[0]["finish"], "stop")

    def test_failed_tool_is_reported_before_the_model_continues(self):
        hub, template = FakeHub(), FakeTemplate()
        with patch.object(hub, "call", return_value={"ok": False, "text": "PRIVATE ERROR DETAIL", "ms": 17}):
            events = list(chat_events(FakeChatEngine([TOOL_REPLY, "Failed lookup"]), FakeTokenizer(), template, (0,),
                                      {"messages": [{"role": "user", "content": "hello"}], "stream": True,
                                       "strata_progress": True}, Stats(100000), hub=hub))
        end = next(e["progress"] for e in events if e.get("progress", {}).get("phase") == "tool_end")
        self.assertFalse(end["ok"])
        self.assertEqual(end["ms"], 17)
        self.assertNotIn("PRIVATE", json.dumps(end))
        self.assertEqual(template.messages[1][-1]["content"], "PRIVATE ERROR DETAIL")
        self.assertEqual(events[-1]["finish_reason"], "stop")

    def test_queue_progress_precedes_waiting_for_the_engine(self):
        engine, stats = FakeChatEngine(["unused"]), Stats(100000)
        with patch.object(engine, "lock") as lock:
            lock.__enter__.side_effect = AssertionError("engine lock acquired before queue progress")
            events = chat_events(engine, FakeTokenizer(), FakeTemplate(), (0,),
                                 {"messages": [{"role": "user", "content": "hello"}], "stream": True,
                                  "strata_progress": True}, stats)
            self.assertEqual(next(events)["progress"]["phase"], "queued")
            events.close()
            lock.__enter__.assert_not_called()
        self.assertEqual(stats.waiting, 0)

    def test_thinking_progress_does_not_expose_channel_text(self):
        events = list(chat_events(FakeChatEngine(["<|channel>thought\nPRIVATE CHANNEL TEXT<channel|>Done"]),
                                  FakeTokenizer(), FakeTemplate(), (0,),
                                  {"messages": [{"role": "user", "content": "hello"}], "stream": True,
                                   "strata_progress": True}, Stats(100000)))
        self.assertIn("thinking", [e["progress"]["phase"] for e in events if "progress" in e])
        self.assertEqual("".join(e.get("delta", {}).get("content", "") for e in events), "Done")
        self.assertNotIn("PRIVATE", json.dumps(events))

    def test_internal_tool_result_reaches_next_model_turn(self):
        hub, template = FakeHub(), FakeTemplate()
        events = list(chat_events(FakeChatEngine([TOOL_REPLY, "Done"]), FakeTokenizer(), template, (0,),
                                  {"messages": [{"role": "user", "content": "look up hello"}]}, Stats(100000), hub=hub))
        self.assertEqual(hub.calls, [("source__lookup", {"query": "hello"})])
        self.assertEqual(template.messages[1][-1]["content"], "FOUND")
        self.assertEqual(template.messages[1][-1]["role"], "tool")
        self.assertEqual("".join(e["delta"].get("content", "") for e in events), "Done")
        self.assertEqual(events[-1]["finish_reason"], "stop")
        self.assertFalse(any("tool_calls" in e["delta"] for e in events))

    def test_client_tools_are_returned_without_internal_execution(self):
        hub = FakeHub()
        events = list(chat_events(FakeChatEngine([TOOL_REPLY]), FakeTokenizer(), FakeTemplate(), (0,),
                                  {"messages": [{"role": "user", "content": "hello"}], "tools": [TOOL]},
                                  Stats(100000), hub=hub))
        self.assertEqual(hub.calls, [])
        self.assertEqual(events[-1]["finish_reason"], "tool_calls")
        calls = next(e["delta"]["tool_calls"] for e in events if "tool_calls" in e["delta"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"query": "hello"})

    def test_tool_round_limit_is_explicit(self):
        hub = FakeHub(rounds=1)
        with self.assertRaisesRegex(RuntimeError, "MCP tool limit"):
            list(chat_events(FakeChatEngine([TOOL_REPLY, TOOL_REPLY]), FakeTokenizer(), FakeTemplate(), (0,),
                             {"messages": [{"role": "user", "content": "hello"}]}, Stats(100000), hub=hub))
        self.assertEqual(len(hub.calls), 1)

    def test_unknown_internal_tool_is_an_explicit_error(self):
        with self.assertRaisesRegex(RuntimeError, "unregistered MCP tool"):
            list(chat_events(FakeChatEngine([TOOL_REPLY.replace("source__lookup", "missing")]),
                             FakeTokenizer(), FakeTemplate(), (0,),
                             {"messages": [{"role": "user", "content": "hello"}]}, Stats(100000), hub=FakeHub()))

    def test_http_json_and_sse_responses(self):
        for stream, progress in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(stream=stream, progress=progress):
                server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
                    FakeChatEngine([TOOL_REPLY, "Done"]), FakeTokenizer(), FakeTemplate(), (0,), "test", Stats(100000),
                    None, FakeHub()))
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    payload = json.dumps({"messages": [{"role": "user", "content": "hello"}], "stream": stream,
                                          "strata_progress": progress}).encode()
                    request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                                                     data=payload, headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(request, timeout=5) as response:
                        body = response.read().decode()
                    if stream:
                        chunks = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
                        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "")
                                                 for c in chunks if c["choices"]), "Done")
                        phases = [c["strata_progress"]["phase"] for c in chunks if "strata_progress" in c]
                        if progress:
                            self.assertIn("tool_start", phases)
                            self.assertIn("tool_end", phases)
                        else:
                            self.assertEqual(phases, [])
                            self.assertTrue(all(c["choices"] for c in chunks))
                        self.assertIn("data: [DONE]", body)
                    else:
                        reply = json.loads(body)
                        self.assertEqual(reply["choices"][0]["message"]["content"], "Done")
                        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
                        self.assertNotIn("strata_progress", reply)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()


if __name__ == "__main__":
    unittest.main()
