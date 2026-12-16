"""chat_models against a pretend OpenRouter on localhost: no network, no credit. python -m unittest engine.test_chat_models"""
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from PIL import Image

import chat_models
import server

KEY = "sk-or-v1-secret"
GROK = {"id": "x-ai/grok-4.3", "label": "Grok 4.3"}
GOOD = {"reply": "ok", "action": "generate", "prompt": "a flower", "width": 1024, "height": 1024, "mood": "happy", "choices": [], "loras": []}


def said(answer, **choice):
    return {"choices": [{"message": {"content": answer if isinstance(answer, str) else json.dumps(answer)}, **choice}]}


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        s = self.server
        s.calls.append((dict(self.headers), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        time.sleep(s.delay)
        data = s.reply if isinstance(s.reply, bytes) else json.dumps(s.reply).encode()
        try:
            self.send_response(s.status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass  # the client gave up (the timeout test)

    def log_message(self, *a):
        pass


class OpenRouter(unittest.TestCase):
    def setUp(self):
        self.fake = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        self.fake.calls, self.fake.status, self.fake.reply, self.fake.delay = [], 200, said(GOOD), 0
        threading.Thread(target=self.fake.serve_forever, daemon=True).start()
        self.url = mock.patch.object(chat_models, "URL", f"http://127.0.0.1:{self.fake.server_port}/")
        self.url.start()

    def tearDown(self):
        self.url.stop()
        self.fake.shutdown()
        self.fake.server_close()

    def ask(self, key=KEY, pictures=()):
        return chat_models.ask_openrouter(GROK, key, "hello", list(pictures), "system", server.CHAT_SCHEMA)

    def problem(self, status=200, reply=None, key=KEY) -> str:
        self.fake.status, self.fake.reply = status, reply if reply is not None else {}
        with self.assertRaises(chat_models.ModelError) as e:
            self.ask(key)
        self.assertNotIn(KEY, str(e.exception))
        return str(e.exception)

    def test_one_call_with_key_schema_and_scaled_picture(self):
        with tempfile.TemporaryDirectory() as d:
            pic = Path(d) / "latest-1.png"
            Image.new("RGBA", (3000, 1500), "red").save(pic)
            self.assertEqual(self.ask(pictures=[pic]), GOOD)
        self.assertEqual(len(self.fake.calls), 1)
        headers, sent = self.fake.calls[0]
        self.assertEqual((headers["Authorization"], sent["model"]), ("Bearer " + KEY, "x-ai/grok-4.3"))
        fmt = sent["response_format"]["json_schema"]
        self.assertEqual((fmt["strict"], fmt["schema"]["additionalProperties"], sent["provider"]), (True, False, {"require_parameters": True}))
        self.assertNotIn("maxItems", json.dumps(fmt))
        self.assertIn("maxItems", json.dumps(server.CHAT_SCHEMA))  # Claude's schema is not touched
        name, image = sent["messages"][1]["content"][1:]
        self.assertEqual(name["text"], "latest-1.png:")
        self.assertTrue(image["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_a_missing_or_broken_key_sends_nothing(self):
        self.assertIn("needs your OpenRouter key", self.problem(key=None))
        self.assertIn("doesn't look like", self.problem(key=KEY + "\nX: y"))
        self.assertEqual(self.fake.calls, [])

    def test_each_error_has_its_own_message(self):
        err = lambda text, **meta: {"error": {"message": text, "metadata": meta}}
        cases = [(401, err("User not found"), "expired"),
                 (402, err("x", limit_source="openrouter_key_limit"), "spending limit"),
                 (403, err("Key limit exceeded"), "spending limit"),
                 (402, err("x", limit_source="openrouter_credits"), "too little credit"),
                 (402, err("x", limit_source="openrouter_in_flight_budget"), "settling"),
                 (403, err("flagged by moderation"), "flagged by moderation"),
                 (404, err("No endpoints"), "no provider"),
                 (429, err("slow down"), "too many requests"),
                 (502, b"<html>", "502"),
                 (200, err("the model broke"), "the model broke")]
        for status, reply, part in cases:
            with self.subTest(status=status, part=part):
                self.assertIn(part, self.problem(status, reply))
        self.assertEqual(len(self.fake.calls), len(cases))  # no retries: each call costs

    def test_a_key_in_the_error_text_is_blanked(self):
        self.assertIn("…", self.problem(500, {"error": {"message": f"bad {KEY}"}}))

    def test_an_answer_outside_the_schema_is_refused(self):
        for bad in ("no json", "[]", {**GOOD, "action": "dance"}, {**GOOD, "width": "big"}, {**GOOD, "width": True},
                    {**GOOD, "choices": [1]}, {**GOOD, "prompt": " "}, {k: v for k, v in GOOD.items() if k != "reply"}):
            with self.subTest(bad=bad):
                self.assertIn("can't use", self.problem(reply=said(bad)))
        self.assertIn("cut off", self.problem(reply=said(GOOD, finish_reason="length")))
        self.assertIn("not readable", self.problem(reply=b"oops"))

    def test_a_training_round_is_read_and_checked_all_the_way_down(self):
        import training
        item = {"prompt": "a castle", "character": "", "probe": "", "loras": [{"id": "x", "strength": 1}]}
        ask = lambda: chat_models.ask_openrouter(GROK, KEY, "hello", [], "system", training.BRAIN_SCHEMA, max_tokens=training.WRITER_TOKENS)
        self.fake.reply = said({"prompts": [item], "note": ""})
        self.assertEqual(ask()["prompts"], [item])
        sent = self.fake.calls[-1][1]
        rows = sent["response_format"]["json_schema"]["schema"]["properties"]["prompts"]["items"]
        self.assertEqual((sent["max_tokens"], rows["additionalProperties"], rows["properties"]["loras"]["items"]["additionalProperties"]),
                         (training.WRITER_TOKENS, False, False))
        for bad in ({**item, "loras": [{"id": "x", "strength": "big"}]}, {**item, "loras": ["x"]}, {"prompt": "a castle"}, "a castle"):
            with self.subTest(bad=bad), self.assertRaises(chat_models.ModelError):
                self.fake.reply = said({"prompts": [bad], "note": ""})
                ask()

    def test_a_refusal_is_shown_in_the_models_own_words(self):
        self.assertIn("I can't help with that", self.problem(reply=said("I can't help with that.")))
        self.assertIn("declined: not this", self.problem(reply={"choices": [{"message": {"content": None, "refusal": "not this"}}]}))
        self.assertIn("content filter", self.problem(reply=said("", finish_reason="content_filter")))
        self.assertIn("wrote nothing", self.problem(reply=said("")))

    def test_a_fenced_answer_is_read(self):
        self.fake.reply = said("```json\n" + json.dumps(GOOD) + "\n```")
        self.assertEqual(self.ask(), GOOD)

    def test_timeout_and_unreachable(self):
        self.fake.delay = 1
        with mock.patch.object(chat_models, "TIMEOUT", .2):
            self.assertIn("too long", self.problem())
        with mock.patch.object(chat_models, "URL", "http://127.0.0.1:9/"):
            self.assertIn("can't be reached", self.problem())


if __name__ == "__main__":
    unittest.main()
