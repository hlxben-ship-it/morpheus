"""Dreamforge (Glia seeds dreamforge_wsl_rework, dreamforge_muse) without the GPU: the jobs it hands the WSL worker (Muse,
Qwen edit with its built-in Lightning, no LoRA choice) and the chat / refine / Again / edit routes with the engine and Claude
replaced. python -m unittest engine.test_dreamforge"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import chat_models
import dreamforge
import image_models as im
import lora_library
import server
import studio_models


class Fixture(unittest.TestCase):
    """A temp output folder and a temp library: Qwen's Lightning plus a Krea 2 LoRA that must never reach a job."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        lib = self.tmp / "lib"
        for fam, name in (("qwen_edit", "fast"), ("krea2", "look")):
            (lib / fam).mkdir(parents=True)
            (lib / fam / f"{name}.safetensors").write_bytes(b"x")
        self.lightning = lib / "qwen_edit" / "fast.safetensors"
        entries = [{"id": "qwen_lightning_4step", "name": "Lightning", "family": "qwen_edit", "file": "fast.safetensors"},
                   {"id": "look", "name": "Look", "family": "krea2", "file": "look.safetensors"}]
        self.patches = [mock.patch.object(lora_library, "DIR", lib),
                        mock.patch.object(lora_library, "entries", lambda: entries),
                        mock.patch.object(dreamforge.morpheus, "OUTPUT", self.tmp / "output"),
                        mock.patch.object(server, "CHAT_DIR", self.tmp / "chat"),
                        mock.patch.object(server, "host", lambda: None),
                        mock.patch.object(server.morpheus, "stop_comfy", lambda: None),
                        mock.patch.object(server.engine_wsl, "wait_for_ram", lambda stopped: None)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def handler(self, seen):
        def engine_job(job, work, total, engine="wsl10"):
            seen.append(work)
            f = self.tmp / f"img_{len(seen)}.png"
            Image.new("RGB", (64, 48), "red").save(f)
            return {"files": [str(f)], "seeds": [work["params"]["seed"]], "seconds": 3.5}
        h = server.Handler.__new__(server.Handler)
        h.engine_job = engine_job
        return h

    def source(self):
        out = self.tmp / "output"
        out.mkdir(exist_ok=True)
        Image.new("RGB", (800, 600), "blue").save(out / "src.png")
        return out / "src.png"


class Config(Fixture):
    def test_the_models_are_muse_and_qwen(self):
        cfg = dreamforge.config()
        self.assertEqual((cfg["generate"], cfg["edit"]), ("muse_krea2", "qwen_edit_2511"))
        self.assertNotIn("loras", cfg)

    def test_unknown_model_is_refused(self):
        bad = self.tmp / "dreamforge.json"
        bad.write_text(json.dumps({"generate": "nope", "edit": "qwen_edit_2511"}), encoding="utf-8")
        with mock.patch.object(dreamforge, "FILE", bad), self.assertRaises(ValueError):
            dreamforge.config()


class Sizes(Fixture):
    def test_a_muse_size_stays(self):
        for wh in dreamforge.sizes():
            self.assertEqual(dreamforge.fit_size(*wh), wh)

    def test_every_old_z_image_size_keeps_its_shape(self):
        self.assertEqual(dreamforge.fit_size(832, 1216), (1024, 1536))
        self.assertEqual(dreamforge.fit_size(1216, 832), (1536, 1024))
        self.assertEqual(dreamforge.fit_size(1000, 1000), (1024, 1024))

    def test_no_usable_wish_is_the_default(self):
        for wish in ((0, 0), (None, None), (-5, 800), ("a", "b")):
            self.assertEqual(dreamforge.fit_size(*wish), (1024, 1024))


class Routes(Fixture):
    def test_render_is_a_muse_job_without_loras(self):
        seen = []
        meta = self.handler(seen).render({"prompt": "a flower", "width": 1024, "height": 1536, "loras": ["look"]}, False, {})
        self.assertEqual((seen[0]["family"], seen[0]["count"]), ("krea2", 1))
        p = seen[0]["params"]
        self.assertEqual((p["width"], p["height"], p["steps"], p["cfg"]), (1024, 1536, 12, 1))
        self.assertEqual((p["checkpoint"], p["negative"], p["loras"]), ("muse_v4_q4_0.gguf", "", []))
        self.assertEqual(meta["model"], "muse-krea2")
        self.assertNotIn("lora_names", meta)
        self.assertTrue((self.tmp / "output" / meta["raw"]).is_file())
        self.assertTrue((self.tmp / "output" / meta["raw"].replace("_raw.png", ".json")).is_file())

    def test_ghost_render_writes_nothing(self):
        seen = []
        with mock.patch.object(server, "ghost_keep", lambda m: {**m, "kept": True}):
            meta = self.handler(seen).render({"prompt": "a flower"}, True, {})
        self.assertTrue(meta["kept"])
        self.assertFalse((self.tmp / "output").exists())

    def test_again_on_an_old_z_image_picture_is_muse_without_its_loras(self):
        seen = []
        self.handler(seen).generate({"prompt": "a flower", "width": 1216, "height": 832, "loras": ["look"], "seed": 7,
                                     "model": "z-image-turbo"})
        p = seen[0]["params"]
        self.assertEqual((seen[0]["family"], p["prompt"], p["seed"], p["loras"]), ("krea2", "a flower", 7, []))
        self.assertEqual((p["width"], p["height"]), (1536, 1024))

    def test_edit_is_a_qwen_job_with_only_its_lightning(self):
        seen, src = [], self.source()
        meta = self.handler(seen).edit({"prompt": "make it night", "source": "src.png", "loras": ["look"]})
        p = seen[0]["params"]
        self.assertEqual((seen[0]["family"], p["steps"], p["images"]), ("qwen_edit", 4, [str(src.resolve())]))
        self.assertEqual([(Path(l["path"]).name, l["strength"]) for l in p["loras"]], [("fast.safetensors", 1.0)])
        self.assertEqual((meta["model"], meta["source"]), ("qwen-image-edit-2511", "src.png"))
        self.assertNotIn("lora_names", meta)

    def test_edit_without_the_lightning_file_stops_before_the_engine(self):
        seen = []
        self.source()
        self.lightning.unlink()
        with self.assertRaisesRegex(ValueError, "Lightning|lightning"):
            self.handler(seen).edit({"prompt": "make it night", "source": "src.png"})
        self.assertEqual(seen, [])


class Chat(Fixture):
    def say(self, h, message, answer, **req):
        answer = {"reply": "ok", "prompt": "", "width": 0, "height": 0, "mood": "happy", "choices": [], **answer}
        with mock.patch.object(server, "ask_claude", lambda *a, **k: (answer, "s1")):
            return h.chat({"message": message, **req})

    def test_a_wish_gives_one_muse_picture(self):
        seen = []
        r = self.say(self.handler(seen), "bau mir eine Blume", {"action": "generate", "prompt": "a flower", "width": 1024, "height": 1024})
        self.assertEqual([w["family"] for w in seen], ["krea2"])
        self.assertEqual((seen[0]["params"]["steps"], seen[0]["params"]["cfg"], seen[0]["params"]["loras"]), (12, 1, []))
        self.assertEqual(r["image"]["model"], "muse-krea2")

    def agent_look(self, on=True):
        """The Krea 2 'look' entry as a Style LoRA, switched on or off for the agent (seed lora_library_order)."""
        entries = [{"id": "qwen_lightning_4step", "name": "Lightning", "family": "qwen_edit", "file": "fast.safetensors"},
                   {"id": "look", "name": "Look", "family": "krea2", "file": "look.safetensors", "category": "style", "agent": on,
                    "keywords": "watercolour", "when": "a painted watercolour picture", "strength_min": 0.6, "strength_max": 1.0}]
        return mock.patch.object(lora_library, "entries", lambda: entries)

    def test_the_agent_may_use_a_library_lora_and_it_is_clamped(self):
        seen, asked = [], []
        h = self.handler(seen)
        answer = {"reply": "ok", "prompt": "a watercolour flower", "width": 1024, "height": 1024, "mood": "happy", "choices": [],
                  "action": "generate", "loras": ["look:5", "ghost:1"]}
        with self.agent_look(), mock.patch.object(server, "ask_claude", lambda *a, **k: (asked.append(a[0]) or answer, "s1")):
            r = h.chat({"message": "paint me a watercolour flower"})
        self.assertIn("id=look | Style | Look | trigger words: watercolour", asked[0])          # offered with its trigger and "when"
        self.assertEqual(seen[0]["params"]["loras"], [{"path": str((self.tmp / "lib" / "krea2" / "look.safetensors").resolve()), "strength": 1.0}])
        self.assertEqual([(x["id"], x["strength"]) for x in r["image"]["loras"]], [("look", 1.0)])  # 5 clamped to its max; "ghost" dropped

    def test_a_lora_switched_off_is_neither_offered_nor_used(self):
        seen, asked = [], []
        answer = {"reply": "ok", "prompt": "a watercolour flower", "width": 1024, "height": 1024, "mood": "happy", "choices": [],
                  "action": "generate", "loras": ["look:0.8"]}
        with self.agent_look(False), mock.patch.object(server, "ask_claude", lambda *a, **k: (asked.append(a[0]) or answer, "s1")):
            r = self.handler(seen).chat({"message": "paint me a watercolour flower"})
        self.assertNotIn("id=look", asked[0])
        self.assertEqual(seen[0]["params"]["loras"], [])
        self.assertNotIn("loras", r["image"])

    def test_choices_two_rows_plain_then_flame_then_rainbow(self):
        import server
        def row(kind, tag):
            return [{"label": f"{tag}{i}", "text": "t", "kind": kind, "hot": i == 1, "wild": i == 2} for i in range(5)]
        for _ in range(20):
            out = server.normalize_choices(row("fresh", "n") + row("standard", "a"))
            self.assertEqual([c["kind"] for c in out], ["standard"] * 5 + ["fresh"] * 5)
            self.assertEqual([(c["hot"], c["wild"]) for c in out], ([(False, False)] * 3 + [(True, False), (False, True)]) * 2)
        old = server.normalize_choices(["Plain", {"label": "X", "kind": "spice"}, {"label": ""}])
        self.assertEqual([(c["label"], c["text"], c["hot"], c["wild"]) for c in old], [("Plain", "Plain", False, False), ("X", "X", True, False)])
        self.assertEqual(server.normalize_choices(None), [])

    def test_an_edit_wish_asks_first_then_edits_the_latest_picture(self):
        seen, src = [], self.source()
        h, last = self.handler(seen), {"image": "src.png"}
        r = self.say(h, "make it night", {"action": "edit", "prompt": "make it night"}, last=last)
        self.assertEqual(([c["label"] for c in r["choices"]], seen), ([h.REPROMPT_PILL, h.EDIT_PILL], []))
        r = self.say(h, h.EDIT_PILL, {"action": "edit", "prompt": "make it night"}, last=last)
        self.assertEqual((seen[0]["family"], seen[0]["params"]["images"]), ("qwen_edit", [str(src.resolve())]))
        self.assertTrue(r["image"]["edit"])

    def test_refine_renders_again_with_muse_until_good(self):
        seen = []
        h = self.handler(seen)
        first = h.render({"prompt": "a", "width": 1024, "height": 1024}, False, {})
        verdicts = iter([{"verdict": "retry", "critique": "too dark", "prompt": "b", "width": 1024, "height": 1536},
                         {"verdict": "good", "critique": "fits", "prompt": "b", "width": 1024, "height": 1536}])
        (self.tmp / "chat").mkdir()
        with mock.patch.object(server, "ask_claude", lambda *a, **k: (next(verdicts), None)):
            r = h.refine(Path("target.png"), {"reply": "ok", "prompt": "a", "width": 1024, "height": 1024}, first, False, {}, {"model": None, "key": None})
        self.assertEqual([(w["family"], w["params"]["prompt"], w["params"]["height"]) for w in seen],
                         [("krea2", "a", 1024), ("krea2", "b", 1536)])
        self.assertEqual((len(r["trail"]), r["image"]["prompt"]), (1, "b"))

    def test_the_attached_picture_survives_the_question_in_ghost_mode(self):
        """A ghost turn has a new Claude session each time, so the picture is remembered under the page's session id."""
        seen, src = [], self.source()
        h, last, sessions = self.handler(seen), {"image": "other.png"}, iter(["a", "b", "c"])
        Image.new("RGB", (800, 600), "green").save(self.tmp / "output" / "other.png")
        answer = {"reply": "ok", "action": "edit", "prompt": "night", "width": 0, "height": 0, "mood": "happy", "choices": []}
        with mock.patch.object(server, "ask_claude", lambda *a, **k: (dict(answer), next(sessions))):
            h.chat({"message": "make it night", "ghost": True, "sid": "g1", "source": "src.png"})
            h.chat({"message": h.EDIT_PILL, "ghost": True, "sid": "g1", "last": last})
            self.assertEqual(seen[0]["params"]["images"], [str(src.resolve())])
            h.chat({"message": "make it night", "ghost": True, "sid": "g1", "source": "src.png"})
        h.ghost_clear({})
        self.assertNotIn("g1", h.PENDING_EDIT)

    def test_a_new_question_without_attachment_forgets_the_old_picture(self):
        h = self.handler([])
        self.source()
        edit = {"action": "edit", "prompt": "night"}
        self.say(h, "make it night", edit, sid="p1", source="src.png")
        self.assertIn("p1", h.PENDING_EDIT)
        self.say(h, "make it day", edit, sid="p1", last={"image": "src.png"})
        self.assertNotIn("p1", h.PENDING_EDIT)

    def test_prompts_and_schemas_know_muse_and_the_lora_pick(self):
        for text in (server.chat_system_prompt(), server.refine_prompt(), json.dumps(server.CHAT_SCHEMA), json.dumps(server.REFINE_SCHEMA)):
            self.assertNotIn("z-image", text.lower())
        self.assertIn("loras", server.CHAT_SCHEMA["required"])      # since seed lora_library_order the chat may pick library LoRAs
        self.assertNotIn("lora", server.refine_prompt().lower())    # the judge of a result never sees them
        self.assertNotIn("loras", server.REFINE_SCHEMA["properties"])
        self.assertIn("Muse", server.chat_system_prompt())
        self.assertIn("1024x1536", server.refine_prompt())

    def test_labels_for_old_and_new_pictures(self):
        sent = []
        h = self.handler([])
        h.path, h.send_json = "/api/options", lambda d, *a: sent.append(d)
        h.do_GET()
        labels = {m["key"]: m["label"] for m in sent[0]["models"]}
        self.assertEqual((labels["muse-krea2"], labels["z-image-turbo"], labels["qwen-image-edit-2511"]),
                         ("Muse V4", "Z-Image-Turbo", "Qwen-Image-Edit 2511"))


class ChatModel(Fixture):
    """Which model a turn goes to. Claude and OpenRouter are both replaced, so a wrong route fails loudly."""
    GROK = "x-ai/grok-4.3"
    ANSWER = {"reply": "ok", "action": "generate", "prompt": "a flower", "width": 1024, "height": 1024, "mood": "happy", "choices": []}

    def setUp(self):
        super().setUp()
        self.router, self.claude, self.answers = [], [], []
        def router(model, key, message, pictures, system, schema):
            self.router.append({"model": model["id"], "key": key, "message": message, "system": system, "pictures": [p.name for p in pictures]})
            answer = self.answers.pop(0) if self.answers else self.ANSWER
            if isinstance(answer, Exception):
                raise answer
            return dict(answer)
        def claude(message, *a, **k):
            self.claude.append(message)
            return dict(self.ANSWER), "s1"
        for p in (mock.patch.object(chat_models, "ask_openrouter", router), mock.patch.object(server, "ask_claude", claude)):
            p.start()
            self.patches.append(p)

    def test_the_default_is_sonnet_on_claude(self):
        for model in (None, "sonnet"):
            r = self.handler([]).chat({"message": "hi", "model": model, "key": "sk-x"})
            self.assertEqual(r["session"], "s1")
        self.assertEqual((len(self.claude), self.router), (2, []))

    def test_grok_makes_one_call_and_one_muse_job(self):
        seen = []
        req = {"message": "bau mir eine Blume", "model": self.GROK, "key": "sk-secret", "context": [{"role": "user", "text": "hello before"}]}
        r = self.handler(seen).chat(req)
        self.assertEqual([c["model"] for c in self.router], [self.GROK])
        self.assertEqual((self.claude, [w["family"] for w in seen], r["session"]), ([], ["krea2"], None))
        self.assertIn("hello before", self.router[0]["message"])
        self.assertNotIn("sk-secret", json.dumps([r, req, seen]))

    def test_openrouter_gets_the_pictures_and_no_word_of_the_read_tool(self):
        self.source()
        self.answers = [{**self.ANSWER, "action": "none"}] * 2
        h = self.handler([])
        h.chat({"message": "nice?", "model": self.GROK, "key": "k", "source": "src.png"})
        h.chat({"message": "nice?", "model": self.GROK, "key": "k", "last": {"image": "src.png", "prompt": "p"}})
        self.assertTrue(self.router[0]["pictures"][0].startswith("attached-"))
        self.assertTrue(self.router[1]["pictures"][0].startswith("latest-"))
        for c in self.router:
            self.assertIn(c["pictures"][0], c["message"])
            self.assertNotIn("Read tool", c["message"] + c["system"])

    def test_claude_still_hears_of_the_read_tool(self):
        self.source()
        self.handler([]).chat({"message": "nice?", "last": {"image": "src.png", "prompt": "p"}})
        self.assertIn("Read tool", self.claude[0])
        self.assertIn("Read tool", server.chat_system_prompt())

    def test_refine_stays_on_the_sessions_model(self):
        self.source()
        good = {"verdict": "good", "critique": "fits", "prompt": "b", "width": 1024, "height": 1024}
        self.answers = [self.ANSWER, {**good, "verdict": "retry"}, good]
        seen = []
        r = self.handler(seen).chat({"message": "like this", "model": self.GROK, "key": "k", "source": "src.png"})
        self.assertEqual((len(self.router), self.claude, len(seen), len(r["trail"])), (3, [], 2, 1))
        self.assertEqual((len(self.router[1]["pictures"]), "Read tool" in self.router[1]["message"]), (2, False))

    def test_a_used_up_key_in_the_refine_loop_keeps_the_picture(self):
        self.source()
        self.answers = [self.ANSWER, chat_models.ModelError("limit used up")]
        r = self.handler([]).chat({"message": "like this", "model": self.GROK, "key": "k", "source": "src.png"})
        self.assertEqual(r["image"]["prompt"], "a flower")
        self.assertIn("limit used up", r["reply"])

    def test_a_failed_call_asks_no_other_model(self):
        self.answers = [chat_models.ModelError("no")]
        with self.assertRaises(ValueError):
            self.handler([]).chat({"message": "hi", "model": self.GROK, "key": "k"})
        self.assertEqual((len(self.router), self.claude), (1, []))

    def test_a_model_not_in_the_list_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no longer offered"):
            self.handler([]).chat({"message": "hi", "model": "openai/gpt-5.5-pro", "key": "k"})
        self.assertEqual((self.router, self.claude), ([], []))


class Registry(unittest.TestCase):
    def test_removed_models_are_gone_and_the_start_models_come_first(self):
        import playground_models as pm
        for gone in ("z_image_turbo", "moss_realism_v20", "h3_gguf_q6"):
            self.assertIsNone(studio_models.get(gone), gone)
        self.assertEqual((im.models()[0]["id"], pm.models()[0]["id"]), ("muse_krea2", "h3_10eros"))
        self.assertFalse({"z_image", "moss"} & set(lora_library.FAMILIES))

    def test_studio_defaults_do_not_leak_between_models(self):
        ms = studio_models.models()
        self.assertFalse(ms["h3_image"]["prompt"]["negative"])
        self.assertTrue(ms["janku_v5"]["prompt"]["negative"])

    def test_z_image_lora_header_is_no_family(self):
        keys = ["diffusion_model.layers.0.attention.qkv.lora_A.weight", "diffusion_model.layers.3.feed_forward.w2.lora_B.weight"]
        self.assertIsNone(lora_library.detect_family(keys))


if __name__ == "__main__":
    unittest.main()
