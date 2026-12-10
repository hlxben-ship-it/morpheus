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

    def test_an_edit_wish_asks_first_then_edits_the_latest_picture(self):
        seen, src = [], self.source()
        h, last = self.handler(seen), {"image": "src.png"}
        r = self.say(h, "make it night", {"action": "edit", "prompt": "make it night"}, last=last)
        self.assertEqual((r["choices"], seen), ([h.REPROMPT_PILL, h.EDIT_PILL], []))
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
            r = h.refine(Path("target.png"), {"reply": "ok", "prompt": "a", "width": 1024, "height": 1024}, first, False, {})
        self.assertEqual([(w["family"], w["params"]["prompt"], w["params"]["height"]) for w in seen],
                         [("krea2", "a", 1024), ("krea2", "b", 1536)])
        self.assertEqual((len(r["trail"]), r["image"]["prompt"]), (1, "b"))

    def test_prompts_and_schemas_know_muse_and_no_loras(self):
        for text in (server.chat_system_prompt(), server.refine_prompt(), json.dumps(server.CHAT_SCHEMA), json.dumps(server.REFINE_SCHEMA)):
            self.assertNotIn("lora", text.lower())
            self.assertNotIn("z-image", text.lower())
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


class Registry(unittest.TestCase):
    def test_z_image_is_a_studio_model_without_negative(self):
        self.assertEqual(im.get("z_image_turbo")["family"], "z_image")
        self.assertFalse(studio_models.get("z_image_turbo")["prompt"]["negative"])

    def test_studio_defaults_do_not_leak_between_models(self):
        ms = studio_models.models()
        self.assertFalse(ms["h3_image"]["prompt"]["negative"])
        self.assertTrue(ms["janku_v5"]["prompt"]["negative"])

    def test_z_image_lora_header_is_detected(self):
        keys = ["diffusion_model.layers.0.attention.qkv.lora_A.weight", "diffusion_model.layers.3.feed_forward.w2.lora_B.weight"]
        self.assertEqual(lora_library.detect_family(keys), "z_image")
        self.assertNotEqual(lora_library.detect_family(["lora_unet_input_blocks_1_0_proj.lora_down.weight"]), "z_image")


if __name__ == "__main__":
    unittest.main()
