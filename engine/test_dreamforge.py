"""Dreamforge (Glia seed dreamforge_wsl_rework) without the GPU: the curated LoRAs, the jobs it hands the WSL worker, and the
chat / Again / edit routes with the engine replaced. python -m unittest engine.test_dreamforge"""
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
    """A temp output folder, a temp library with three LoRAs, and a dreamforge.json naming them."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        lib = self.tmp / "lib"
        for fam in ("z_image", "qwen_edit"):
            (lib / fam).mkdir(parents=True)
        (lib / "z_image" / "nsfw.safetensors").write_bytes(b"x")
        (lib / "qwen_edit" / "fast.safetensors").write_bytes(b"x")
        (lib / "z_image" / "gone.safetensors").write_bytes(b"x")
        entries = [{"id": "nsfw", "name": "NSFW Master", "family": "z_image", "file": "nsfw.safetensors"},
                   {"id": "fast", "name": "Lightning", "family": "qwen_edit", "file": "fast.safetensors"},
                   {"id": "icon", "name": "Icon", "family": "z_image", "file": "missing.safetensors"}]
        cfg = {"generate": "z_image_turbo", "edit": "qwen_edit_2511", "loras": [
            {"lora": "nsfw", "model": "generate", "strength": 0.8, "always": False, "when": "nudity wanted"},
            {"lora": "fast", "model": "edit", "strength": 1.0, "always": True, "when": "always"},
            {"lora": "icon", "model": "generate", "strength": 1.0, "always": False, "when": "an icon is wanted"}]}
        (self.tmp / "dreamforge.json").write_text(json.dumps(cfg), encoding="utf-8")
        self.patches = [mock.patch.object(lora_library, "DIR", lib),
                        mock.patch.object(lora_library, "entries", lambda: entries),
                        mock.patch.object(dreamforge, "FILE", self.tmp / "dreamforge.json"),
                        mock.patch.object(dreamforge.morpheus, "OUTPUT", self.tmp / "output"),
                        mock.patch.object(server.morpheus, "stop_comfy", lambda: None),
                        mock.patch.object(server.engine_wsl, "wait_for_ram", lambda stopped: None)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)


class Loras(Fixture):
    def test_named_lora_fires(self):
        self.assertEqual([l["id"] for l in dreamforge.picked("generate", ["nsfw"])], ["nsfw"])

    def test_unnamed_lora_stays_off(self):
        self.assertEqual(dreamforge.picked("generate", []), [])

    def test_always_lora_is_on_without_being_named(self):
        self.assertEqual([l["id"] for l in dreamforge.picked("edit", [])], ["fast"])

    def test_lora_of_the_other_model_is_refused(self):
        self.assertNotIn("nsfw", [l["id"] for l in dreamforge.picked("edit", ["nsfw"])])

    def test_unknown_or_missing_file_is_dropped(self):
        self.assertEqual(dreamforge.picked("generate", ["icon", "nope"]), [])

    def test_prompt_lists_rules_but_not_always_or_missing(self):
        text = dreamforge.prompt_section()
        self.assertIn("nsfw (generate): nudity wanted", text)
        self.assertNotIn("fast", text)
        self.assertNotIn("icon", text)

    def test_bad_config_is_refused(self):
        (self.tmp / "dreamforge.json").write_text(json.dumps({"generate": "nope", "edit": "qwen_edit_2511"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            dreamforge.config()


class Routes(Fixture):
    def fake_engine(self, seen):
        def engine_job(job, work, total, engine="wsl10"):
            seen.append(work)
            f = self.tmp / f"img_{len(seen)}.png"
            Image.new("RGB", (64, 48), "red").save(f)
            return {"files": [str(f)], "seeds": [work["params"]["seed"]], "seconds": 3.5}
        return engine_job

    def handler(self, seen):
        h = server.Handler.__new__(server.Handler)
        h.engine_job = self.fake_engine(seen)
        return h

    def test_chat_render_is_a_z_image_job_with_the_picked_lora(self):
        seen = []
        meta = self.handler(seen).render({"prompt": "a flower", "width": 832, "height": 1216, "loras": ["nsfw"]}, False, {})
        self.assertEqual(seen[0]["family"], "z_image")
        p = seen[0]["params"]
        self.assertEqual((p["width"], p["height"], p["steps"]), (832, 1216, 8))
        self.assertEqual([l["strength"] for l in p["loras"]], [0.8])
        self.assertEqual((meta["model"], meta["loras"], meta["lora_names"]), ("z-image-turbo", ["nsfw"], ["NSFW Master"]))
        self.assertTrue((self.tmp / "output" / meta["raw"]).is_file())
        self.assertTrue((self.tmp / "output" / meta["raw"].replace("_raw.png", ".json")).is_file())

    def test_unknown_format_falls_back_to_the_default(self):
        seen = []
        self.handler(seen).render({"prompt": "a flower", "width": 333, "height": 999, "loras": []}, False, {})
        self.assertEqual((seen[0]["params"]["width"], seen[0]["params"]["height"]), (1024, 1024))

    def test_ghost_render_writes_nothing(self):
        seen = []
        with mock.patch.object(server, "ghost_keep", lambda m: {**m, "kept": True}):
            meta = self.handler(seen).render({"prompt": "a flower", "loras": []}, True, {})
        self.assertTrue(meta["kept"])
        self.assertFalse((self.tmp / "output").exists())

    def test_again_keeps_prompt_format_and_loras(self):
        seen = []
        self.handler(seen).generate({"prompt": "a flower", "width": 1216, "height": 832, "loras": ["nsfw"], "seed": 7})
        p = seen[0]["params"]
        self.assertEqual((p["prompt"], p["width"], p["seed"], len(p["loras"])), ("a flower", 1216, 7, 1))

    def test_edit_is_a_qwen_job_on_the_source(self):
        seen = []
        out = self.tmp / "output"
        out.mkdir()
        Image.new("RGB", (800, 600), "blue").save(out / "src.png")
        meta = self.handler(seen).edit({"prompt": "make it night", "source": "src.png", "loras": []})
        self.assertEqual(seen[0]["family"], "qwen_edit")
        self.assertEqual(seen[0]["params"]["images"], [str((out / "src.png").resolve())])
        self.assertEqual([Path(l["path"]).name for l in seen[0]["params"]["loras"]], ["fast.safetensors"])
        self.assertEqual((meta["model"], meta["source"]), ("qwen-image-edit-2511", "src.png"))

    def test_chat_prompt_offers_the_loras_and_no_models(self):
        text = server.chat_system_prompt()
        self.assertIn("nsfw (generate)", text)
        self.assertNotIn("flux2", text)
        self.assertNotIn("Styles", text)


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
