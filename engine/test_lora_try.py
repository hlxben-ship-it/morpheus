"""The LoRAs tab's mini renderer (Glia seed lora_library_order, "play" button next to the example prompts) without the GPU:
POST /api/loras/try hands the WSL worker one job with exactly this LoRA loaded, and refuses what it cannot render.
python -m unittest engine.test_lora_try"""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import image_playground as ip
import lora_library
import playground
import server

ENTRIES = [{"id": "look", "name": "Look", "family": "krea2", "file": "look.safetensors", "strength_min": 0.5, "strength_max": 1.0},
           {"id": "edit", "name": "Edit", "family": "qwen_edit", "file": "edit.safetensors", "strength_min": 0.5, "strength_max": 1.0},
           {"id": "clip", "name": "Clip", "family": "minimax_h3", "file": "clip.safetensors", "strength_min": 0.5, "strength_max": 1.0}]


class Try(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        lib = self.tmp / "lib"
        for e in ENTRIES:
            (lib / e["family"]).mkdir(parents=True)
            (lib / e["family"] / e["file"]).write_bytes(b"x")
        self.patches = [mock.patch.object(lora_library, "DIR", lib), mock.patch.object(lora_library, "entries", lambda: ENTRIES),
                        mock.patch.object(playground, "ROOT", self.tmp / "play"), mock.patch.object(ip, "ROOT", self.tmp / "play")]
        for p in self.patches:
            p.start()
        self.jobs = []

        def engine_job(job, work, total, engine="wsl10"):
            self.jobs.append(work)
            f = self.tmp / f"img_{len(self.jobs)}.png"
            Image.new("RGB", (64, 48), "red").save(f)
            return {"files": [str(f)], "seeds": [work["params"]["seed"]], "seconds": 2}  # a real worker answers with the seed it used
        self.h = server.Handler.__new__(server.Handler)
        self.h.engine_job = engine_job

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pass_one_render_with_exactly_this_lora(self):
        out = self.h.lora_try({"lora": "look", "prompt": "a red door", "strength": 0.8, "seed": 7})
        self.assertEqual(len(self.jobs), 1)
        work = self.jobs[0]["params"]
        self.assertEqual(work["prompt"], "a red door")
        self.assertEqual([(x["strength"], Path(x["path"]).name) for x in work["loras"]], [(0.8, "look.safetensors")])  # no other LoRA rides along
        self.assertEqual((out["seed"], out["model"]), (7, "muse_krea2"))
        self.assertTrue(out["image"].startswith("/output/playground/lora_try/images/"))
        self.assertTrue((self.tmp / "play" / "lora_try" / "images" / Path(out["image"]).name).is_file())

    def test_pass_only_the_newest_picture_stays(self):
        self.h.lora_try({"lora": "look", "prompt": "one", "strength": 0.8})
        self.h.lora_try({"lora": "look", "prompt": "two", "strength": 0.8})
        self.assertEqual(len(list((self.tmp / "play" / "lora_try" / "images").glob("*.png"))), 1)

    def test_block_a_family_that_needs_a_reference(self):
        for lid in ("edit", "clip"):
            with self.assertRaisesRegex(ValueError, "not tried here"):
                self.h.lora_try({"lora": lid, "prompt": "x", "strength": 0.8})
        self.assertEqual(self.jobs, [])

    def test_block_empty_prompt_unknown_lora_and_strength_out_of_range(self):
        for req, msg in (({"lora": "look", "prompt": "  ", "strength": 0.8}, "empty"),
                         ({"lora": "nope", "prompt": "x", "strength": 0.8}, "not in the library"),
                         ({"lora": "look", "prompt": "x", "strength": 9}, "strength")):
            with self.assertRaisesRegex(ValueError, msg):
                self.h.lora_try(req)
        self.assertEqual(self.jobs, [])


if __name__ == "__main__":
    unittest.main()
