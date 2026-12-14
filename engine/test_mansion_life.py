"""Bring to life (Glia seed bring_to_life): the brain's answer, the clip snapshot and H3 job, the gallery with clips, the
FIFO GPU queue. No GPU, no CLI. python -m unittest engine.test_mansion_life"""
import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import mansion
import server
from engine import jobs


class Life(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.char = {"id": "mely", "name": "Mely", "look": "22, freckles", "triggers": [], "strength": 1.0}
        self.patches = [mock.patch.object(mansion, "DIR", self.tmp),
                        mock.patch.object(mansion, "get", lambda cid: self.char if cid == "mely" else (_ for _ in ()).throw(ValueError("gone"))),
                        mock.patch.object(mansion, "entries", lambda: [dict(self.char)]),
                        mock.patch.object(mansion, "lib_id", lambda cid: "")]
        for p in self.patches:
            p.start()
        self.g = self.tmp / "mely" / "gallery"
        self.g.mkdir(parents=True)
        Image.new("RGB", (832, 1216)).save(self.g / "20261212_100000_7.png")
        (self.g / "20261212_100000_7.json").write_text(json.dumps({"file": "20261212_100000_7.png", "prompt": "She kneels on a bed."}), encoding="utf-8")

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- the brain's answer ---
    def test_clean_keeps_a_prompt_that_names_the_picture(self):
        self.assertEqual(mansion.life_clean({"prompt": "  The woman from <Picture 1>\n smiles. "}), "The woman from <Picture 1> smiles." + " The camera is completely static, a locked-off shot.")

    def test_clean_puts_the_tag_in_front_when_missing(self):
        self.assertEqual(mansion.life_clean({"prompt": "She smiles."}), "<Picture 1> She smiles." + " The camera is completely static, a locked-off shot.")

    def test_clean_keeps_a_prompt_that_already_says_static(self):
        self.assertEqual(mansion.life_clean({"prompt": "<Picture 1> She smiles. The camera is completely static, a locked-off shot."}).count("static"), 1)

    def test_clean_rejects_empty_and_shows_a_refusal(self):
        with self.assertRaisesRegex(ValueError, "no prompt"):
            mansion.life_clean({"prompt": "  "})
        with self.assertRaisesRegex(ValueError, "not comfortable"):
            mansion.life_clean({"prompt": "", "refused": "not comfortable"})
        with self.assertRaises(ValueError):
            mansion.life_clean("garbage")

    def test_brief_gives_the_picture_and_its_prompt(self):
        system, msg, src = mansion.life_brief({"id": "mely", "file": "20261212_100000_7.png"}, "life_x.png")
        self.assertEqual(src, self.g / "20261212_100000_7.png")
        self.assertIn("life_x.png", msg)
        self.assertIn("She kneels on a bed.", msg)
        self.assertIn("<Picture 1>", system)
        self.assertIn("5 seconds", system)
        self.assertIn("MOVEMENT IS GENTLE", system)
        self.assertIn("SEX IS SHOWN PLAINLY", system)  # the act has to come through in the clip (user, 2026-12-12)
        self.assertIn("AI-generated", system)
        self.assertIn("what the background does", system)  # the first real clip moved far too hard (user, 2026-12-12)

    def test_brief_refuses_a_clip_or_a_missing_file(self):
        (self.g / "a.mp4").write_bytes(b"x")
        for f in ("a.mp4", "nope.png", "../../x.png"):
            with self.assertRaises(ValueError):
                mansion.life_brief({"id": "mely", "file": f})

    # --- snapshot and H3 job ---
    def test_aspect_follows_the_picture(self):
        self.assertEqual(mansion.life_aspect(832, 1216), "2:3")
        self.assertEqual(mansion.life_aspect(1344, 768), "16:9")
        self.assertEqual(mansion.life_aspect(1024, 1024), "1:1")

    def test_snapshot_and_settings_are_h3_10eros_720p_5s_8_steps_start_and_reference(self):
        snap = mansion.life_snapshot({"id": "mely", "file": "20261212_100000_7.png", "prompt": "<Picture 1> She smiles."})
        self.assertTrue(1 <= snap["seed"] < mansion.SEED_MAX)
        self.assertEqual([p["role"] for p in snap["pictures"]], ["start", "ref"])
        s = mansion.life_settings(snap)
        pic = str(self.g / "20261212_100000_7.png")
        self.assertEqual(s["model_type"], jobs.MODELS["h3_10eros"])
        self.assertEqual(s["resolution"], "768x1152")
        self.assertEqual(s["video_length"], jobs.h3_frames(5))
        self.assertEqual(s["num_inference_steps"], 8)
        self.assertEqual((s["image_start"], s["image_refs"], s["image_prompt_type"]), (pic, [pic], "S"))
        self.assertEqual(s["seed"], snap["seed"])
        self.assertIn("Picture 1 (from Shot 1) is fully referenced", s["prompt"])
        self.assertIn("<Picture 1> She smiles.", s["prompt"])

    def test_loop_ends_on_the_same_picture(self):
        snap = mansion.life_snapshot({"id": "mely", "file": "20261212_100000_7.png", "prompt": "<Picture 1> She smiles.", "loop": True})
        self.assertTrue(snap["loop"])
        s = mansion.life_settings(snap)
        pic = str(self.g / "20261212_100000_7.png")
        self.assertEqual((s["image_start"], s["image_end"], s["image_prompt_type"]), (pic, pic, "SE"))
        self.assertIn("At the end of the target video, Picture 2", s["prompt"])
        self.assertIn("LOOP", mansion.life_brief({"id": "mely", "file": "20261212_100000_7.png", "loop": True})[0])
        self.assertNotIn("LOOP", mansion.life_brief({"id": "mely", "file": "20261212_100000_7.png"})[0])

    def test_brain_turns_a_loop_down_for_a_cumshot(self):
        a = mansion.life_answer({"prompt": "<Picture 1> He comes.", "loop": False, "no_loop_reason": "cum cannot flow back"}, True)
        self.assertEqual((a["loop"], a["no_loop_reason"]), (False, "cum cannot flow back"))
        self.assertTrue(mansion.life_answer({"prompt": "<Picture 1> She sways.", "loop": True}, True)["loop"])
        self.assertTrue(mansion.life_answer({"prompt": "<Picture 1> She sways."}, True)["loop"])  # no verdict: keep the wish
        self.assertEqual(mansion.life_answer({"prompt": "<Picture 1> She sways.", "loop": True}, False), {"prompt": mansion.life_clean({"prompt": "<Picture 1> She sways."}), "loop": False, "no_loop_reason": ""})
        sys_ = mansion.life_brief({"id": "mely", "file": "20261212_100000_7.png", "loop": True})[0]
        self.assertIn("cumshot", sys_)
        self.assertNotIn("cumshot", mansion.life_brief({"id": "mely", "file": "20261212_100000_7.png", "loop": True, "force_loop": True})[0])

    def test_snapshot_needs_a_prompt(self):
        with self.assertRaises(ValueError):
            mansion.life_snapshot({"id": "mely", "file": "20261212_100000_7.png", "prompt": " "})

    # --- the gallery with clips ---
    def add(self):
        vid = self.tmp / "out.mp4"
        vid.write_bytes(b"mp4")
        snap = mansion.life_snapshot({"id": "mely", "file": "20261212_100000_7.png", "prompt": "<Picture 1> She smiles."})
        with mock.patch("playground.make_thumb", lambda mp4, out: out.write_bytes(b"jpg")):
            return mansion.add_clip(snap, vid, 42, 400)

    def test_clip_lands_in_the_gallery_beside_the_pictures(self):
        meta = self.add()
        self.assertTrue((self.g / meta["file"]).is_file() and meta["file"].endswith(".mp4"))
        self.assertEqual((meta["seed"], meta["source"], meta["thumb"], meta["duration"]), (42, "20261212_100000_7.png", meta["file"][:-4] + "_thumb.jpg", 5))
        kinds = sorted(m["kind"] for m in mansion.gallery("mely"))
        self.assertEqual(kinds, ["clip", "picture"])
        st = mansion.state()["characters"][0]
        self.assertEqual((st["count"], st["latest"]), (2, "20261212_100000_7.png"))  # the shelf shows the picture, not the clip

    def test_deleting_a_clip_takes_mp4_json_and_thumb(self):
        meta = self.add()
        mansion.remove_picture({"id": "mely", "file": meta["file"]})
        self.assertEqual(sorted(p.name for p in self.g.iterdir()), ["20261212_100000_7.json", "20261212_100000_7.png"])
        with self.assertRaises(ValueError):
            mansion.remove_picture({"id": "mely", "file": "20261212_100000_7.json"})

    def test_clip_files_are_served_other_files_not(self):
        self.assertEqual(mansion.file_path("mely/gallery/x.mp4").suffix, ".mp4")
        with self.assertRaises(ValueError):
            mansion.file_path("mely/gallery/x.json")


class Queue(unittest.TestCase):
    def test_waiters_get_the_gpu_in_the_order_they_came(self):
        lock, order = server.FifoLock(), []
        lock.acquire()
        self.assertTrue(lock.locked())

        def job(n):
            with lock:
                order.append(n)

        threads = []
        for n in range(6):
            t = threading.Thread(target=job, args=(n,))
            t.start()
            threads.append(t)
            time.sleep(0.03)  # each takes its ticket before the next
        lock.release()
        for t in threads:
            t.join(2)
        self.assertEqual(order, list(range(6)))
        self.assertFalse(lock.locked())


if __name__ == "__main__":
    unittest.main()
