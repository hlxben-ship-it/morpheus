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

    # --- who writes: Claude, or an OpenRouter model (faked here, no credit) ---
    GROK = {"id": "x-ai/grok-4.3", "label": "Grok 4.3", "price": "", "via": "openrouter"}

    def ask(self, call, answer, **req):
        """call = the Handler method's name; returns (result, what Claude got, what OpenRouter got)."""
        claude, router = [], []

        def fake_claude(message, session, **kw):
            claude.append((message, kw))
            return answer, "sid"

        def fake_router(model, key, message, pictures, system, schema, max_tokens=0):
            router.append((model["id"], key, message, [p.is_file() for p in pictures], schema))
            return answer
        h = server.Handler.__new__(server.Handler)
        with mock.patch.object(server, "ask_claude", fake_claude), mock.patch.object(server.chat_models, "ask_openrouter", fake_router), \
                mock.patch.object(server, "CHAT_DIR", self.tmp / "chat"), \
                mock.patch.object(server.training, "writers", lambda: server.training.CLAUDE_WRITERS + [self.GROK]):
            out = getattr(h, call)({"id": "mely", "file": "20261212_100000_7.png", **req})
        return out, claude, router

    def test_life_prompt_on_claude_by_default(self):
        out, claude, router = self.ask("mansion_life_prompt", {"prompt": "<Picture 1> smiles."})
        self.assertEqual((len(claude), router), (1, []))
        self.assertEqual((claude[0][1]["model"], claude[0][1]["see"]), ("sonnet", True))
        self.assertIn("Read tool", claude[0][0])

    def test_life_prompt_on_openrouter_sends_the_picture(self):
        out, claude, router = self.ask("mansion_life_prompt", {"prompt": "<Picture 1> smiles.", "refused": "", "loop": True, "no_loop_reason": ""},
                                       writer="x-ai/grok-4.3", key="k", loop=True)
        self.assertEqual((claude, len(router)), ([], 1))
        model, key, message, pictures, schema = router[0]
        self.assertEqual((model, key, pictures), ("x-ai/grok-4.3", "k", [True]))
        self.assertNotIn("Read tool", message)
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertTrue(out["loop"])
        self.assertEqual(list((self.tmp / "chat").iterdir()), [])  # the copy is gone

    def test_auto_prompts_on_openrouter(self):
        answer = {"prompts": [{"prompt": "She reads by a window.", "loras": []}]}
        out, claude, router = self.ask("mansion_auto_prompts", answer, writer="x-ai/grok-4.3", key="k", n=1)
        self.assertEqual((claude, router[0][0], out["prompts"][0]["prompt"]), ([], "x-ai/grok-4.3", "She reads by a window."))
        out, claude, router = self.ask("mansion_auto_prompts", answer, n=1)
        self.assertEqual((claude[0][1]["model"], router), ("sonnet", []))

    def test_auto_prompts_over_all_residents(self):
        answer = {"prompts": [{"character": 1, "prompt": "She reads by a window.", "loras": []}]}
        cid = mansion.entries()[0]["id"]
        out, claude, router = self.ask("mansion_auto_prompts", answer, ids=[cid, "gone"])
        self.assertEqual((out["ids"], out["prompts"][0]["cid"], router), ([cid], cid, []))
        self.assertIn("character", claude[0][1]["schema"]["properties"]["prompts"]["items"]["required"])
        out, claude, router = self.ask("mansion_auto_prompts", answer, writer="x-ai/grok-4.3", key="k", ids=[cid])
        self.assertEqual((claude, len(router), out["prompts"][0]["cid"]), ([], 1, cid))
        with self.assertRaisesRegex(ValueError, "None of these"):
            self.ask("mansion_auto_prompts", answer, ids=[])

    def test_openrouter_without_a_key_or_unknown_writer_asks_nobody(self):
        for call in ("mansion_life_prompt", "mansion_auto_prompts"):
            with self.assertRaisesRegex(ValueError, "needs your OpenRouter key"):
                self.ask(call, {}, writer="x-ai/grok-4.3")
            with self.assertRaisesRegex(ValueError, "not in the list"):
                self.ask(call, {}, writer="nobody/nothing", key="k")

    # --- the setup: wish, pace, LoRAs ---
    def test_setup_reaches_the_writer_and_the_render(self):
        lib = {"h": {"id": "h", "name": "Wind", "family": "minimax_h3", "file": "w.safetensors", "keywords": "strong wind", "when": "windy scenes"},
               "k": {"id": "k", "name": "Krea", "family": "krea2", "file": "k.safetensors"}}
        (self.tmp / "w.safetensors").write_bytes(b"x")
        base = {"id": "mely", "file": "20261212_100000_7.png"}
        with mock.patch.object(mansion.lora_library, "get", lib.get), mock.patch.object(mansion.lora_library, "file_path", lambda e: self.tmp / e["file"]):
            req = {**base, "wish": "she  looks up", "pace": "fast", "loras": [{"id": "h", "strength": 0.8}, {"id": ""}], "prompt": "<Picture 1> strong wind."}
            system, msg, _ = mansion.life_brief(req)
            self.assertIn("MOVEMENT IS FAST", system)
            self.assertNotIn("MOVEMENT IS LIVELY", system)
            self.assertIn("around it: she looks up", msg)
            self.assertIn("exactly as written: strong wind", msg)
            snap = mansion.life_snapshot(req)
            self.assertEqual((snap["pace"], snap["wish"]), ("fast", "she  looks up"))
            s = mansion.life_settings(snap)
            self.assertEqual((s["activated_loras"], s["loras_multipliers"]), ([str(self.tmp / "w.safetensors")], "0.8"))
            for bad in ({"pace": "warp"}, {"loras": [{"id": "k"}]}, {"loras": [{"id": "gone"}]}):
                with self.assertRaises(ValueError):
                    mansion.life_brief({**base, **bad})
        self.assertIn("MOVEMENT IS SLOW", mansion.life_brief({**base, "pace": "slow"})[0])
        self.assertNotIn("WISH", mansion.life_brief(base)[1])

    # --- the picture at the start, in the middle or at the end ---
    def test_picture_position(self):
        base, pic = {"id": "mely", "file": "20261212_100000_7.png", "prompt": "<Picture 1> She sits up.", "loop": True}, str(self.g / "20261212_100000_7.png")
        s = mansion.life_settings(mansion.life_snapshot({**base, "at": "end"}))
        self.assertEqual((s["image_prompt_type"], s["image_end"], s["image_refs"], s["video_prompt_type"]), ("E", pic, [pic], "I"))
        self.assertNotIn("image_start", s)
        self.assertTrue(s["prompt"].startswith("At the end of the target video, Picture 1"))
        snap = mansion.life_snapshot({**base, "at": "middle", "seconds": 3})
        s = mansion.life_settings(snap)
        self.assertEqual((snap["loop"], snap["at"], s["video_length"]), (False, "middle", 73))
        self.assertEqual((s["image_prompt_type"], s["image_refs"], s["video_prompt_type"], s["frames_positions"]), ("", [pic, pic], "FI", "37"))
        self.assertIn("at 1.50 seconds into the target video, Picture 1", s["prompt"])
        self.assertIn("LAST frame", mansion.life_brief({**base, "at": "end"})[0])
        mid = mansion.life_brief({**base, "at": "middle"})[0]
        self.assertIn("exact MIDDLE", mid)
        self.assertNotIn("simply comes to life", mid)
        self.assertNotIn("seamless LOOP", mansion.life_brief({**base, "at": "middle"})[0])
        start = mansion.life_brief(base)[0]
        self.assertTrue("first frame of the clip" in start and "seamless LOOP" in start)
        with self.assertRaises(ValueError):
            mansion.life_snapshot({**base, "at": "nowhere"})

    def test_writer_parts_always_name_the_picture_moment(self):
        parts = {"before": "The woman from <Picture 1> starts standing. She sits down.", "after": "Without stopping, she leans back.", "ambience": "Candles flicker. Quiet room tone.", "refused": ""}
        for kw in ({}, {"writer": "x-ai/grok-4.3", "key": "k"}):
            out, claude, router = self.ask("mansion_life_prompt", parts, at="middle", loop=True, **kw)
            p = out["prompt"]
            self.assertTrue(p.index("sits down.") < p.index("Halfway through the clip") < p.index("exactly as in <Picture 1>") < p.index("Without stopping"))
            self.assertFalse(out["loop"])
        self.assertEqual(set(router[0][4]["required"]), {"before", "after", "ambience", "refused"})
        p = self.ask("mansion_life_prompt", parts, at="end")[0]["prompt"]
        self.assertTrue("At the very end of the clip" in p and "Without stopping" not in p)
        with self.assertRaisesRegex(ValueError, "no prompt"):
            self.ask("mansion_life_prompt", {**parts, "after": ""}, at="middle")
        with self.assertRaisesRegex(ValueError, "rather not"):
            self.ask("mansion_life_prompt", {"refused": "rather not"}, at="end")

    # --- upscale a clip to 2K / 4K ---
    def test_upscale_makes_a_new_clip_and_keeps_the_original(self):
        (self.g / "c_7.mp4").write_bytes(b"x")
        (self.g / "c_7.json").write_text(json.dumps({"file": "c_7.mp4", "seed": 7, "prompt": "p", "duration": 5, "resolution": {"id": "720p", "target": "720p"}}), encoding="utf-8")
        jobs_ = []

        def engine(_, job, work, total, engine=None):
            jobs_.append(work["upsampling"])
            (self.tmp / "o.mp4").write_bytes(b"y")
            return {"file": str(self.tmp / "o.mp4"), "seconds": 9}
        h = server.Handler.__new__(server.Handler)
        with mock.patch.object(server.Handler, "engine_job", engine), mock.patch("playground.make_thumb", lambda *a: None):
            made = [h.mansion_upscale({"id": "mely", "file": "c_7.mp4", "to": to})["clip"] for to in ("2K", "4K")]
            with self.assertRaisesRegex(ValueError, "already upscaled"):
                h.mansion_upscale({"id": "mely", "file": made[0]["file"], "to": "4K"})
            for bad in ({"file": "c_7.mp4", "to": "8K"}, {"file": "nope.mp4", "to": "2K"}, {"file": "20261212_100000_7.png", "to": "2K"}):
                with self.assertRaises(ValueError):
                    h.mansion_upscale({"id": "mely", **bad})
        self.assertEqual(jobs_, ["relayvsr*2", "relayvsr*3"])
        self.assertEqual([(m["upscale"]["to"], m["upscale"]["source"], m["seed"]) for m in made], [("2K", "c_7.mp4", 7), ("4K", "c_7.mp4", 7)])
        self.assertTrue((self.g / "c_7.mp4").is_file())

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
        self.assertIn("MOVEMENT IS LIVELY", system)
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
        self.assertIn("The loop is the DEFAULT", sys_)
        self.assertNotIn("Set loop false", mansion.life_brief({"id": "mely", "file": "20261212_100000_7.png", "loop": True, "force_loop": True})[0])

    # --- the length: 5 s (default) or 10 s, and what it does to the writer (Glia seed life_duration) ---
    BASE = {"id": "mely", "file": "20261212_100000_7.png", "prompt": "<Picture 1> She smiles."}

    def test_length_reaches_the_render(self):
        for req, seconds, n in (({}, 5, 124), ({"seconds": 5}, 5, 124), ({"seconds": 10}, 10, 243), ({"seconds": 3}, 3, 73)):
            snap = mansion.life_snapshot({**self.BASE, **req})
            self.assertEqual((snap["duration"], mansion.life_settings(snap)["video_length"]), (seconds, n))
        s = mansion.life_settings(mansion.life_snapshot({**self.BASE, "seconds": 10, "at": "middle"}))
        self.assertEqual(s["frames_positions"], "122")

    def test_other_lengths_are_refused_everywhere(self):
        for bad in (0, 4, 7, 15, "10", ""):
            for call in (mansion.life_snapshot, mansion.life_brief, mansion.life_schema):
                with self.assertRaisesRegex(ValueError, "5 or 10 seconds"):
                    call({**self.BASE, "seconds": bad})

    def test_five_seconds_keeps_its_brief(self):
        for at in ("start", "middle", "end"):
            for pace in ("slow", "medium", "fast"):
                req = {**self.BASE, "at": at, "pace": pace, "loop": True}
                system = mansion.life_brief({**req, "seconds": 5})[0]
                self.assertEqual(system, mansion.life_brief(req)[0])
                self.assertIn(mansion.LIFE_PACES[pace], system)
                self.assertIn("50-90 words", system)
                self.assertNotIn("10 SECONDS", system)
                self.assertEqual(mansion.life_schema({**req, "seconds": 5}), mansion.life_schema(req))

    def test_ten_seconds_gets_a_build_up(self):
        for at in ("start", "middle", "end"):
            for pace in ("slow", "medium", "fast"):
                system = mansion.life_brief({**self.BASE, "at": at, "pace": pace, "seconds": 10})[0]
                self.assertIn(mansion.LIFE_PACES_LONG[pace], system)
                self.assertIn("over the 10 seconds", system)
                self.assertIn("90-140 words", system)
                for old in ("from the first second", "50-90", "60-90", " 5 seconds"):
                    self.assertNotIn(old, system)
                self.assertEqual("ESTABLISH the movement" in system, at == "start")
        for at in ("middle", "end"):
            req = {**self.BASE, "at": at, "seconds": 10}
            self.assertIn("100-150 words", mansion.life_brief(req)[0])
            before = mansion.life_schema(req)["properties"]["before"]["description"]
            self.assertEqual(before, mansion.LIFE_PARTS_LONG[at]["before"])
            self.assertIn(before, mansion.life_brief(req)[0])
        loop, plain = (mansion.life_brief({**self.BASE, "seconds": 10, "loop": x})[0] for x in (True, False))
        self.assertIn("seconds lead back to <Picture 1>", loop)
        self.assertNotIn("settles naturally", loop)
        self.assertIn("settles naturally", plain)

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
